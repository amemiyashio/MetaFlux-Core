// Batch 211 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving):
// =============================================================================
//   A. build_b211_general_rnn_cell_spirv_mlir (replaces `metaflux_general_rnn_cell`):
//        16 params = 8 SSBO (arg0..2 W, arg3..7 R) + 8 PushConstant (32 B),
//        0 B LDS, 0 atomics, 0 Float64, 0 spills, 16 SG/SIMD, LocalSize = (128, 1, 1).
//        - Hoists dt (f32 / bf16 / f16) COMPLETELY OUTSIDE lstm_fwd, lstm_bwd, gru_fwd, gru_bwd:
//          eliminates 23 per-load/store dt branches and wasted dual bf16+f16 conversion math!
//        - Issues contiguous VMEM load clauses (all 4 ig + 4 hg + cx loads back-to-back) to
//          maximize RDNA3 MLP, skips UDiv/UMod when B == 1, and uses NaN-preserving BF16 RNE.
//   B. (In lowering.cpp) `metaflux_general_im2col_col2im` 3D `col2vol`:
//        - Hoists dt (f32 / bf16 / f16) OUTSIDE the triple-nested d/h/w accumulation loop and
//          adds a zero-division `dil == (1, 1, 1)` fast path (0 UDiv/UMod inside the 3D loop!).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 212 W3 (`183 -> 189` SPIR-V):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 atomics, 0 Float64, Wave32+Wave64 portable,
// 100% PushConstant!
// =============================================================================
//   1 & 2. build_b211_avgpool1d_spirv_mlir:
//      `metaflux_general_avgpool1d_{fwd,bwd}`
//      ABI: 8 params = 2 SSBO + 6 PushConstant (24 B), 0 B LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Companion to Batch 210 `metaflux_general_maxpool1d_{fwd,bwd}`: retires monolithic
//        `general_pool2d` modes 2/3 for ALL 1D AvgPool (`nn.AvgPool1d`) and lifts `<1024` cap
//        to arbitrary 32-bit `L, oL`, with exact PyTorch `count_include_pad`, `ceil_mode`,
//        and full 32-bit `divisor_override`!
//        SSBOs (fwd): arg0 (W) = dst `[NC, oL]`,     arg1 (R) = src `[NC, L]`
//        SSBOs (bwd): arg0 (W) = grad_in `[NC, L]`,  arg1 (R) = grad_out `[NC, oL]`
//        PushConstants:
//          arg2: flags
//                  bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                  bit 6 (0x40) = count_include_pad (0 or 1)
//                  bit 7 (0x80) = fast_k2s2p0 (k=2, s=2, p=0, L==2*oL, oL%4==0; 4 out windows/th,
//                                 0 loops, 0 FDiv when div_ovr==0, 16B v4f / 8B v2i coalesced!)
//                  bit 8 (0x100)= fast_k3s1p1 (k=3, s=1, p=1, L==oL, L%4==0; 4 elems/th zero-LDS
//                                 register sliding window, 0 loops, exact edge/mid reciprocals!)
//          arg3: NC (32-bit, arbitrary N*C >= 0)
//          arg4: L  (32-bit input length, arbitrary >= 0, NO <1024 cap!)
//          arg5: oL (32-bit output length, arbitrary >= 0, NO <1024 cap!)
//          arg6: pack_ksp = (k & 0xFF) | ((s & 0xFF) << 8) | ((p & 0xFF) << 16)
//          arg7: divisor_override (32-bit: 0 = default PyTorch divisor, >0 = explicit override)
//        Launch Grid:
//          bit7=1 (fast_k2s2p0): grid_x = ceil(NC * (oL / 4) / 128) (both fwd & bwd!)
//          bit8=1 (fast_k3s1p1): grid_x = ceil(NC * (L / 4) / 128)  (both fwd & bwd!)
//          general (bit7=bit8=0): fwd grid_x = ceil(NC * oL / 128), bwd grid_x = ceil(NC * L / 128).
//
//   3. build_b211_index_select_gather_spirv_mlir:
//      `metaflux_general_index_select_gather`
//      ABI: 10 params = 3 SSBO + 7 PushConstant (28 B), 0 B LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general_index` modes 0 (gather), 1 (index_select), 2 (scatter_val),
//        3 (scatter_src), and 6 (cat_slice_copy) across ALL raw element widths (1B/2B/4B/8B,
//        ZERO format conversion!), with 16B `v4i` and 8B `v2i` inner-vectorized fast paths
//        (1 index load amortized over 16 B / 8 B!) and zero-UDiv fast paths for outer==1 / inner==1!
//        SSBOs:
//          arg0 (W): dst
//          arg1 (R): src (dummy in mode 2 scatter_val)
//          arg2 (R): indices (i64 v2i when bit5=0, i32 when bit5=1; dummy in mode 4 cat_slice_copy)
//        PushConstants:
//          arg3: total_items
//                  scalar (bit7=0, bit8=0): outer * idx_dim * inner
//                  vec16  (bit7=1):         outer * idx_dim * ((inner << eb_code) >> 4)
//                  vec8   (bit8=1):         outer * idx_dim * ((inner << eb_code) >> 3)
//          arg4: flags
//                  bits[1:0]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                  bits[4:2]    = mode (0=gather, 1=index_select, 2=scatter_val,
//                                       3=scatter_src, 4=cat_slice_copy)
//                  bit 5 (0x20) = idx_is_i32 (1 -> i32 indices, 0 -> i64 with exact hi check)
//                  bit 6 (0x40) = idx_bcast_inner (1 -> index has stride 0 along inner; modes 0/2/3)
//                  bit 7 (0x80) = vec16_inner (16B v4i inner copy! Valid when 16B-aligned src/dst,
//                                 ((inner << eb_code) & 15) == 0, and
//                                 (mode == 1 || mode == 4 || idx_bcast_inner))
//                  bit 8 (0x100)= vec8_inner (8B v2i inner copy! Valid when 8B-aligned src/dst,
//                                 ((inner << eb_code) & 7) == 0, and
//                                 (mode == 1 || mode == 4 || idx_bcast_inner))
//          arg5: src_dim (mode 2 scatter_val: scalar_hi for 8B eb_code==3)
//          arg6: dst_dim
//          arg7: idx_dim (mode 4 cat_slice_copy: src_dim, i.e., slice length along cat dim)
//          arg8: inner (element count along innermost contiguous dim, >= 1)
//          arg9: aux (mode 4 cat_slice_copy: dim_off; mode 2 scatter_val: scalar_lo raw bits)
//        Launch Grid:
//          grid_x = ceil(total_items / 128).
//
//   4. build_b211_roll_spirv_mlir:
//      `metaflux_general_roll`
//      ABI: 7 params = 2 SSBO + 5 PushConstant (20 B), 0 B LDS,
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general_index` mode 8 (`roll`, 232 driver call sites + Swin/RoPE
//        `torch.roll`) across raw 1B/2B/4B/8B with 16B `v4i` inner-dim & 1D fast paths plus a
//        zero-UDiv 4-elem/thread arbitrary-shift 1D fast path!
//        Semantics: dst[..., coord, ...] = src[..., (coord + (start % dim_size)) % dim_size, ...].
//        SSBOs:
//          arg0 (W): dst (non-aliasing with src)
//          arg1 (R): src
//        PushConstants:
//          arg2: total_items
//                  scalar        (bit7=0,bit8=0,bit9=0): outer * dim_size * inner
//                  vec16_inner   (bit7=1): outer * dim_size * ((inner << eb_code) >> 4)
//                  vec16_1d      (bit8=1): (dim_size << eb_code) >> 4
//                  fast_1d_4elem (bit9=1): ceil(dim_size / 4)
//          arg3: flags
//                  bits[1:0]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                  bit 7 (0x80) = vec16_inner (16B v4i! ((inner << eb_code) & 15) == 0, 16B-aligned)
//                  bit 8 (0x100)= vec16_1d    (16B v4i 1D! outer==1 && inner==1,
//                                 ((dim_size << eb_code) & 15) == 0 && ((start << eb_code) & 15) == 0)
//                  bit 9 (0x200)= fast_1d_4elem (4 elems/thread 0-UDiv arbitrary-shift 1D roll!
//                                 outer==1 && inner==1, arbitrary dim_size & start)
//          arg4: dim_size (size of rolled dim, >= 1)
//          arg5: start (unsigned roll start offset; shader normalizes start % dim_size safely)
//          arg6: inner (product of dims inner to rolled dim, >= 1)
//        Launch Grid:
//          grid_x = ceil(total_items / 128).
//
//   5. build_b211_hist_lds_spirv_mlir:
//      `metaflux_general_hist_lds`
//      ABI: 9 params = 3 SSBO + 6 PushConstant (24 B), 8,192 B LDS (4 warp banks x 512 bins),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general_index` modes 12 (bincount, unweighted & weighted) and
//        13 (histc, f32/bf16/f16) — ZERO atomics, 100% deterministic, Wave32+Wave64 portable!
//        Uses 4 private warp banks x 512 bins + conflict-free subgroup ballot aggregation +
//        16B/8B vectorized streaming loads + bin-stripe tiling for arbitrary n_bins!
//        SSBOs:
//          arg0 (W): out (sub_mode 0/2: final out[n_bins]; sub_mode 1: tile_hists[num_tiles*n_bins])
//          arg1 (R): src (sub_mode 0/1: input[n_elems]; sub_mode 2: tile_hists[num_tiles*n_bins])
//          arg2 (R): weights (sub_mode 0/1 weighted bincount: weights[n_elems]; else dummy)
//        PushConstants:
//          arg3: n_elems (N in sub_mode 0/1; num_tiles in sub_mode 2)
//          arg4: n_bins (B >= 1, arbitrary; tiled in stripes of 512 if B > 512)
//          arg5: flags
//                  bits[1:0]    = dt (0=f32, 1=bf16, 2=f16 for histc & weighted bincount)
//                  bits[3:2]    = sub_mode (0=single_wg_fused [0 scratch],
//                                           1=multi_wg_tile_hist, 2=multi_wg_tile_reduce)
//                  bit 4 (0x10) = in_is_i32 (bincount only: 1=i32 input, 0=i64 input)
//                  bit 5 (0x20) = is_histc (1=histc, 0=bincount)
//                  bit 6 (0x40) = has_weights (bincount only: 1=weighted f32/bf16/f16, 0=i64 counts)
//                  bit 7 (0x80) = out_is_f32 (weighted bincount: 1 -> f32 out regardless of wt dt)
//          arg6: min_bits (IEEE-754 f32 bits of min for histc; 0 for bincount)
//          arg7: max_bits (IEEE-754 f32 bits of max for histc; 0 for bincount)
//          arg8: tile_size (elements per WG in sub_mode 1, e.g. ceil(N/num_tiles) rounded to 4;
//                           ignored in sub_mode 0/2)
//        Launch Grid:
//          sub_mode 0: grid_x = 1 (0 scratch, writes final out[n_bins])
//          sub_mode 1: grid_x = num_tiles (e.g. min(64, ceil(N / 4096)), writes u32/f32 tile_hists)
//          sub_mode 2: grid_x = ceil(n_bins / 128) (reduces tile_hists -> final out[n_bins])
//
//   6. build_b211_kth_radix_lds_spirv_mlir:
//      `metaflux_general_kth_radix_lds`
//      ABI: 9 params = 3 SSBO + 6 PushConstant (24 B), 4,096 B LDS (4 warp banks x 256 bins),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires O(N^2) fallback in `metaflux_general_topk` for `torch.kthvalue`, `torch.median`,
//        and `torch.nanmedian` across ARBITRARY N (especially N > 1024 up to 10^7!), 0 scratch,
//        0 atomics, Wave32+Wave64 portable!
//        4-pass 8-bit Radix Select (256 bins/pass in 4 KB LDS) + 1-pass exact tie-rank index
//        resolution (matches stable argsort bit-for-bit!) + 16B/8B vectorized streaming when
//        inner == 1 && (sbase & 3) == 0!
//        SSBOs:
//          arg0 (W): out_val (`[outer, inner]`, same dt as src)
//          arg1 (W): out_idx (`[outer, inner]`, i64 v2i `[idx, 0]`; skipped when bit7=1)
//          arg2 (R): src (`[outer, N, inner]`, f32/bf16/f16/i32)
//        PushConstants:
//          arg3: total_rows (`outer * inner`)
//          arg4: flags
//                  bits[1:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32)
//                  bit 2 (0x04) = largest (0=smallest/kthvalue/median, 1=largest)
//                  bit 5 (0x20) = median_mode (1=median/nanmedian, 0=kthvalue)
//                  bit 6 (0x40) = ignore_nan (1=nanmedian, 0=median)
//                  bit 7 (0x80) = skip_idx_write (1 -> do not write arg1)
//          arg5: N (slice length along reduction dim, >= 1)
//          arg6: K (1-based k in [1..N] for kthvalue; ignored when median_mode == 1)
//          arg7: inner (>= 1; inner == 1 triggers 16B/8B coalesced streaming fast path!)
//          arg8: src_outer_stride (0 -> default N * inner)
//        Launch Grid:
//          grid_x = total_rows (1 WG = 128 threads per row).

namespace b211 {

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
inline constexpr const char* kPWgI32 = "!spirv.ptr<i32, Workgroup>";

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

// Raw element copy (eb_mode: 0=1B, 1=2B, 2=4B, 3=8B) with ZERO format conversion.
inline void emit_raw_copy_eb(std::ostringstream& out, const std::string& tag, int eb_mode,
                             const std::string& sp_ssa, const std::string& dp_ssa) {
  if (eb_mode == 0) {
    out << "            %rcsp_" << tag << " = spirv.AccessChain %b1_i8[%c0, " << sp_ssa
        << "] : " << kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "            %rcdp_" << tag << " = spirv.AccessChain %b0_i8[%c0, " << dp_ssa
        << "] : " << kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "            %rcv_" << tag << " = spirv.Load \"StorageBuffer\" %rcsp_" << tag << " : i8\n"
        << "            spirv.Store \"StorageBuffer\" %rcdp_" << tag << ", %rcv_" << tag << " : i8\n";
  } else if (eb_mode == 1) {
    out << "            %rcsp_" << tag << " = spirv.AccessChain %b1_i16[%c0, " << sp_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %rcdp_" << tag << " = spirv.AccessChain %b0_i16[%c0, " << dp_ssa
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %rcv_" << tag << " = spirv.Load \"StorageBuffer\" %rcsp_" << tag << " : i16\n"
        << "            spirv.Store \"StorageBuffer\" %rcdp_" << tag << ", %rcv_" << tag << " : i16\n";
  } else if (eb_mode == 2) {
    out << "            %rcsp_" << tag << " = spirv.AccessChain %b1_i32[%c0, " << sp_ssa
        << "] : " << kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %rcdp_" << tag << " = spirv.AccessChain %b0_i32[%c0, " << dp_ssa
        << "] : " << kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %rcv_" << tag << " = spirv.Load \"StorageBuffer\" %rcsp_" << tag << " : i32\n"
        << "            spirv.Store \"StorageBuffer\" %rcdp_" << tag << ", %rcv_" << tag << " : i32\n";
  } else {
    out << "            %rcsp_" << tag << " = spirv.AccessChain %b1_v2i[%c0, " << sp_ssa
        << "] : " << kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %rcdp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, " << dp_ssa
        << "] : " << kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %rcv_" << tag << " = spirv.Load \"StorageBuffer\" %rcsp_" << tag
        << " : vector<2xi32>\n"
        << "            spirv.Store \"StorageBuffer\" %rcdp_" << tag << ", %rcv_" << tag
        << " : vector<2xi32>\n";
  }
}

// Wave32 + Wave64 portable subgroup inclusive + exclusive prefix sum on i32.
// Requires: %lane, %lane_gt0, %lane_m1, %is_sg64, %c0, %c32, %v_wtmp.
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
        << "            %wad_" << sp << " = spirv.IAdd " << cur << ", %wpv_" << sp << " : i32\n"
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
      << "              %wad64_" << pfx << " = spirv.IAdd " << cur << ", %wpv64_" << pfx << " : i32\n"
      << "              %wnx64_" << pfx << " = spirv.Select %wok64_" << pfx << ", %wad64_" << pfx
      << ", " << cur << " : i1, i32\n"
      << "              spirv.Store \"Function\" %v_wtmp, %wnx64_" << pfx << " : i32\n"
      << "              spirv.Branch ^w64d_" << pfx << "\n"
      << "            ^w64d_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_inc << " = spirv.Load \"Function\" %v_wtmp : i32\n"
      << "            %wpl_" << pfx << " = spirv.GroupNonUniformShuffle <Subgroup> " << out_inc
      << ", %lane_m1 : i32, i32\n"
      << "            " << out_excl << " = spirv.Select %lane_gt0, %wpl_" << pfx
      << ", %c0 : i1, i32\n";
}

// Zero-atomic Wave32 + Wave64 portable conflict-free subgroup ballot histogram accumulation
// into a per-warp private LDS bank: shHist[bank_base + my_bin] += count (or weighted float sum).
// MUST be entered uniformly by ALL lanes in the subgroup!
// Requires: %is_sg64, %lane, %c0, %c32, %v_act (i1), %v_wsum (f32, only if weighted),
//           %c1,%c2,%c4,%c8,%c16 (only if weighted), %z_f (only if weighted).
inline void emit_warp_ballot_hist_add(std::ostringstream& out, const std::string& tag,
                                      const char* sh_ty, const std::string& sh_ptr,
                                      const std::string& bank_base, const std::string& valid_i1,
                                      const std::string& bin_i32, bool weighted,
                                      const std::string& wt_f32 = "") {
  out << "            spirv.Store \"Function\" %v_act, " << valid_i1 << " : i1\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^bh_h_" << tag << "\n"
      << "            ^bh_h_" << tag << ":\n"
      << "              %ba_" << tag << " = spirv.Load \"Function\" %v_act : i1\n"
      << "              %bv_" << tag << " = spirv.GroupNonUniformBallot <Subgroup> %ba_" << tag
      << " : vector<4xi32>\n"
      << "              %b0_" << tag << " = spirv.CompositeExtract %bv_" << tag
      << "[0 : i32] : vector<4xi32>\n"
      << "              %b1r_" << tag << " = spirv.CompositeExtract %bv_" << tag
      << "[1 : i32] : vector<4xi32>\n"
      << "              %b1_" << tag << " = spirv.Select %is_sg64, %b1r_" << tag
      << ", %c0 : i1, i32\n"
      << "              %bor_" << tag << " = spirv.BitwiseOr %b0_" << tag << ", %b1_" << tag
      << " : i32\n"
      << "              %bany_" << tag << " = spirv.INotEqual %bor_" << tag << ", %c0 : i32\n"
      << "              spirv.BranchConditional %bany_" << tag << ", ^bh_b_" << tag << ", ^bh_e_"
      << tag << "\n"
      << "            ^bh_b_" << tag << ":\n"
      << "              %b0nz_" << tag << " = spirv.INotEqual %b0_" << tag << ", %c0 : i32\n"
      << "              %l0_" << tag << " = spirv.GL.FindILsb %b0_" << tag << " : i32\n"
      << "              %l1r_" << tag << " = spirv.GL.FindILsb %b1_" << tag << " : i32\n"
      << "              %l1_" << tag << " = spirv.IAdd %l1r_" << tag << ", %c32 : i32\n"
      << "              %ldr_" << tag << " = spirv.Select %b0nz_" << tag << ", %l0_" << tag
      << ", %l1_" << tag << " : i1, i32\n"
      << "              %tbin_" << tag << " = spirv.GroupNonUniformShuffle <Subgroup> " << bin_i32
      << ", %ldr_" << tag << " : i32, i32\n"
      << "              %beq_" << tag << " = spirv.IEqual " << bin_i32 << ", %tbin_" << tag
      << " : i32\n"
      << "              %bmt_" << tag << " = spirv.LogicalAnd %ba_" << tag << ", %beq_" << tag
      << " : i1\n";
  if (!weighted) {
    out << "              %mv_" << tag << " = spirv.GroupNonUniformBallot <Subgroup> %bmt_" << tag
        << " : vector<4xi32>\n"
        << "              %m0_" << tag << " = spirv.CompositeExtract %mv_" << tag
        << "[0 : i32] : vector<4xi32>\n"
        << "              %m1r_" << tag << " = spirv.CompositeExtract %mv_" << tag
        << "[1 : i32] : vector<4xi32>\n"
        << "              %m1_" << tag << " = spirv.Select %is_sg64, %m1r_" << tag
        << ", %c0 : i1, i32\n"
        << "              %c0_" << tag << " = spirv.BitCount %m0_" << tag << " : i32\n"
        << "              %c1_" << tag << " = spirv.BitCount %m1_" << tag << " : i32\n"
        << "              %cnt_" << tag << " = spirv.IAdd %c0_" << tag << ", %c1_" << tag
        << " : i32\n"
        << "              %isldr_" << tag << " = spirv.IEqual %lane, %ldr_" << tag << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %isldr_" << tag << ", ^bh_u_" << tag
        << ", ^bh_ue_" << tag << "\n"
        << "              ^bh_u_" << tag << ":\n"
        << "                %sl_" << tag << " = spirv.IAdd " << bank_base << ", %tbin_" << tag
        << " : i32\n"
        << "                %hp_" << tag << " = spirv.AccessChain " << sh_ptr << "[%sl_" << tag
        << "] : " << sh_ty << ", i32 -> " << kPWgI32 << "\n"
        << "                %old_" << tag << " = spirv.Load \"Workgroup\" %hp_" << tag << " : i32\n"
        << "                %nw_" << tag << " = spirv.IAdd %old_" << tag << ", %cnt_" << tag
        << " : i32\n"
        << "                spirv.Store \"Workgroup\" %hp_" << tag << ", %nw_" << tag << " : i32\n"
        << "                spirv.Branch ^bh_ue_" << tag << "\n"
        << "              ^bh_ue_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  } else {
    out << "              %ws0_" << tag << " = spirv.Select %bmt_" << tag << ", " << wt_f32
        << ", %z_f : i1, f32\n";
    const char* const xm[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    for (int s = 0; s < 5; ++s) {
      out << "              %wp" << s << "_" << tag
          << " = spirv.GroupNonUniformShuffleXor <Subgroup> %ws" << s << "_" << tag << ", " << xm[s]
          << " : f32, i32\n"
          << "              %ws" << (s + 1) << "_" << tag << " = spirv.FAdd %ws" << s << "_" << tag
          << ", %wp" << s << "_" << tag << " : f32\n";
    }
    out << "              spirv.Store \"Function\" %v_wsum, %ws5_" << tag << " : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sg64, ^bw64_" << tag << ", ^bw64d_" << tag
        << "\n"
        << "              ^bw64_" << tag << ":\n"
        << "                %wp5_" << tag << " = spirv.GroupNonUniformShuffleXor <Subgroup> %ws5_"
        << tag << ", %c32 : f32, i32\n"
        << "                %ws6_" << tag << " = spirv.FAdd %ws5_" << tag << ", %wp5_" << tag
        << " : f32\n"
        << "                spirv.Store \"Function\" %v_wsum, %ws6_" << tag << " : f32\n"
        << "                spirv.Branch ^bw64d_" << tag << "\n"
        << "              ^bw64d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %wsum_" << tag << " = spirv.Load \"Function\" %v_wsum : f32\n"
        << "              %isldr_" << tag << " = spirv.IEqual %lane, %ldr_" << tag << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %isldr_" << tag << ", ^bh_u_" << tag
        << ", ^bh_ue_" << tag << "\n"
        << "              ^bh_u_" << tag << ":\n"
        << "                %sl_" << tag << " = spirv.IAdd " << bank_base << ", %tbin_" << tag
        << " : i32\n"
        << "                %hp_" << tag << " = spirv.AccessChain " << sh_ptr << "[%sl_" << tag
        << "] : " << sh_ty << ", i32 -> " << kPWgI32 << "\n"
        << "                %oldi_" << tag << " = spirv.Load \"Workgroup\" %hp_" << tag
        << " : i32\n"
        << "                %oldf_" << tag << " = spirv.Bitcast %oldi_" << tag << " : i32 to f32\n"
        << "                %nwf_" << tag << " = spirv.FAdd %oldf_" << tag << ", %wsum_" << tag
        << " : f32\n"
        << "                %nwi_" << tag << " = spirv.Bitcast %nwf_" << tag << " : f32 to i32\n"
        << "                spirv.Store \"Workgroup\" %hp_" << tag << ", %nwi_" << tag << " : i32\n"
        << "                spirv.Branch ^bh_ue_" << tag << "\n"
        << "              ^bh_ue_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              %bnm_" << tag << " = spirv.LogicalNot %bmt_" << tag << " : i1\n"
      << "              %bna_" << tag << " = spirv.LogicalAnd %ba_" << tag << ", %bnm_" << tag
      << " : i1\n"
      << "              spirv.Store \"Function\" %v_act, %bna_" << tag << " : i1\n"
      << "              spirv.Branch ^bh_h_" << tag << "\n"
      << "            ^bh_e_" << tag << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
}

// Convert IEEE-754 f32 -> monotone unsigned 32-bit key (0=smallest .. 0xFFFFFFFF=NaN),
// with optional bitwise-NOT when %largest == true (so largest sorts smallest & NaN sorts first!).
// Requires: %c0, %c_sign (0x80000000), %c_abs (0x7FFFFFFF), %c_inf (0x7F800000),
//           %c_qnan (0x7FC00000), %c_m1 (-1), %largest (i1).
inline void emit_f32_to_ord_key(std::ostringstream& out, const std::string& tag,
                                const std::string& f_ssa, const std::string& out_k,
                                const std::string& out_isnan = "") {
  out << "            %ku0_" << tag << " = spirv.Bitcast " << f_ssa << " : f32 to i32\n"
      << "            %kn0_" << tag << " = spirv.IEqual %ku0_" << tag << ", %c_sign : i32\n"
      << "            %ku1_" << tag << " = spirv.Select %kn0_" << tag << ", %c0, %ku0_" << tag
      << " : i1, i32\n"
      << "            %kab_" << tag << " = spirv.BitwiseAnd %ku1_" << tag << ", %c_abs : i32\n"
      << "            %kna_" << tag << " = spirv.UGreaterThan %kab_" << tag << ", %c_inf : i32\n"
      << "            %ku2_" << tag << " = spirv.Select %kna_" << tag << ", %c_qnan, %ku1_" << tag
      << " : i1, i32\n"
      << "            %kng_" << tag << " = spirv.SLessThan %ku2_" << tag << ", %c0 : i32\n"
      << "            %kxn_" << tag << " = spirv.BitwiseXor %ku2_" << tag << ", %c_m1 : i32\n"
      << "            %kxp_" << tag << " = spirv.BitwiseXor %ku2_" << tag << ", %c_sign : i32\n"
      << "            %k0_" << tag << " = spirv.Select %kng_" << tag << ", %kxn_" << tag << ", %kxp_"
      << tag << " : i1, i32\n"
      << "            %k1_" << tag << " = spirv.Select %kna_" << tag << ", %c_m1, %k0_" << tag
      << " : i1, i32\n"
      << "            %kinv_" << tag << " = spirv.BitwiseXor %k1_" << tag << ", %c_m1 : i32\n"
      << "            " << out_k << " = spirv.Select %largest, %kinv_" << tag << ", %k1_" << tag
      << " : i1, i32\n";
  if (!out_isnan.empty()) {
    out << "            " << out_isnan << " = spirv.LogicalAnd %kna_" << tag << ", %kna_" << tag
        << " : i1\n";
  }
}

}  // namespace b211

// =============================================================================
// Immediate Upgrade A (100% ABI-Preserving): metaflux_general_rnn_cell
//   16 params = 8 SSBO + 8 PushConstant (32 B), 0 B LDS, LocalSize = 128
//   Hoists dt (f32 / bf16 / f16) completely OUTSIDE lstm/gru fwd & bwd,
//   contiguous VMEM load clauses, B == 1 zero-div fast path, NaN-safe BF16 RNE!
// =============================================================================
std::string build_b211_general_rnn_cell_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    const char* const nw = (i >= 3U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n";
  }
  for (std::size_t i = 8U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %pos20_f = spirv.Constant 2.000000e+01 : f32\n"
      << "    %neg20_f = spirv.Constant -2.000000e+01 : f32\n"
      << "    %pos88_f = spirv.Constant 8.800000e+01 : f32\n"
      << "    %neg88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b211::kSbF32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI16
        << "\n";
  }
  const char* const s_names[8] = {"total", "flags", "B", "H",
                                  "ig_stride0", "hg_stride0", "h_stride0", "ws_stride0"};
  for (std::size_t si = 0U; si < 8U; ++si) {
    const std::size_t ai = 8U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b211::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_sig = [&](const std::string& pfx, const std::string& x_ssa,
                      const std::string& out_ssa) {
    out << "            %snx_" << pfx << " = spirv.FNegate " << x_ssa << " : f32\n"
        << "            %scl_" << pfx << " = spirv.GL.FClamp %snx_" << pfx
        << ", %neg88_f, %pos88_f : f32\n"
        << "            %sex_" << pfx << " = spirv.GL.Exp %scl_" << pfx << " : f32\n"
        << "            %sdn_" << pfx << " = spirv.FAdd %one_f, %sex_" << pfx << " : f32\n"
        << "            " << out_ssa << " = spirv.FDiv %one_f, %sdn_" << pfx << " : f32\n";
  };
  auto emit_th = [&](const std::string& pfx, const std::string& x_ssa, const std::string& out_ssa) {
    out << "            %tcl_" << pfx << " = spirv.GL.FClamp " << x_ssa
        << ", %neg20_f, %pos20_f : f32\n"
        << "            " << out_ssa << " = spirv.GL.Tanh %tcl_" << pfx << " : f32\n";
  };

  auto emit_rnn_body_dt = [&](const std::string& dt, int dm) {
    const std::string lf_lbl = (dm == 0) ? "lstm_fwd" : ("lf_" + dt);
    const std::string lb_lbl = (dm == 0) ? "lstm_bwd" : ("lb_" + dt);
    const std::string gf_lbl = (dm == 0) ? "gru_fwd" : ("gf_" + dt);
    const std::string gb_lbl = (dm == 0) ? "gru_bwd" : ("gb_" + dt);
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_gru, ^gru_" << dt << ", ^lstm_" << dt << "\n"
        << "        ^lstm_" << dt << ":\n"
        << "          %islf_" << dt << " = spirv.IEqual %cm, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %islf_" << dt << ", ^" << lf_lbl << ", ^" << lb_lbl
        << "\n"
        << "          ^" << lf_lbl << ":\n";
    b211::emit_load_f32_dt(out, "lfi0_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_b", "%lfi0_" + dt);
    b211::emit_load_f32_dt(out, "lfi1_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_1", "%lfi1_" + dt);
    b211::emit_load_f32_dt(out, "lfi2_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_2", "%lfi2_" + dt);
    b211::emit_load_f32_dt(out, "lfi3_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_3", "%lfi3_" + dt);
    b211::emit_load_f32_dt(out, "lfh0_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_b", "%lfh0_" + dt);
    b211::emit_load_f32_dt(out, "lfh1_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_1", "%lfh1_" + dt);
    b211::emit_load_f32_dt(out, "lfh2_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_2", "%lfh2_" + dt);
    b211::emit_load_f32_dt(out, "lfh3_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_3", "%lfh3_" + dt);
    b211::emit_load_f32_dt(out, "lfcx_" + dt, dm, "%b5_f32", "%b5_i16", "%h_off", "%lfcx_" + dt);
    for (int g = 0; g < 4; ++g) {
      out << "            %lfs" << g << "_" << dt << " = spirv.FAdd %lfi" << g << "_" << dt
          << ", %lfh" << g << "_" << dt << " : f32\n"
          << "            spirv.Store \"Function\" %v_b" << g << ", %lfs" << g << "_" << dt
          << " : f32\n";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_bias, ^lfb_" << dt << ", ^lfbe_" << dt << "\n"
        << "            ^lfb_" << dt << ":\n";
    const char* bi_idx[4] = {"%h_i", "%bi_1", "%bi_2", "%bi_3"};
    for (int g = 0; g < 4; ++g) {
      b211::emit_load_f32_dt(out, "lfib" + std::to_string(g) + "_" + dt, dm, "%b6_f32", "%b6_i16",
                             bi_idx[g], "%lfib" + std::to_string(g) + "_" + dt);
    }
    for (int g = 0; g < 4; ++g) {
      b211::emit_load_f32_dt(out, "lfhb" + std::to_string(g) + "_" + dt, dm, "%b7_f32", "%b7_i16",
                             bi_idx[g], "%lfhb" + std::to_string(g) + "_" + dt);
    }
    for (int g = 0; g < 4; ++g) {
      out << "              %lfba" << g << "_" << dt << " = spirv.FAdd %lfib" << g << "_" << dt
          << ", %lfhb" << g << "_" << dt << " : f32\n"
          << "              %lfgb" << g << "_" << dt << " = spirv.FAdd %lfs" << g << "_" << dt
          << ", %lfba" << g << "_" << dt << " : f32\n"
          << "              spirv.Store \"Function\" %v_b" << g << ", %lfgb" << g << "_" << dt
          << " : f32\n";
    }
    out << "              spirv.Branch ^lfbe_" << dt << "\n"
        << "            ^lfbe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    for (int g = 0; g < 4; ++g) {
      out << "            %lfx" << g << "_" << dt << " = spirv.Load \"Function\" %v_b" << g
          << " : f32\n";
    }
    emit_sig("lfi_" + dt, "%lfx0_" + dt, "%lfgi_" + dt);
    emit_sig("lff_" + dt, "%lfx1_" + dt, "%lfgf_" + dt);
    emit_th("lfg_" + dt, "%lfx2_" + dt, "%lfgg_" + dt);
    emit_sig("lfo_" + dt, "%lfx3_" + dt, "%lfgo_" + dt);
    out << "            %lffcx_" << dt << " = spirv.FMul %lfgf_" << dt << ", %lfcx_" << dt
        << " : f32\n"
        << "            %lfcy_" << dt << " = spirv.GL.Fma %lfgi_" << dt << ", %lfgg_" << dt
        << ", %lffcx_" << dt << " : f32\n";
    emit_th("lfcy_" + dt, "%lfcy_" + dt, "%lftcy_" + dt);
    out << "            %lfhy_" << dt << " = spirv.FMul %lfgo_" << dt << ", %lftcy_" << dt
        << " : f32\n";
    b211::emit_store_f32_dt(out, "lfhy_" + dt, dm, "%b0_f32", "%b0_i16", "%h_off", "%lfhy_" + dt);
    b211::emit_store_f32_dt(out, "lfcy_" + dt, dm, "%b1_f32", "%b1_i16", "%h_off", "%lfcy_" + dt);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_ws, ^lfw_" << dt << ", ^lfwe_" << dt << "\n"
        << "            ^lfw_" << dt << ":\n";
    b211::emit_store_f32_dt(out, "lfw0_" + dt, dm, "%b2_f32", "%b2_i16", "%ws_b", "%lfgi_" + dt);
    b211::emit_store_f32_dt(out, "lfw1_" + dt, dm, "%b2_f32", "%b2_i16", "%ws_1", "%lfgf_" + dt);
    b211::emit_store_f32_dt(out, "lfw2_" + dt, dm, "%b2_f32", "%b2_i16", "%ws_2", "%lfgg_" + dt);
    b211::emit_store_f32_dt(out, "lfw3_" + dt, dm, "%b2_f32", "%b2_i16", "%ws_3", "%lfgo_" + dt);
    out << "              spirv.Branch ^lfwe_" << dt << "\n"
        << "            ^lfwe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ld_" << dt << "\n"
        // lstm_bwd
        << "          ^" << lb_lbl << ":\n"
        << "            spirv.Store \"Function\" %v_gh, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_gc, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_gh, ^lbgh_" << dt << ", ^lbghe_" << dt << "\n"
        << "            ^lbgh_" << dt << ":\n";
    b211::emit_load_f32_dt(out, "lbgh_" + dt, dm, "%b3_f32", "%b3_i16", "%h_off", "%lbghv_" + dt);
    out << "              spirv.Store \"Function\" %v_gh, %lbghv_" << dt << " : f32\n"
        << "              spirv.Branch ^lbghe_" << dt << "\n"
        << "            ^lbghe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_gc, ^lbgc_" << dt << ", ^lbgce_" << dt << "\n"
        << "            ^lbgc_" << dt << ":\n";
    b211::emit_load_f32_dt(out, "lbgc_" + dt, dm, "%b4_f32", "%b4_i16", "%h_off", "%lbgcv_" + dt);
    out << "              spirv.Store \"Function\" %v_gc, %lbgcv_" << dt << " : f32\n"
        << "              spirv.Branch ^lbgce_" << dt << "\n"
        << "            ^lbgce_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %lbghf_" << dt << " = spirv.Load \"Function\" %v_gh : f32\n"
        << "            %lbgcf_" << dt << " = spirv.Load \"Function\" %v_gc : f32\n";
    b211::emit_load_f32_dt(out, "lbcx_" + dt, dm, "%b5_f32", "%b5_i16", "%h_off", "%lbcx_" + dt);
    b211::emit_load_f32_dt(out, "lbcy_" + dt, dm, "%b6_f32", "%b6_i16", "%h_off", "%lbcy_" + dt);
    b211::emit_load_f32_dt(out, "lbw0_" + dt, dm, "%b7_f32", "%b7_i16", "%ws_b", "%lbgi_" + dt);
    b211::emit_load_f32_dt(out, "lbw1_" + dt, dm, "%b7_f32", "%b7_i16", "%ws_1", "%lbgf_" + dt);
    b211::emit_load_f32_dt(out, "lbw2_" + dt, dm, "%b7_f32", "%b7_i16", "%ws_2", "%lbgg_" + dt);
    b211::emit_load_f32_dt(out, "lbw3_" + dt, dm, "%b7_f32", "%b7_i16", "%ws_3", "%lbgo_" + dt);
    emit_th("lbcy_" + dt, "%lbcy_" + dt, "%lbtc_" + dt);
    out << "            %lbomi_" << dt << " = spirv.FSub %one_f, %lbgi_" << dt << " : f32\n"
        << "            %lbomf_" << dt << " = spirv.FSub %one_f, %lbgf_" << dt << " : f32\n"
        << "            %lbomo_" << dt << " = spirv.FSub %one_f, %lbgo_" << dt << " : f32\n"
        << "            %lbtc2_" << dt << " = spirv.FMul %lbtc_" << dt << ", %lbtc_" << dt << " : f32\n"
        << "            %lb1tc2_" << dt << " = spirv.FSub %one_f, %lbtc2_" << dt << " : f32\n"
        << "            %lbgg2_" << dt << " = spirv.FMul %lbgg_" << dt << ", %lbgg_" << dt << " : f32\n"
        << "            %lb1gg2_" << dt << " = spirv.FSub %one_f, %lbgg2_" << dt << " : f32\n"
        << "            %lbgho_" << dt << " = spirv.FMul %lbghf_" << dt << ", %lbgo_" << dt << " : f32\n"
        << "            %lbdcy_" << dt << " = spirv.GL.Fma %lbgho_" << dt << ", %lb1tc2_" << dt
        << ", %lbgcf_" << dt << " : f32\n"
        << "            %lbdo0_" << dt << " = spirv.FMul %lbghf_" << dt << ", %lbtc_" << dt << " : f32\n"
        << "            %lbdo1_" << dt << " = spirv.FMul %lbdo0_" << dt << ", %lbgo_" << dt << " : f32\n"
        << "            %lbdo_" << dt << " = spirv.FMul %lbdo1_" << dt << ", %lbomo_" << dt << " : f32\n"
        << "            %lbdi0_" << dt << " = spirv.FMul %lbdcy_" << dt << ", %lbgg_" << dt << " : f32\n"
        << "            %lbdi1_" << dt << " = spirv.FMul %lbdi0_" << dt << ", %lbgi_" << dt << " : f32\n"
        << "            %lbdi_" << dt << " = spirv.FMul %lbdi1_" << dt << ", %lbomi_" << dt << " : f32\n"
        << "            %lbdf0_" << dt << " = spirv.FMul %lbdcy_" << dt << ", %lbcx_" << dt << " : f32\n"
        << "            %lbdf1_" << dt << " = spirv.FMul %lbdf0_" << dt << ", %lbgf_" << dt << " : f32\n"
        << "            %lbdf_" << dt << " = spirv.FMul %lbdf1_" << dt << ", %lbomf_" << dt << " : f32\n"
        << "            %lbdg0_" << dt << " = spirv.FMul %lbdcy_" << dt << ", %lbgi_" << dt << " : f32\n"
        << "            %lbdg_" << dt << " = spirv.FMul %lbdg0_" << dt << ", %lb1gg2_" << dt << " : f32\n"
        << "            %lbdcx_" << dt << " = spirv.FMul %lbdcy_" << dt << ", %lbgf_" << dt << " : f32\n";
    b211::emit_store_f32_dt(out, "lbg0_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_b", "%lbdi_" + dt);
    b211::emit_store_f32_dt(out, "lbg1_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_1", "%lbdf_" + dt);
    b211::emit_store_f32_dt(out, "lbg2_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_2", "%lbdg_" + dt);
    b211::emit_store_f32_dt(out, "lbg3_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_3", "%lbdo_" + dt);
    b211::emit_store_f32_dt(out, "lbcxs_" + dt, dm, "%b1_f32", "%b1_i16", "%h_off", "%lbdcx_" + dt);
    out << "            spirv.Branch ^ld_" << dt << "\n"
        << "          ^ld_" << dt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cm_d_" << dt << "\n"
        // GRU (cell_mode 2 = fwd, 3 = bwd)
        << "        ^gru_" << dt << ":\n"
        << "          %isgf_" << dt << " = spirv.IEqual %cm, %c2 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %isgf_" << dt << ", ^" << gf_lbl << ", ^" << gb_lbl
        << "\n"
        << "          ^" << gf_lbl << ":\n";
    b211::emit_load_f32_dt(out, "gfi0_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_b", "%gfi0_" + dt);
    b211::emit_load_f32_dt(out, "gfi1_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_1", "%gfi1_" + dt);
    b211::emit_load_f32_dt(out, "gfi2_" + dt, dm, "%b3_f32", "%b3_i16", "%ig_2", "%gfi2_" + dt);
    b211::emit_load_f32_dt(out, "gfh0_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_b", "%gfh0_" + dt);
    b211::emit_load_f32_dt(out, "gfh1_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_1", "%gfh1_" + dt);
    b211::emit_load_f32_dt(out, "gfh2_" + dt, dm, "%b4_f32", "%b4_i16", "%hg_2", "%gfh2_" + dt);
    b211::emit_load_f32_dt(out, "gfhx_" + dt, dm, "%b5_f32", "%b5_i16", "%h_off", "%gfhx_" + dt);
    out << "            %gfs0_" << dt << " = spirv.FAdd %gfi0_" << dt << ", %gfh0_" << dt << " : f32\n"
        << "            %gfs1_" << dt << " = spirv.FAdd %gfi1_" << dt << ", %gfh1_" << dt << " : f32\n"
        << "            spirv.Store \"Function\" %v_b0, %gfs0_" << dt << " : f32\n"
        << "            spirv.Store \"Function\" %v_b1, %gfs1_" << dt << " : f32\n"
        << "            spirv.Store \"Function\" %v_b2, %gfi2_" << dt << " : f32\n"
        << "            spirv.Store \"Function\" %v_b3, %gfh2_" << dt << " : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_bias, ^gfb_" << dt << ", ^gfbe_" << dt << "\n"
        << "            ^gfb_" << dt << ":\n";
    for (int g = 0; g < 3; ++g) {
      b211::emit_load_f32_dt(out, "gfib" + std::to_string(g) + "_" + dt, dm, "%b6_f32", "%b6_i16",
                             bi_idx[g], "%gfib" + std::to_string(g) + "_" + dt);
    }
    for (int g = 0; g < 3; ++g) {
      b211::emit_load_f32_dt(out, "gfhb" + std::to_string(g) + "_" + dt, dm, "%b7_f32", "%b7_i16",
                             bi_idx[g], "%gfhb" + std::to_string(g) + "_" + dt);
    }
    out << "              %gfba0_" << dt << " = spirv.FAdd %gfib0_" << dt << ", %gfhb0_" << dt
        << " : f32\n"
        << "              %gfba1_" << dt << " = spirv.FAdd %gfib1_" << dt << ", %gfhb1_" << dt
        << " : f32\n"
        << "              %gfg0_" << dt << " = spirv.FAdd %gfs0_" << dt << ", %gfba0_" << dt
        << " : f32\n"
        << "              %gfg1_" << dt << " = spirv.FAdd %gfs1_" << dt << ", %gfba1_" << dt
        << " : f32\n"
        << "              %gfi2b_" << dt << " = spirv.FAdd %gfi2_" << dt << ", %gfib2_" << dt
        << " : f32\n"
        << "              %gfh2b_" << dt << " = spirv.FAdd %gfh2_" << dt << ", %gfhb2_" << dt
        << " : f32\n"
        << "              spirv.Store \"Function\" %v_b0, %gfg0_" << dt << " : f32\n"
        << "              spirv.Store \"Function\" %v_b1, %gfg1_" << dt << " : f32\n"
        << "              spirv.Store \"Function\" %v_b2, %gfi2b_" << dt << " : f32\n"
        << "              spirv.Store \"Function\" %v_b3, %gfh2b_" << dt << " : f32\n"
        << "              spirv.Branch ^gfbe_" << dt << "\n"
        << "            ^gfbe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %gfx0_" << dt << " = spirv.Load \"Function\" %v_b0 : f32\n"
        << "            %gfx1_" << dt << " = spirv.Load \"Function\" %v_b1 : f32\n"
        << "            %gfix2_" << dt << " = spirv.Load \"Function\" %v_b2 : f32\n"
        << "            %gfhx2_" << dt << " = spirv.Load \"Function\" %v_b3 : f32\n";
    emit_sig("gfr_" + dt, "%gfx0_" + dt, "%gfr_" + dt);
    emit_sig("gfz_" + dt, "%gfx1_" + dt, "%gfz_" + dt);
    out << "            %gfna_" << dt << " = spirv.GL.Fma %gfr_" << dt << ", %gfhx2_" << dt
        << ", %gfix2_" << dt << " : f32\n";
    emit_th("gfn_" + dt, "%gfna_" + dt, "%gfn_" + dt);
    out << "            %gfhmn_" << dt << " = spirv.FSub %gfhx_" << dt << ", %gfn_" << dt << " : f32\n"
        << "            %gfhy_" << dt << " = spirv.GL.Fma %gfz_" << dt << ", %gfhmn_" << dt
        << ", %gfn_" << dt << " : f32\n";
    b211::emit_store_f32_dt(out, "gfhy_" + dt, dm, "%b0_f32", "%b0_i16", "%h_off", "%gfhy_" + dt);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_ws, ^gfw_" << dt << ", ^gfwe_" << dt << "\n"
        << "            ^gfw_" << dt << ":\n";
    b211::emit_store_f32_dt(out, "gfw0_" + dt, dm, "%b1_f32", "%b1_i16", "%ws_b", "%gfr_" + dt);
    b211::emit_store_f32_dt(out, "gfw1_" + dt, dm, "%b1_f32", "%b1_i16", "%ws_1", "%gfz_" + dt);
    b211::emit_store_f32_dt(out, "gfw2_" + dt, dm, "%b1_f32", "%b1_i16", "%ws_2", "%gfn_" + dt);
    b211::emit_store_f32_dt(out, "gfw3_" + dt, dm, "%b1_f32", "%b1_i16", "%ws_3", "%gfhx_" + dt);
    b211::emit_store_f32_dt(out, "gfw4_" + dt, dm, "%b1_f32", "%b1_i16", "%ws_4", "%gfhx2_" + dt);
    out << "              spirv.Branch ^gfwe_" << dt << "\n"
        << "            ^gfwe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gd_" << dt << "\n"
        // gru_bwd
        << "          ^" << gb_lbl << ":\n"
        << "            spirv.Store \"Function\" %v_gh, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_gh, ^gbgh_" << dt << ", ^gbghe_" << dt << "\n"
        << "            ^gbgh_" << dt << ":\n";
    b211::emit_load_f32_dt(out, "gbgh_" + dt, dm, "%b3_f32", "%b3_i16", "%h_off", "%gbghv_" + dt);
    out << "              spirv.Store \"Function\" %v_gh, %gbghv_" << dt << " : f32\n"
        << "              spirv.Branch ^gbghe_" << dt << "\n"
        << "            ^gbghe_" << dt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %gbghf_" << dt << " = spirv.Load \"Function\" %v_gh : f32\n";
    b211::emit_load_f32_dt(out, "gbw0_" + dt, dm, "%b4_f32", "%b4_i16", "%ws_b", "%gbr_" + dt);
    b211::emit_load_f32_dt(out, "gbw1_" + dt, dm, "%b4_f32", "%b4_i16", "%ws_1", "%gbz_" + dt);
    b211::emit_load_f32_dt(out, "gbw2_" + dt, dm, "%b4_f32", "%b4_i16", "%ws_2", "%gbn_" + dt);
    b211::emit_load_f32_dt(out, "gbw3_" + dt, dm, "%b4_f32", "%b4_i16", "%ws_3", "%gbhx_" + dt);
    b211::emit_load_f32_dt(out, "gbw4_" + dt, dm, "%b4_f32", "%b4_i16", "%ws_4", "%gbh2_" + dt);
    out << "            %gbomr_" << dt << " = spirv.FSub %one_f, %gbr_" << dt << " : f32\n"
        << "            %gbomz_" << dt << " = spirv.FSub %one_f, %gbz_" << dt << " : f32\n"
        << "            %gbn2_" << dt << " = spirv.FMul %gbn_" << dt << ", %gbn_" << dt << " : f32\n"
        << "            %gb1n2_" << dt << " = spirv.FSub %one_f, %gbn2_" << dt << " : f32\n"
        << "            %gbhmn_" << dt << " = spirv.FSub %gbhx_" << dt << ", %gbn_" << dt << " : f32\n"
        << "            %gbdz0_" << dt << " = spirv.FMul %gbghf_" << dt << ", %gbhmn_" << dt << " : f32\n"
        << "            %gbdz1_" << dt << " = spirv.FMul %gbdz0_" << dt << ", %gbz_" << dt << " : f32\n"
        << "            %gbdz_" << dt << " = spirv.FMul %gbdz1_" << dt << ", %gbomz_" << dt << " : f32\n"
        << "            %gbdn0_" << dt << " = spirv.FMul %gbghf_" << dt << ", %gbomz_" << dt << " : f32\n"
        << "            %gbdn_" << dt << " = spirv.FMul %gbdn0_" << dt << ", %gb1n2_" << dt << " : f32\n"
        << "            %gbdr0_" << dt << " = spirv.FMul %gbdn_" << dt << ", %gbh2_" << dt << " : f32\n"
        << "            %gbdr1_" << dt << " = spirv.FMul %gbdr0_" << dt << ", %gbr_" << dt << " : f32\n"
        << "            %gbdr_" << dt << " = spirv.FMul %gbdr1_" << dt << ", %gbomr_" << dt << " : f32\n"
        << "            %gbdnh_" << dt << " = spirv.FMul %gbdn_" << dt << ", %gbr_" << dt << " : f32\n"
        << "            %gbdhx_" << dt << " = spirv.FMul %gbghf_" << dt << ", %gbz_" << dt << " : f32\n";
    b211::emit_store_f32_dt(out, "gbi0_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_b", "%gbdr_" + dt);
    b211::emit_store_f32_dt(out, "gbi1_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_1", "%gbdz_" + dt);
    b211::emit_store_f32_dt(out, "gbi2_" + dt, dm, "%b0_f32", "%b0_i16", "%ig_2", "%gbdn_" + dt);
    b211::emit_store_f32_dt(out, "gbh0_" + dt, dm, "%b1_f32", "%b1_i16", "%hg_b", "%gbdr_" + dt);
    b211::emit_store_f32_dt(out, "gbh1_" + dt, dm, "%b1_f32", "%b1_i16", "%hg_1", "%gbdz_" + dt);
    b211::emit_store_f32_dt(out, "gbh2_" + dt, dm, "%b1_f32", "%b1_i16", "%hg_2", "%gbdnh_" + dt);
    b211::emit_store_f32_dt(out, "gbhx_" + dt, dm, "%b2_f32", "%b2_i16", "%h_off", "%gbdhx_" + dt);
    out << "            spirv.Branch ^gd_" << dt << "\n"
        << "          ^gd_" << dt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cm_d_" << dt << "\n"
        << "        ^cm_d_" << dt << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    %gidx_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %gidx_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %cm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %cm = spirv.BitwiseAnd %cm_sh, %c3 : i32\n"
      << "      %hb_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %hb_b = spirv.BitwiseAnd %hb_sh, %c1 : i32\n"
      << "      %has_bias = spirv.INotEqual %hb_b, %c0 : i32\n"
      << "      %hgh_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %hgh_b = spirv.BitwiseAnd %hgh_sh, %c1 : i32\n"
      << "      %has_gh = spirv.INotEqual %hgh_b, %c0 : i32\n"
      << "      %hgc_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %hgc_b = spirv.BitwiseAnd %hgc_sh, %c1 : i32\n"
      << "      %has_gc = spirv.INotEqual %hgc_b, %c0 : i32\n"
      << "      %hws_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %hws_b = spirv.BitwiseAnd %hws_sh, %c1 : i32\n"
      << "      %has_ws = spirv.INotEqual %hws_b, %c0 : i32\n"
      << "      %H_z = spirv.IEqual %H, %c0 : i32\n"
      << "      %H_safe = spirv.Select %H_z, %c1, %H : i1, i32\n"
      // Fast skip of UDiv/UMod when B == 1 (gidx < H)
      << "      %is_b1 = spirv.ULessThan %gidx, %H : i32\n"
      << "      %b_div = spirv.UDiv %gidx, %H_safe : i32\n"
      << "      %b_i = spirv.Select %is_b1, %c0, %b_div : i1, i32\n"
      << "      %bH = spirv.IMul %b_i, %H : i32\n"
      << "      %h_i = spirv.ISub %gidx, %bH : i32\n"
      << "      %is_gru = spirv.UGreaterThanEqual %cm, %c2 : i32\n"
      << "      %H2 = spirv.ShiftLeftLogical %H, %c1 : i32, i32\n"
      << "      %H3 = spirv.IAdd %H2, %H : i32\n"
      << "      %H4 = spirv.ShiftLeftLogical %H, %c2 : i32, i32\n"
      << "      %H5 = spirv.IAdd %H4, %H : i32\n"
      << "      %def_g = spirv.Select %is_gru, %H3, %H4 : i1, i32\n"
      << "      %def_ws = spirv.Select %is_gru, %H5, %H4 : i1, i32\n"
      << "      %igz = spirv.IEqual %ig_stride0, %c0 : i32\n"
      << "      %ig_st = spirv.Select %igz, %def_g, %ig_stride0 : i1, i32\n"
      << "      %hgz = spirv.IEqual %hg_stride0, %c0 : i32\n"
      << "      %hg_st = spirv.Select %hgz, %def_g, %hg_stride0 : i1, i32\n"
      << "      %hz = spirv.IEqual %h_stride0, %c0 : i32\n"
      << "      %h_st = spirv.Select %hz, %H, %h_stride0 : i1, i32\n"
      << "      %wsz = spirv.IEqual %ws_stride0, %c0 : i32\n"
      << "      %ws_st = spirv.Select %wsz, %def_ws, %ws_stride0 : i1, i32\n"
      << "      %bh_0 = spirv.IMul %b_i, %h_st : i32\n"
      << "      %h_off = spirv.IAdd %bh_0, %h_i : i32\n"
      << "      %big_0 = spirv.IMul %b_i, %ig_st : i32\n"
      << "      %ig_b = spirv.IAdd %big_0, %h_i : i32\n"
      << "      %bhg_0 = spirv.IMul %b_i, %hg_st : i32\n"
      << "      %hg_b = spirv.IAdd %bhg_0, %h_i : i32\n"
      << "      %bws_0 = spirv.IMul %b_i, %ws_st : i32\n"
      << "      %ws_b = spirv.IAdd %bws_0, %h_i : i32\n"
      << "      %ig_1 = spirv.IAdd %ig_b, %H : i32\n"
      << "      %ig_2 = spirv.IAdd %ig_b, %H2 : i32\n"
      << "      %ig_3 = spirv.IAdd %ig_b, %H3 : i32\n"
      << "      %hg_1 = spirv.IAdd %hg_b, %H : i32\n"
      << "      %hg_2 = spirv.IAdd %hg_b, %H2 : i32\n"
      << "      %hg_3 = spirv.IAdd %hg_b, %H3 : i32\n"
      << "      %ws_1 = spirv.IAdd %ws_b, %H : i32\n"
      << "      %ws_2 = spirv.IAdd %ws_b, %H2 : i32\n"
      << "      %ws_3 = spirv.IAdd %ws_b, %H3 : i32\n"
      << "      %ws_4 = spirv.IAdd %ws_b, %H4 : i32\n"
      << "      %bi_1 = spirv.IAdd %h_i, %H : i32\n"
      << "      %bi_2 = spirv.IAdd %h_i, %H2 : i32\n"
      << "      %bi_3 = spirv.IAdd %h_i, %H3 : i32\n"
      // Hoist dt COMPLETELY outside lstm/gru fwd & bwd!
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^dt_f32, ^dt_16\n"
      << "      ^dt_f32:\n";
  emit_rnn_body_dt("f32", 0);
  out << "        spirv.Branch ^dt_done\n"
      << "      ^dt_16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_bf, ^dt_bf, ^dt_f16\n"
      << "        ^dt_bf:\n";
  emit_rnn_body_dt("bf", 1);
  out << "          spirv.Branch ^dt_16d\n"
      << "        ^dt_f16:\n";
  emit_rnn_body_dt("f16", 2);
  out << "          spirv.Branch ^dt_16d\n"
      << "        ^dt_16d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dt_done\n"
      << "      ^dt_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i << "_f32";
  }
  for (std::size_t i = 0U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 1 & 2: metaflux_general_avgpool1d_{fwd,bwd}
//   8 params = 2 SSBO + 6 PushConstant (24 B), 0 B LDS, LocalSize = 128
//   arg0 (W): dst (fwd) / grad_in (bwd)
//   arg1 (R): src (fwd) / grad_out (bwd)
//   arg2..7 (PC): flags, NC, L, oL, pack_ksp, divisor_override
// =============================================================================
std::string build_b211_avgpool1d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b211::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b211::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n";
  for (std::size_t i = 2U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_hr = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %third_f = spirv.Constant 3.33333343e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b211::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b211::kSbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b211::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b211::kSbF32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b211::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << b211::kSbI16 << "\n";
  const char* const s_names[6] = {"flags", "NC", "L", "oL", "pack_ksp", "div_ovr"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %cip_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %cip_b = spirv.BitwiseAnd %cip_sh, %c1 : i32\n"
      << "    %cip = spirv.INotEqual %cip_b, %c0 : i32\n"
      << "    %fk2_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %fk2_b = spirv.BitwiseAnd %fk2_sh, %c1 : i32\n"
      << "    %fast_k2 = spirv.INotEqual %fk2_b, %c0 : i32\n"
      << "    %fk3_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %fk3_b = spirv.BitwiseAnd %fk3_sh, %c1 : i32\n"
      << "    %fast_k3 = spirv.INotEqual %fk3_b, %c0 : i32\n"
      << "    %K = spirv.BitwiseAnd %pack_ksp, %c_ff : i32\n"
      << "    %S_sh = spirv.ShiftRightLogical %pack_ksp, %c8 : i32, i32\n"
      << "    %S = spirv.BitwiseAnd %S_sh, %c_ff : i32\n"
      << "    %P_sh = spirv.ShiftRightLogical %pack_ksp, %c16 : i32, i32\n"
      << "    %P = spirv.BitwiseAnd %P_sh, %c_ff : i32\n"
      << "    %has_do = spirv.INotEqual %div_ovr, %c0 : i32\n"
      << "    %do_sf = spirv.Select %has_do, %div_ovr, %c1 : i1, i32\n"
      << "    %do_f = spirv.ConvertSToF %do_sf : i32 to f32\n"
      << "    %inv_do = spirv.FDiv %one_f, %do_f : f32\n"
      << "    %LpP = spirv.IAdd %L, %P : i32\n";

  // Helper: exact PyTorch 1D avgpool window bounds [hs, he) & divisor for output ol.
  auto emit_avg1d_div = [&](const std::string& pfx, const std::string& ol_ssa,
                            const std::string& out_hs, const std::string& out_he,
                            const std::string& out_div) {
    out << "            %os_" << pfx << " = spirv.IMul " << ol_ssa << ", %S : i32\n"
        << "            %hr0_" << pfx << " = spirv.ISub %os_" << pfx << ", %P : i32\n"
        << "            %he0_" << pfx << " = spirv.IAdd %hr0_" << pfx << ", %K : i32\n"
        << "            %hpl_" << pfx << " = spirv.SLessThan %he0_" << pfx << ", %LpP : i32\n"
        << "            %hep_" << pfx << " = spirv.Select %hpl_" << pfx << ", %he0_" << pfx
        << ", %LpP : i1, i32\n"
        << "            %psz_" << pfx << " = spirv.ISub %hep_" << pfx << ", %hr0_" << pfx
        << " : i32\n"
        << "            %hgt0_" << pfx << " = spirv.SGreaterThan %hr0_" << pfx << ", %c0 : i32\n"
        << "            " << out_hs << " = spirv.Select %hgt0_" << pfx << ", %hr0_" << pfx
        << ", %c0 : i1, i32\n"
        << "            %hltL_" << pfx << " = spirv.SLessThan %hep_" << pfx << ", %L : i32\n"
        << "            " << out_he << " = spirv.Select %hltL_" << pfx << ", %hep_" << pfx
        << ", %L : i1, i32\n"
        << "            %icr_" << pfx << " = spirv.ISub " << out_he << ", " << out_hs << " : i32\n"
        << "            %icp_" << pfx << " = spirv.SGreaterThan %icr_" << pfx << ", %c0 : i32\n"
        << "            %inc_" << pfx << " = spirv.Select %icp_" << pfx << ", %icr_" << pfx
        << ", %c0 : i1, i32\n"
        << "            %ddv_" << pfx << " = spirv.Select %cip, %psz_" << pfx << ", %inc_" << pfx
        << " : i1, i32\n"
        << "            " << out_div << " = spirv.Select %has_do, %div_ovr, %ddv_" << pfx
        << " : i1, i32\n";
  };

  auto emit_dt_dispatch = [&](const std::string& pfx,
                              const std::function<void(const std::string&, int)>& body) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^" << pfx << "_f, ^" << pfx << "_h\n"
        << "          ^" << pfx << "_f:\n";
    body(pfx + "f", 0);
    out << "            spirv.Branch ^" << pfx << "_d\n"
        << "          ^" << pfx << "_h:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^" << pfx << "_b, ^" << pfx << "_fp16\n"
        << "            ^" << pfx << "_b:\n";
    body(pfx + "b", 1);
    out << "              spirv.Branch ^" << pfx << "_hd\n"
        << "            ^" << pfx << "_fp16:\n";
    body(pfx + "h", 2);
    out << "              spirv.Branch ^" << pfx << "_hd\n"
        << "            ^" << pfx << "_hd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^" << pfx << "_d\n"
        << "          ^" << pfx << "_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %fast_k2, ^path_k2, ^path_nk2\n"
      // =======================================================================
      // Fast Path 1: k=2, s=2, p=0, L==2*oL, oL%4==0 (0 loops, 0 UDiv!)
      // =======================================================================
      << "    ^path_k2:\n"
      << "      %k2_oq = spirv.ShiftRightLogical %oL, %c2 : i32, i32\n"
      << "      %k2_tot = spirv.IMul %NC, %k2_oq : i32\n"
      << "      %k2_ok = spirv.ULessThan %gidx, %k2_tot : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %k2_ok, ^k2_go, ^k2_dn\n"
      << "      ^k2_go:\n"
      << "        %k2_inv = spirv.Select %has_do, %inv_do, %half_f : i1, f32\n"
      << "        %k2_g0 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "        %k2_g1 = spirv.IAdd %k2_g0, %c1 : i32\n";
  if (!is_bwd) {
    emit_dt_dispatch("k2f", [&](const std::string& t, int dm) {
      b211::emit_load4_f32_dt(out, t + "a", dm, "%b1_v4f", "%b1_v2i", "%k2_g0", "%x0_" + t,
                              "%x1_" + t, "%x2_" + t, "%x3_" + t);
      b211::emit_load4_f32_dt(out, t + "b", dm, "%b1_v4f", "%b1_v2i", "%k2_g1", "%x4_" + t,
                              "%x5_" + t, "%x6_" + t, "%x7_" + t);
      for (int q = 0; q < 4; ++q) {
        out << "            %s" << q << "_" << t << " = spirv.FAdd %x" << (2 * q) << "_" << t
            << ", %x" << (2 * q + 1) << "_" << t << " : f32\n"
            << "            %y" << q << "_" << t << " = spirv.FMul %s" << q << "_" << t
            << ", %k2_inv : f32\n";
      }
      b211::emit_store4_f32_dt(out, t + "s", dm, "%b0_v4f", "%b0_v2i", "%gidx", "%y0_" + t,
                               "%y1_" + t, "%y2_" + t, "%y3_" + t);
    });
  } else {
    emit_dt_dispatch("k2b", [&](const std::string& t, int dm) {
      b211::emit_load4_f32_dt(out, t + "g", dm, "%b1_v4f", "%b1_v2i", "%gidx", "%g0_" + t,
                              "%g1_" + t, "%g2_" + t, "%g3_" + t);
      for (int q = 0; q < 4; ++q) {
        out << "            %d" << q << "_" << t << " = spirv.FMul %g" << q << "_" << t
            << ", %k2_inv : f32\n";
      }
      b211::emit_store4_f32_dt(out, t + "sa", dm, "%b0_v4f", "%b0_v2i", "%k2_g0", "%d0_" + t,
                               "%d0_" + t, "%d1_" + t, "%d1_" + t);
      b211::emit_store4_f32_dt(out, t + "sb", dm, "%b0_v4f", "%b0_v2i", "%k2_g1", "%d2_" + t,
                               "%d2_" + t, "%d3_" + t, "%d3_" + t);
    });
  }
  out << "        spirv.Branch ^k2_dn\n"
      << "      ^k2_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^path_nk2:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_k3, ^path_k3, ^path_gen\n"
      // =======================================================================
      // Fast Path 2: k=3, s=1, p=1, L==oL, L%4==0 (4-elem register sliding!)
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
      << "          %k3_lm1 = spirv.ISub %k3_l0, %c1 : i32\n"
      << "          %k3_lp4 = spirv.IAdd %k3_l0, %c4 : i32\n"
      << "          %k3_hasl = spirv.UGreaterThan %k3_l0, %c0 : i32\n"
      << "          %k3_hasr = spirv.ULessThan %k3_lp4, %L : i32\n"
      << "          %k3_rb = spirv.IMul %k3_nc, %L : i32\n"
      << "          %k3_ie0 = spirv.Select %cip, %third_f, %half_f : i1, f32\n"
      << "          %k3_inve = spirv.Select %has_do, %inv_do, %k3_ie0 : i1, f32\n"
      << "          %k3_invm = spirv.Select %has_do, %inv_do, %third_f : i1, f32\n"
      << "          %k3_sc0 = spirv.Select %k3_hasl, %k3_invm, %k3_inve : i1, f32\n"
      << "          %k3_sc3 = spirv.Select %k3_hasr, %k3_invm, %k3_inve : i1, f32\n";
  emit_dt_dispatch(is_bwd ? "k3b" : "k3f", [&](const std::string& t, int dm) {
    b211::emit_load4_f32_dt(out, t + "c", dm, "%b1_v4f", "%b1_v2i", "%gidx", "%c0_" + t,
                            "%c1_" + t, "%c2_" + t, "%c3_" + t);
    out << "            spirv.Store \"Function\" %v_hl, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %k3_hasl, ^hl_" << t << ", ^hld_" << t << "\n"
        << "            ^hl_" << t << ":\n"
        << "              %li_" << t << " = spirv.IAdd %k3_rb, %k3_lm1 : i32\n";
    b211::emit_load_f32_dt(out, t + "l", dm, "%b1_f32", "%b1_i16", "%li_" + t, "%lv_" + t);
    out << "              spirv.Store \"Function\" %v_hl, %lv_" << t << " : f32\n"
        << "              spirv.Branch ^hld_" << t << "\n"
        << "            ^hld_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Store \"Function\" %v_hr, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %k3_hasr, ^hr_" << t << ", ^hrd_" << t << "\n"
        << "            ^hr_" << t << ":\n"
        << "              %ri_" << t << " = spirv.IAdd %k3_rb, %k3_lp4 : i32\n";
    b211::emit_load_f32_dt(out, t + "r", dm, "%b1_f32", "%b1_i16", "%ri_" + t, "%rv_" + t);
    out << "              spirv.Store \"Function\" %v_hr, %rv_" << t << " : f32\n"
        << "              spirv.Branch ^hrd_" << t << "\n"
        << "            ^hrd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %cL_" << t << " = spirv.Load \"Function\" %v_hl : f32\n"
        << "            %cR_" << t << " = spirv.Load \"Function\" %v_hr : f32\n";
    if (!is_bwd) {
      out << "            %a0_" << t << " = spirv.FAdd %cL_" << t << ", %c0_" << t << " : f32\n"
          << "            %s0_" << t << " = spirv.FAdd %a0_" << t << ", %c1_" << t << " : f32\n"
          << "            %y0_" << t << " = spirv.FMul %s0_" << t << ", %k3_sc0 : f32\n"
          << "            %a1_" << t << " = spirv.FAdd %c0_" << t << ", %c1_" << t << " : f32\n"
          << "            %s1_" << t << " = spirv.FAdd %a1_" << t << ", %c2_" << t << " : f32\n"
          << "            %y1_" << t << " = spirv.FMul %s1_" << t << ", %k3_invm : f32\n"
          << "            %a2_" << t << " = spirv.FAdd %c1_" << t << ", %c2_" << t << " : f32\n"
          << "            %s2_" << t << " = spirv.FAdd %a2_" << t << ", %c3_" << t << " : f32\n"
          << "            %y2_" << t << " = spirv.FMul %s2_" << t << ", %k3_invm : f32\n"
          << "            %a3_" << t << " = spirv.FAdd %c2_" << t << ", %c3_" << t << " : f32\n"
          << "            %s3_" << t << " = spirv.FAdd %a3_" << t << ", %cR_" << t << " : f32\n"
          << "            %y3_" << t << " = spirv.FMul %s3_" << t << ", %k3_sc3 : f32\n";
    } else {
      // Scale each output grad by its own output window's inverse divisor before summing!
      out << "            %qL_" << t << " = spirv.FMul %cL_" << t << ", %k3_invm : f32\n"
          << "            %q0_" << t << " = spirv.FMul %c0_" << t << ", %k3_sc0 : f32\n"
          << "            %q1_" << t << " = spirv.FMul %c1_" << t << ", %k3_invm : f32\n"
          << "            %q2_" << t << " = spirv.FMul %c2_" << t << ", %k3_invm : f32\n"
          << "            %q3_" << t << " = spirv.FMul %c3_" << t << ", %k3_sc3 : f32\n"
          << "            %qR_" << t << " = spirv.FMul %cR_" << t << ", %k3_invm : f32\n"
          << "            %p0_" << t << " = spirv.FAdd %qL_" << t << ", %q0_" << t << " : f32\n"
          << "            %y0_" << t << " = spirv.FAdd %p0_" << t << ", %q1_" << t << " : f32\n"
          << "            %p1_" << t << " = spirv.FAdd %q0_" << t << ", %q1_" << t << " : f32\n"
          << "            %y1_" << t << " = spirv.FAdd %p1_" << t << ", %q2_" << t << " : f32\n"
          << "            %p2_" << t << " = spirv.FAdd %q1_" << t << ", %q2_" << t << " : f32\n"
          << "            %y2_" << t << " = spirv.FAdd %p2_" << t << ", %q3_" << t << " : f32\n"
          << "            %p3_" << t << " = spirv.FAdd %q2_" << t << ", %q3_" << t << " : f32\n"
          << "            %y3_" << t << " = spirv.FAdd %p3_" << t << ", %qR_" << t << " : f32\n";
    }
    b211::emit_store4_f32_dt(out, t + "s", dm, "%b0_v4f", "%b0_v2i", "%gidx", "%y0_" + t,
                             "%y1_" + t, "%y2_" + t, "%y3_" + t);
  });
  out << "          spirv.Branch ^k3_dn\n"
      << "        ^k3_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nk2_dn\n"
      // =======================================================================
      // General Path: Arbitrary (k, s, p) & arbitrary 32-bit NC, L, oL
      // =======================================================================
      << "      ^path_gen:\n";
  if (!is_bwd) {
    out << "        %gn_tot = spirv.IMul %NC, %oL : i32\n"
        << "        %gn_ok = spirv.ULessThan %gidx, %gn_tot : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gn_ok, ^gn_go, ^gn_dn\n"
        << "        ^gn_go:\n"
        << "          %olz = spirv.IEqual %oL, %c0 : i32\n"
        << "          %ols = spirv.Select %olz, %c1, %oL : i1, i32\n"
        << "          %gn_nc = spirv.UDiv %gidx, %ols : i32\n"
        << "          %gn_ol = spirv.UMod %gidx, %ols : i32\n"
        << "          %gn_irb = spirv.IMul %gn_nc, %L : i32\n";
    emit_avg1d_div("gf", "%gn_ol", "%gn_hs", "%gn_he", "%gn_div");
    emit_dt_dispatch("gnf", [&](const std::string& t, int dm) {
      out << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_k, %gn_hs : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^lh_" << t << "\n"
          << "            ^lh_" << t << ":\n"
          << "              %il_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
          << "              %lc_" << t << " = spirv.SLessThan %il_" << t << ", %gn_he : i32\n"
          << "              spirv.BranchConditional %lc_" << t << ", ^lb_" << t << ", ^le_" << t
          << "\n"
          << "            ^lb_" << t << ":\n"
          << "              %si_" << t << " = spirv.IAdd %gn_irb, %il_" << t << " : i32\n";
      b211::emit_load_f32_dt(out, t + "l", dm, "%b1_f32", "%b1_i16", "%si_" + t, "%xv_" + t);
      out << "              %oa_" << t << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %na_" << t << " = spirv.FAdd %oa_" << t << ", %xv_" << t << " : f32\n"
          << "              spirv.Store \"Function\" %v_acc, %na_" << t << " : f32\n"
          << "              %in_" << t << " = spirv.IAdd %il_" << t << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_k, %in_" << t << " : i32\n"
          << "              spirv.Branch ^lh_" << t << "\n"
          << "            ^le_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %sm_" << t << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "            %dp_" << t << " = spirv.SGreaterThan %gn_div, %c0 : i32\n"
          << "            %ds_" << t << " = spirv.Select %dp_" << t << ", %gn_div, %c1 : i1, i32\n"
          << "            %df_" << t << " = spirv.ConvertSToF %ds_" << t << " : i32 to f32\n"
          << "            %q_" << t << " = spirv.FDiv %sm_" << t << ", %df_" << t << " : f32\n"
          << "            %fn_" << t << " = spirv.Select %dp_" << t << ", %q_" << t
          << ", %z_f : i1, f32\n";
      b211::emit_store_f32_dt(out, t + "s", dm, "%b0_f32", "%b0_i16", "%gidx", "%fn_" + t);
    });
    out << "          spirv.Branch ^gn_dn\n"
        << "        ^gn_dn:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    out << "        %gn_tot = spirv.IMul %NC, %L : i32\n"
        << "        %gn_ok = spirv.ULessThan %gidx, %gn_tot : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gn_ok, ^gn_go, ^gn_dn\n"
        << "        ^gn_go:\n"
        << "          %lz = spirv.IEqual %L, %c0 : i32\n"
        << "          %ls = spirv.Select %lz, %c1, %L : i1, i32\n"
        << "          %sz = spirv.IEqual %S, %c0 : i32\n"
        << "          %ss = spirv.Select %sz, %c1, %S : i1, i32\n"
        << "          %gn_nc = spirv.UDiv %gidx, %ls : i32\n"
        << "          %gn_il = spirv.UMod %gidx, %ls : i32\n"
        << "          %gn_orb = spirv.IMul %gn_nc, %oL : i32\n"
        << "          %ilp = spirv.IAdd %gn_il, %P : i32\n"
        << "          %lt_k = spirv.SLessThan %ilp, %K : i32\n"
        << "          %num0 = spirv.ISub %ilp, %K : i32\n"
        << "          %ols0 = spirv.UDiv %num0, %ss : i32\n"
        << "          %ols1 = spirv.IAdd %ols0, %c1 : i32\n"
        << "          %ol_s = spirv.Select %lt_k, %c0, %ols1 : i1, i32\n"
        << "          %ole0 = spirv.UDiv %ilp, %ss : i32\n"
        << "          %ole1 = spirv.IAdd %ole0, %c1 : i32\n"
        << "          %ole_lt = spirv.ULessThan %ole1, %oL : i32\n"
        << "          %ol_e = spirv.Select %ole_lt, %ole1, %oL : i1, i32\n";
    emit_dt_dispatch("gnb", [&](const std::string& t, int dm) {
      out << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "            spirv.Store \"Function\" %v_k, %ol_s : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^lh_" << t << "\n"
          << "            ^lh_" << t << ":\n"
          << "              %ol_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
          << "              %lc_" << t << " = spirv.ULessThan %ol_" << t << ", %ol_e : i32\n"
          << "              spirv.BranchConditional %lc_" << t << ", ^lb_" << t << ", ^le_" << t
          << "\n"
          << "            ^lb_" << t << ":\n";
      emit_avg1d_div("gb_" + t, "%ol_" + t, "%ghs_" + t, "%ghe_" + t, "%gdv_" + t);
      out << "              %oi_" << t << " = spirv.IAdd %gn_orb, %ol_" << t << " : i32\n";
      b211::emit_load_f32_dt(out, t + "l", dm, "%b1_f32", "%b1_i16", "%oi_" + t, "%gv_" + t);
      out << "              %dp_" << t << " = spirv.SGreaterThan %gdv_" << t << ", %c0 : i32\n"
          << "              %ds_" << t << " = spirv.Select %dp_" << t << ", %gdv_" << t
          << ", %c1 : i1, i32\n"
          << "              %df_" << t << " = spirv.ConvertSToF %ds_" << t << " : i32 to f32\n"
          << "              %q_" << t << " = spirv.FDiv %gv_" << t << ", %df_" << t << " : f32\n"
          << "              %ad_" << t << " = spirv.Select %dp_" << t << ", %q_" << t
          << ", %z_f : i1, f32\n"
          << "              %oa_" << t << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %na_" << t << " = spirv.FAdd %oa_" << t << ", %ad_" << t << " : f32\n"
          << "              spirv.Store \"Function\" %v_acc, %na_" << t << " : f32\n"
          << "              %on_" << t << " = spirv.IAdd %ol_" << t << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_k, %on_" << t << " : i32\n"
          << "              spirv.Branch ^lh_" << t << "\n"
          << "            ^le_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %fn_" << t << " = spirv.Load \"Function\" %v_acc : f32\n";
      b211::emit_store_f32_dt(out, t + "s", dm, "%b0_f32", "%b0_i16", "%gidx", "%fn_" + t);
    });
    out << "          spirv.Branch ^gn_dn\n"
        << "        ^gn_dn:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }
  out << "        spirv.Branch ^nk2_dn\n"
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
      << "@arg0_f32, @arg0_v4f, @arg0_v2i, @arg1_f32, @arg1_v4f, @arg1_v2i";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 3: metaflux_general_index_select_gather
//   10 params = 3 SSBO + 7 PushConstant (28 B), 0 B LDS, LocalSize = 128
//   Modes: 0=gather, 1=index_select, 2=scatter_val, 3=scatter_src, 4=cat_slice_copy
//   Widths: eb_code 0=1B, 1=2B, 2=4B, 3=8B + bit7=vec16_inner (v4i) + bit8=vec8_inner (v2i)
// =============================================================================
std::string build_b211_index_select_gather_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, StorageBuffer8BitAccess, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b211::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b211::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b211::kSbV2I32 << "\n";
  for (std::size_t i = 3U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_idx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_in = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_t0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_out = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %true_b = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b211::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b211::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b211::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b211::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b211::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b211::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b211::kSbV4I32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b211::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b211::kSbV2I32 << "\n";
  const char* const s_names[7] = {"total_items", "flags", "src_dim", "dst_dim",
                                  "idx_dim",     "inner", "aux"};
  for (std::size_t si = 0U; si < 7U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_load_idx = [&](const std::string& tag, const std::string& ipos, const std::string& dim,
                           const std::string& out_i, const std::string& out_ok) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %idx_i32, ^i32_" << tag << ", ^i64_" << tag << "\n"
        << "          ^i32_" << tag << ":\n"
        << "            %p32_" << tag << " = spirv.AccessChain %b2_i32[%c0, " << ipos
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %v32_" << tag << " = spirv.Load \"StorageBuffer\" %p32_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_idx, %v32_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_ok, %true_b : i1\n"
        << "            spirv.Branch ^id_" << tag << "\n"
        << "          ^i64_" << tag << ":\n"
        << "            %p64_" << tag << " = spirv.AccessChain %b2_v2i[%c0, " << ipos
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %v64_" << tag << " = spirv.Load \"StorageBuffer\" %p64_" << tag
        << " : vector<2xi32>\n"
        << "            %lo_" << tag << " = spirv.CompositeExtract %v64_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "            %hi_" << tag << " = spirv.CompositeExtract %v64_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "            %sg_" << tag << " = spirv.ShiftRightArithmetic %lo_" << tag
        << ", %c31 : i32, i32\n"
        << "            %hk_" << tag << " = spirv.IEqual %hi_" << tag << ", %sg_" << tag
        << " : i32\n"
        << "            spirv.Store \"Function\" %v_idx, %lo_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_ok, %hk_" << tag << " : i1\n"
        << "            spirv.Branch ^id_" << tag << "\n"
        << "          ^id_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %rw_" << tag << " = spirv.Load \"Function\" %v_idx : i32\n"
        << "          %ho_" << tag << " = spirv.Load \"Function\" %v_ok : i1\n"
        << "          %ng_" << tag << " = spirv.SLessThan %rw_" << tag << ", %c0 : i32\n"
        << "          %ad_" << tag << " = spirv.IAdd %rw_" << tag << ", " << dim << " : i32\n"
        << "          " << out_i << " = spirv.Select %ng_" << tag << ", %ad_" << tag << ", %rw_"
        << tag << " : i1, i32\n"
        << "          %bd_" << tag << " = spirv.ULessThan " << out_i << ", " << dim << " : i32\n"
        << "          " << out_ok << " = spirv.LogicalAnd %ho_" << tag << ", %bd_" << tag
        << " : i1\n";
  };

  auto emit_coord_decomp = [&](const std::string& tag, const std::string& inv_ssa) {
    out << "        %in1_" << tag << " = spirv.IEqual " << inv_ssa << ", %c1 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %in1_" << tag << ", ^ci1_" << tag << ", ^cin_" << tag
        << "\n"
        << "        ^ci1_" << tag << ":\n"
        << "          spirv.Store \"Function\" %v_in, %c0 : i32\n"
        << "          spirv.Store \"Function\" %v_t0, %gidx : i32\n"
        << "          spirv.Branch ^cid_" << tag << "\n"
        << "        ^cin_" << tag << ":\n"
        << "          %inz_" << tag << " = spirv.IEqual " << inv_ssa << ", %c0 : i32\n"
        << "          %ins_" << tag << " = spirv.Select %inz_" << tag << ", %c1, " << inv_ssa
        << " : i1, i32\n"
        << "          %ini_" << tag << " = spirv.UMod %gidx, %ins_" << tag << " : i32\n"
        << "          %t0i_" << tag << " = spirv.UDiv %gidx, %ins_" << tag << " : i32\n"
        << "          spirv.Store \"Function\" %v_in, %ini_" << tag << " : i32\n"
        << "          spirv.Store \"Function\" %v_t0, %t0i_" << tag << " : i32\n"
        << "          spirv.Branch ^cid_" << tag << "\n"
        << "        ^cid_" << tag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %in_" << tag << " = spirv.Load \"Function\" %v_in : i32\n"
        << "        %t0_" << tag << " = spirv.Load \"Function\" %v_t0 : i32\n"
        << "        %o1_" << tag << " = spirv.ULessThan %t0_" << tag << ", %idx_dim_s : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %o1_" << tag << ", ^co1_" << tag << ", ^con_" << tag
        << "\n"
        << "        ^co1_" << tag << ":\n"
        << "          spirv.Store \"Function\" %v_out, %c0 : i32\n"
        << "          spirv.Store \"Function\" %v_j0, %t0_" << tag << " : i32\n"
        << "          spirv.Branch ^cod_" << tag << "\n"
        << "        ^con_" << tag << ":\n"
        << "          %oo_" << tag << " = spirv.UDiv %t0_" << tag << ", %idx_dim_s : i32\n"
        << "          %jj_" << tag << " = spirv.UMod %t0_" << tag << ", %idx_dim_s : i32\n"
        << "          spirv.Store \"Function\" %v_out, %oo_" << tag << " : i32\n"
        << "          spirv.Store \"Function\" %v_j0, %jj_" << tag << " : i32\n"
        << "          spirv.Branch ^cod_" << tag << "\n"
        << "        ^cod_" << tag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        %out_" << tag << " = spirv.Load \"Function\" %v_out : i32\n"
        << "        %j0_" << tag << " = spirv.Load \"Function\" %v_j0 : i32\n"
        << "        %sd_in_" << tag << " = spirv.IMul %src_dim, " << inv_ssa << " : i32\n"
        << "        %dd_in_" << tag << " = spirv.IMul %dst_dim, " << inv_ssa << " : i32\n"
        << "        %sb0_" << tag << " = spirv.IMul %out_" << tag << ", %sd_in_" << tag
        << " : i32\n"
        << "        %sb_" << tag << " = spirv.IAdd %sb0_" << tag << ", %in_" << tag << " : i32\n"
        << "        %db0_" << tag << " = spirv.IMul %out_" << tag << ", %dd_in_" << tag
        << " : i32\n"
        << "        %db_" << tag << " = spirv.IAdd %db0_" << tag << ", %in_" << tag << " : i32\n"
        << "        %jin_" << tag << " = spirv.IMul %j0_" << tag << ", " << inv_ssa << " : i32\n";
  };

  // Emit vec16 (vw_code=1 -> v4i) or vec8 (vw_code=0 -> v2i) inner fast path!
  auto emit_vec_path = [&](const std::string& tag, bool is_v16) {
    const char* const vty = is_v16 ? "vector<4xi32>" : "vector<2xi32>";
    const char* const sbv = is_v16 ? b211::kSbV4I32 : b211::kSbV2I32;
    const char* const b0v = is_v16 ? "%b0_v4i" : "%b0_v2i";
    const char* const b1v = is_v16 ? "%b1_v4i" : "%b1_v2i";
    const std::string sh_c = is_v16 ? "%c4" : "%c3";
    out << "        %inb_" << tag << " = spirv.ShiftLeftLogical %inner, %eb : i32, i32\n"
        << "        %inv_" << tag << " = spirv.ShiftRightLogical %inb_" << tag << ", " << sh_c
        << " : i32, i32\n";
    emit_coord_decomp(tag, "%inv_" + tag);
    out << "        %ism4_" << tag << " = spirv.IEqual %mode, %c4 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %ism4_" << tag << ", ^m4_" << tag << ", ^m03_" << tag
        << "\n"
        << "        ^m4_" << tag << ":\n"
        << "          %dj_" << tag << " = spirv.IAdd %aux, %j0_" << tag << " : i32\n"
        << "          %dji_" << tag << " = spirv.IMul %dj_" << tag << ", %inv_" << tag << " : i32\n"
        << "          %dp4_" << tag << " = spirv.IAdd %db_" << tag << ", %dji_" << tag << " : i32\n"
        << "          %sp4_" << tag << " = spirv.AccessChain " << b1v << "[%c0, %gidx] : " << sbv
        << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "          %dp4p_" << tag << " = spirv.AccessChain " << b0v << "[%c0, %dp4_" << tag
        << "] : " << sbv << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "          %v4_" << tag << " = spirv.Load \"StorageBuffer\" %sp4_" << tag << " : " << vty
        << "\n"
        << "          spirv.Store \"StorageBuffer\" %dp4p_" << tag << ", %v4_" << tag << " : "
        << vty << "\n"
        << "          spirv.Branch ^md_" << tag << "\n"
        << "        ^m03_" << tag << ":\n"
        << "          %ip_" << tag << " = spirv.Select %is_m1, %j0_" << tag << ", %t0_" << tag
        << " : i1, i32\n"
        << "          %tdim_" << tag << " = spirv.Select %is_m01, %src_dim, %dst_dim : i1, i32\n";
    emit_load_idx(tag, "%ip_" + tag, "%tdim_" + tag, "%ix_" + tag, "%ok_" + tag);
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ok_" << tag << ", ^hit_" << tag << ", ^he_" << tag
        << "\n"
        << "          ^hit_" << tag << ":\n"
        << "            %ixi_" << tag << " = spirv.IMul %ix_" << tag << ", %inv_" << tag
        << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_m01, ^m01_" << tag << ", ^m23_" << tag << "\n"
        << "            ^m01_" << tag << ":\n"
        << "              %sp0_" << tag << " = spirv.IAdd %sb_" << tag << ", %ixi_" << tag
        << " : i32\n"
        << "              %sp0p_" << tag << " = spirv.AccessChain " << b1v << "[%c0, %sp0_" << tag
        << "] : " << sbv << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "              %dp0p_" << tag << " = spirv.AccessChain " << b0v << "[%c0, %gidx] : "
        << sbv << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "              %v0_" << tag << " = spirv.Load \"StorageBuffer\" %sp0p_" << tag << " : "
        << vty << "\n"
        << "              spirv.Store \"StorageBuffer\" %dp0p_" << tag << ", %v0_" << tag << " : "
        << vty << "\n"
        << "              spirv.Branch ^m03d_" << tag << "\n"
        << "            ^m23_" << tag << ":\n"
        << "              %dp2_" << tag << " = spirv.IAdd %db_" << tag << ", %ixi_" << tag
        << " : i32\n"
        << "              %dp2p_" << tag << " = spirv.AccessChain " << b0v << "[%c0, %dp2_" << tag
        << "] : " << sbv << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_m2, ^m2_" << tag << ", ^m3_" << tag << "\n"
        << "              ^m2_" << tag << ":\n"
        << "                %b8_" << tag << " = spirv.BitwiseAnd %aux, %c_ff : i32\n"
        << "                %b8a_" << tag << " = spirv.ShiftLeftLogical %b8_" << tag
        << ", %c8 : i32, i32\n"
        << "                %b16_" << tag << " = spirv.BitwiseOr %b8_" << tag << ", %b8a_" << tag
        << " : i32\n"
        << "                %b16a_" << tag << " = spirv.ShiftLeftLogical %b16_" << tag
        << ", %c16 : i32, i32\n"
        << "                %w1_" << tag << " = spirv.BitwiseOr %b16_" << tag << ", %b16a_" << tag
        << " : i32\n"
        << "                %h16_" << tag << " = spirv.BitwiseAnd %aux, %c_ffff : i32\n"
        << "                %h16a_" << tag << " = spirv.ShiftLeftLogical %h16_" << tag
        << ", %c16 : i32, i32\n"
        << "                %w2_" << tag << " = spirv.BitwiseOr %h16_" << tag << ", %h16a_" << tag
        << " : i32\n"
        << "                %eb0_" << tag << " = spirv.IEqual %eb, %c0 : i32\n"
        << "                %eb1_" << tag << " = spirv.IEqual %eb, %c1 : i32\n"
        << "                %eb3_" << tag << " = spirv.IEqual %eb, %c3 : i32\n"
        << "                %wl0_" << tag << " = spirv.Select %eb1_" << tag << ", %w2_" << tag
        << ", %aux : i1, i32\n"
        << "                %wl_" << tag << " = spirv.Select %eb0_" << tag << ", %w1_" << tag
        << ", %wl0_" << tag << " : i1, i32\n"
        << "                %wh_" << tag << " = spirv.Select %eb3_" << tag << ", %src_dim, %wl_"
        << tag << " : i1, i32\n";
    if (is_v16) {
      out << "                %sv_" << tag << " = spirv.CompositeConstruct %wl_" << tag << ", %wh_"
          << tag << ", %wl_" << tag << ", %wh_" << tag
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
    } else {
      out << "                %sv_" << tag << " = spirv.CompositeConstruct %wl_" << tag << ", %wh_"
          << tag << " : (i32, i32) -> vector<2xi32>\n";
    }
    out << "                spirv.Store \"StorageBuffer\" %dp2p_" << tag << ", %sv_" << tag << " : "
        << vty << "\n"
        << "                spirv.Branch ^m23d_" << tag << "\n"
        << "              ^m3_" << tag << ":\n"
        << "                %sp3p_" << tag << " = spirv.AccessChain " << b1v << "[%c0, %gidx] : "
        << sbv << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
        << "                %v3_" << tag << " = spirv.Load \"StorageBuffer\" %sp3p_" << tag << " : "
        << vty << "\n"
        << "                spirv.Store \"StorageBuffer\" %dp2p_" << tag << ", %v3_" << tag << " : "
        << vty << "\n"
        << "                spirv.Branch ^m23d_" << tag << "\n"
        << "              ^m23d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^m03d_" << tag << "\n"
        << "            ^m03d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^he_" << tag << "\n"
        << "          ^he_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^md_" << tag << "\n"
        << "        ^md_" << tag << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  auto emit_scalar_eb = [&](const std::string& tag, int eb_m) {
    out << "          %ism4_" << tag << " = spirv.IEqual %mode, %c4 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ism4_" << tag << ", ^m4_" << tag << ", ^m03_" << tag
        << "\n"
        << "          ^m4_" << tag << ":\n"
        << "            %dj_" << tag << " = spirv.IAdd %aux, %j0_sc : i32\n"
        << "            %dji_" << tag << " = spirv.IMul %dj_" << tag << ", %inner : i32\n"
        << "            %dp4_" << tag << " = spirv.IAdd %db_sc, %dji_" << tag << " : i32\n";
    b211::emit_raw_copy_eb(out, "c4_" + tag, eb_m, "%gidx", "%dp4_" + tag);
    out << "            spirv.Branch ^md_" << tag << "\n"
        << "          ^m03_" << tag << ":\n"
        << "            %ip0_" << tag << " = spirv.Select %idx_bcast, %t0_sc, %gidx : i1, i32\n"
        << "            %ip_" << tag << " = spirv.Select %is_m1, %j0_sc, %ip0_" << tag
        << " : i1, i32\n"
        << "            %tdim_" << tag << " = spirv.Select %is_m01, %src_dim, %dst_dim : i1, i32\n";
    emit_load_idx("s_" + tag, "%ip_" + tag, "%tdim_" + tag, "%ix_" + tag, "%ok_" + tag);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << tag << ", ^hit_" << tag << ", ^he_" << tag
        << "\n"
        << "            ^hit_" << tag << ":\n"
        << "              %ixi_" << tag << " = spirv.IMul %ix_" << tag << ", %inner : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_m01, ^m01_" << tag << ", ^m23_" << tag
        << "\n"
        << "              ^m01_" << tag << ":\n"
        << "                %sp0_" << tag << " = spirv.IAdd %sb_sc, %ixi_" << tag << " : i32\n";
    b211::emit_raw_copy_eb(out, "c01_" + tag, eb_m, "%sp0_" + tag, "%gidx");
    out << "                spirv.Branch ^m03d_" << tag << "\n"
        << "              ^m23_" << tag << ":\n"
        << "                %dp2_" << tag << " = spirv.IAdd %db_sc, %ixi_" << tag << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %is_m2, ^m2_" << tag << ", ^m3_" << tag << "\n"
        << "                ^m2_" << tag << ":\n";
    if (eb_m == 0) {
      out << "                  %s8_" << tag << " = spirv.UConvert %aux : i32 to i8\n"
          << "                  %p8_" << tag << " = spirv.AccessChain %b0_i8[%c0, %dp2_" << tag
          << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %p8_" << tag << ", %s8_" << tag
          << " : i8\n";
    } else if (eb_m == 1) {
      out << "                  %s16_" << tag << " = spirv.UConvert %aux : i32 to i16\n"
          << "                  %p16_" << tag << " = spirv.AccessChain %b0_i16[%c0, %dp2_" << tag
          << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %p16_" << tag << ", %s16_" << tag
          << " : i16\n";
    } else if (eb_m == 2) {
      out << "                  %p32_" << tag << " = spirv.AccessChain %b0_i32[%c0, %dp2_" << tag
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %p32_" << tag << ", %aux : i32\n";
    } else {
      out << "                  %v64_" << tag
          << " = spirv.CompositeConstruct %aux, %src_dim : (i32, i32) -> vector<2xi32>\n"
          << "                  %p64_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %dp2_" << tag
          << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %p64_" << tag << ", %v64_" << tag
          << " : vector<2xi32>\n";
    }
    out << "                  spirv.Branch ^m23d_" << tag << "\n"
        << "                ^m3_" << tag << ":\n";
    b211::emit_raw_copy_eb(out, "c3_" + tag, eb_m, "%gidx", "%dp2_" + tag);
    out << "                  spirv.Branch ^m23d_" << tag << "\n"
        << "                ^m23d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^m03d_" << tag << "\n"
        << "              ^m03d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^he_" << tag << "\n"
        << "            ^he_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^md_" << tag << "\n"
        << "          ^md_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %in_rng = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_rng, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %md_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %mode = spirv.BitwiseAnd %md_sh, %c7 : i32\n"
      << "      %i32_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "      %idx_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "      %ib_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %ib_b = spirv.BitwiseAnd %ib_sh, %c1 : i32\n"
      << "      %idx_bcast = spirv.INotEqual %ib_b, %c0 : i32\n"
      << "      %v16_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v16_b = spirv.BitwiseAnd %v16_sh, %c1 : i32\n"
      << "      %vec16 = spirv.INotEqual %v16_b, %c0 : i32\n"
      << "      %v8_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %v8_b = spirv.BitwiseAnd %v8_sh, %c1 : i32\n"
      << "      %vec8 = spirv.INotEqual %v8_b, %c0 : i32\n"
      << "      %is_m1 = spirv.IEqual %mode, %c1 : i32\n"
      << "      %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "      %is_m01 = spirv.ULessThan %mode, %c2 : i32\n"
      << "      %id_z = spirv.IEqual %idx_dim, %c0 : i32\n"
      << "      %idx_dim_s = spirv.Select %id_z, %c1, %idx_dim : i1, i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vec16, ^p_v16, ^p_nv16\n"
      << "      ^p_v16:\n";
  emit_vec_path("v16", true);
  out << "        spirv.Branch ^p_done\n"
      << "      ^p_nv16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec8, ^p_v8, ^p_sc\n"
      << "        ^p_v8:\n";
  emit_vec_path("v8", false);
  out << "          spirv.Branch ^p_nv16d\n"
      << "        ^p_sc:\n";
  emit_coord_decomp("sc", "%inner");
  out << "          %eb_lt2 = spirv.ULessThan %eb, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_lt2, ^eb01, ^eb23\n"
      << "          ^eb01:\n"
      << "            %eb_is0 = spirv.IEqual %eb, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_is0, ^eb0, ^eb1\n"
      << "            ^eb0:\n";
  emit_scalar_eb("b1", 0);
  out << "              spirv.Branch ^eb01d\n"
      << "            ^eb1:\n";
  emit_scalar_eb("b2", 1);
  out << "              spirv.Branch ^eb01d\n"
      << "            ^eb01d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ebd\n"
      << "          ^eb23:\n"
      << "            %eb_is2 = spirv.IEqual %eb, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_is2, ^eb2, ^eb3\n"
      << "            ^eb2:\n";
  emit_scalar_eb("b4", 2);
  out << "              spirv.Branch ^eb23d\n"
      << "            ^eb3:\n";
  emit_scalar_eb("b8", 3);
  out << "              spirv.Branch ^eb23d\n"
      << "            ^eb23d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ebd\n"
      << "          ^ebd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p_nv16d\n"
      << "        ^p_nv16d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p_done\n"
      << "      ^p_done:\n"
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
      << "@arg0_i8, @arg0_i16, @arg0_v2i, @arg0_v4i, "
      << "@arg1_i8, @arg1_i16, @arg1_v2i, @arg1_v4i, @arg2_v2i";
  for (std::size_t i = 0U; i < 10U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 4: metaflux_general_roll
//   7 params = 2 SSBO + 5 PushConstant (20 B), 0 B LDS, LocalSize = 128
//   Retires general_index Mode 8 (`roll`) with 16B v4i inner/1D + 4-elem 0-div 1D fast paths!
// =============================================================================
std::string build_b211_roll_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, StorageBuffer8BitAccess, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b211::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 7U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_sp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b211::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b211::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b211::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b211::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b211::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b211::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b211::kSbV4I32 << "\n";
  const char* const s_names[5] = {"total_items", "flags", "dim_size", "start", "inner"};
  for (std::size_t si = 0U; si < 5U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_eb_dispatch = [&](const std::string& pfx,
                              const std::function<void(const std::string&, int)>& body) {
    out << "          %elt2_" << pfx << " = spirv.ULessThan %eb, %c2 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %elt2_" << pfx << ", ^" << pfx << "_01, ^" << pfx
        << "_23\n"
        << "          ^" << pfx << "_01:\n"
        << "            %e0_" << pfx << " = spirv.IEqual %eb, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %e0_" << pfx << ", ^" << pfx << "_0, ^" << pfx
        << "_1\n"
        << "            ^" << pfx << "_0:\n";
    body(pfx + "0", 0);
    out << "              spirv.Branch ^" << pfx << "_01d\n"
        << "            ^" << pfx << "_1:\n";
    body(pfx + "1", 1);
    out << "              spirv.Branch ^" << pfx << "_01d\n"
        << "            ^" << pfx << "_01d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^" << pfx << "_d\n"
        << "          ^" << pfx << "_23:\n"
        << "            %e2_" << pfx << " = spirv.IEqual %eb, %c2 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %e2_" << pfx << ", ^" << pfx << "_2, ^" << pfx
        << "_3\n"
        << "            ^" << pfx << "_2:\n";
    body(pfx + "2", 2);
    out << "              spirv.Branch ^" << pfx << "_23d\n"
        << "            ^" << pfx << "_3:\n";
    body(pfx + "3", 3);
    out << "              spirv.Branch ^" << pfx << "_23d\n"
        << "            ^" << pfx << "_23d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^" << pfx << "_d\n"
        << "          ^" << pfx << "_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %in_rng = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_rng, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %v16i_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %v16i_b = spirv.BitwiseAnd %v16i_sh, %c1 : i32\n"
      << "      %vec16_in = spirv.INotEqual %v16i_b, %c0 : i32\n"
      << "      %v16d_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %v16d_b = spirv.BitwiseAnd %v16d_sh, %c1 : i32\n"
      << "      %vec16_1d = spirv.INotEqual %v16d_b, %c0 : i32\n"
      << "      %f1d4_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %f1d4_b = spirv.BitwiseAnd %f1d4_sh, %c1 : i32\n"
      << "      %fast_1d4 = spirv.INotEqual %f1d4_b, %c0 : i32\n"
      << "      %dz = spirv.IEqual %dim_size, %c0 : i32\n"
      << "      %dim_s = spirv.Select %dz, %c1, %dim_size : i1, i32\n"
      << "      %st = spirv.UMod %start, %dim_s : i32\n"
      << "      %rend = spirv.ISub %dim_s, %st : i32\n"
      // Path 1: vec16_1d (0 UDiv, 16B v4i 1D roll!)
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vec16_1d, ^p_v1d, ^p_nv1d\n"
      << "      ^p_v1d:\n"
      << "        %db1 = spirv.ShiftLeftLogical %dim_s, %eb : i32, i32\n"
      << "        %dv4 = spirv.ShiftRightLogical %db1, %c4 : i32, i32\n"
      << "        %sb1 = spirv.ShiftLeftLogical %st, %eb : i32, i32\n"
      << "        %sv4 = spirv.ShiftRightLogical %sb1, %c4 : i32, i32\n"
      << "        %rv4 = spirv.ISub %dv4, %sv4 : i32\n"
      << "        %vlt = spirv.ULessThan %gidx, %rv4 : i32\n"
      << "        %vad = spirv.IAdd %gidx, %sv4 : i32\n"
      << "        %vsb = spirv.ISub %gidx, %rv4 : i32\n"
      << "        %vsc = spirv.Select %vlt, %vad, %vsb : i1, i32\n"
      << "        %vsp = spirv.AccessChain %b1_v4i[%c0, %vsc] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %vdp = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %vv = spirv.Load \"StorageBuffer\" %vsp : vector<4xi32>\n"
      << "        spirv.Store \"StorageBuffer\" %vdp, %vv : vector<4xi32>\n"
      << "        spirv.Branch ^p_done\n"
      << "      ^p_nv1d:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec16_in, ^p_vin, ^p_nvin\n"
      // Path 2: vec16_inner (16B v4i inner-dim roll!)
      << "        ^p_vin:\n"
      << "          %inb = spirv.ShiftLeftLogical %inner, %eb : i32, i32\n"
      << "          %inv = spirv.ShiftRightLogical %inb, %c4 : i32, i32\n"
      << "          %ivz = spirv.IEqual %inv, %c0 : i32\n"
      << "          %ivs = spirv.Select %ivz, %c1, %inv : i1, i32\n"
      << "          %vdi = spirv.IMul %dim_s, %ivs : i32\n"
      << "          %vo = spirv.UDiv %gidx, %vdi : i32\n"
      << "          %vr = spirv.UMod %gidx, %vdi : i32\n"
      << "          %vc = spirv.UDiv %vr, %ivs : i32\n"
      << "          %vi = spirv.UMod %vr, %ivs : i32\n"
      << "          %vclt = spirv.ULessThan %vc, %rend : i32\n"
      << "          %vcad = spirv.IAdd %vc, %st : i32\n"
      << "          %vcsb = spirv.ISub %vc, %rend : i32\n"
      << "          %vcsc = spirv.Select %vclt, %vcad, %vcsb : i1, i32\n"
      << "          %vod = spirv.IMul %vo, %dim_s : i32\n"
      << "          %vodc = spirv.IAdd %vod, %vcsc : i32\n"
      << "          %vsp0 = spirv.IMul %vodc, %ivs : i32\n"
      << "          %vspi = spirv.IAdd %vsp0, %vi : i32\n"
      << "          %visp = spirv.AccessChain %b1_v4i[%c0, %vspi] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %vidp = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %viv = spirv.Load \"StorageBuffer\" %visp : vector<4xi32>\n"
      << "          spirv.Store \"StorageBuffer\" %vidp, %viv : vector<4xi32>\n"
      << "          spirv.Branch ^p_nv1dd\n"
      << "        ^p_nvin:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fast_1d4, ^p_1d4, ^p_sc\n"
      // Path 3: fast_1d_4elem (0 UDiv, arbitrary-shift 4-elem/thread 1D roll!)
      << "          ^p_1d4:\n"
      << "            %b4 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
      << "            %b4p4 = spirv.IAdd %b4, %c4 : i32\n"
      << "            %full4 = spirv.ULessThanEqual %b4p4, %dim_s : i32\n";
  emit_eb_dispatch("f4", [&](const std::string& t, int eb_m) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %full4, ^fl_" << t << ", ^tl_" << t << "\n"
        << "            ^fl_" << t << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = t + "_f" + std::to_string(k);
      const std::string dp = (k == 0) ? "%b4" : ("%d_" + kt);
      if (k > 0) out << "              " << dp << " = spirv.IAdd %b4, %c" << k << " : i32\n";
      out << "              %lt_" << kt << " = spirv.ULessThan " << dp << ", %rend : i32\n"
          << "              %ad_" << kt << " = spirv.IAdd " << dp << ", %st : i32\n"
          << "              %sb_" << kt << " = spirv.ISub " << dp << ", %rend : i32\n"
          << "              %sp_" << kt << " = spirv.Select %lt_" << kt << ", %ad_" << kt << ", %sb_"
          << kt << " : i1, i32\n";
      b211::emit_raw_copy_eb(out, kt, eb_m, "%sp_" + kt, dp);
    }
    out << "              spirv.Branch ^ftd_" << t << "\n"
        << "            ^tl_" << t << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string kt = t + "_t" + std::to_string(k);
      const std::string dp = (k == 0) ? "%b4" : ("%d_" + kt);
      if (k > 0) out << "              " << dp << " = spirv.IAdd %b4, %c" << k << " : i32\n";
      out << "              %ok_" << kt << " = spirv.ULessThan " << dp << ", %dim_s : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %ok_" << kt << ", ^g_" << kt << ", ^e_" << kt
          << "\n"
          << "              ^g_" << kt << ":\n"
          << "                %lt_" << kt << " = spirv.ULessThan " << dp << ", %rend : i32\n"
          << "                %ad_" << kt << " = spirv.IAdd " << dp << ", %st : i32\n"
          << "                %sb_" << kt << " = spirv.ISub " << dp << ", %rend : i32\n"
          << "                %sp_" << kt << " = spirv.Select %lt_" << kt << ", %ad_" << kt
          << ", %sb_" << kt << " : i1, i32\n";
      b211::emit_raw_copy_eb(out, kt, eb_m, "%sp_" + kt, dp);
      out << "                spirv.Branch ^e_" << kt << "\n"
          << "              ^e_" << kt << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^ftd_" << t << "\n"
        << "            ^ftd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  });
  out << "            spirv.Branch ^p_nvind\n"
      // Path 4: General scalar roll (hoisted eb, skips inner div when inner == 1)
      << "          ^p_sc:\n"
      << "            %in1 = spirv.IEqual %inner, %c1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %in1, ^sc_in1, ^sc_inn\n"
      << "            ^sc_in1:\n"
      << "              %so1 = spirv.UDiv %gidx, %dim_s : i32\n"
      << "              %sc1 = spirv.UMod %gidx, %dim_s : i32\n"
      << "              %lt1 = spirv.ULessThan %sc1, %rend : i32\n"
      << "              %ad1 = spirv.IAdd %sc1, %st : i32\n"
      << "              %sb1s = spirv.ISub %sc1, %rend : i32\n"
      << "              %sr1 = spirv.Select %lt1, %ad1, %sb1s : i1, i32\n"
      << "              %od1 = spirv.IMul %so1, %dim_s : i32\n"
      << "              %sp1 = spirv.IAdd %od1, %sr1 : i32\n"
      << "              spirv.Store \"Function\" %v_sp, %sp1 : i32\n"
      << "              spirv.Branch ^sc_ind\n"
      << "            ^sc_inn:\n"
      << "              %inz = spirv.IEqual %inner, %c0 : i32\n"
      << "              %ins = spirv.Select %inz, %c1, %inner : i1, i32\n"
      << "              %di = spirv.IMul %dim_s, %ins : i32\n"
      << "              %so = spirv.UDiv %gidx, %di : i32\n"
      << "              %sr = spirv.UMod %gidx, %di : i32\n"
      << "              %sc = spirv.UDiv %sr, %ins : i32\n"
      << "              %si = spirv.UMod %sr, %ins : i32\n"
      << "              %lt = spirv.ULessThan %sc, %rend : i32\n"
      << "              %ad = spirv.IAdd %sc, %st : i32\n"
      << "              %sb = spirv.ISub %sc, %rend : i32\n"
      << "              %src = spirv.Select %lt, %ad, %sb : i1, i32\n"
      << "              %od = spirv.IMul %so, %dim_s : i32\n"
      << "              %odc = spirv.IAdd %od, %src : i32\n"
      << "              %sp0 = spirv.IMul %odc, %ins : i32\n"
      << "              %spn = spirv.IAdd %sp0, %si : i32\n"
      << "              spirv.Store \"Function\" %v_sp, %spn : i32\n"
      << "              spirv.Branch ^sc_ind\n"
      << "            ^sc_ind:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sc_sp = spirv.Load \"Function\" %v_sp : i32\n";
  emit_eb_dispatch("sc", [&](const std::string& t, int eb_m) {
    b211::emit_raw_copy_eb(out, t, eb_m, "%sc_sp", "%gidx");
  });
  out << "            spirv.Branch ^p_nvind\n"
      << "          ^p_nvind:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p_nv1dd\n"
      << "        ^p_nv1dd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p_done\n"
      << "      ^p_done:\n"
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
      << "@arg0_i8, @arg0_i16, @arg0_v2i, @arg0_v4i, "
      << "@arg1_i8, @arg1_i16, @arg1_v2i, @arg1_v4i";
  for (std::size_t i = 0U; i < 7U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 5: metaflux_general_hist_lds  (Upgraded in Batch 213 — 100% ABI-Preserving!)
//   9 params = 3 SSBO + 6 PushConstant (24 B), 8,192 B LDS (2048 x i32),
//   LocalSize = 128, 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32+Wave64 portable!
//   Retires general_index Modes 12 (bincount) & 13 (histc).
//   Batch 213 Upgrade A:
//     - Coalesced i64 16B v4i loads (`vi0 = b2 + tid, vi1 = vi0 + 128`, `(t_start & 1) == 0`).
//     - Conflict-free packed-u16 phase-scheduled LDS engine (16-bank 8-phase for n_bins<=256,
//       8-bank 16-phase 512-bin stripe for n_bins>256 when t_len<500K): ZERO ballots/shuffles!
//     - Conflict-free 8-bank f32 16-phase LDS engine + hoisted in_i32 + 4x-unrolled coalesced
//       loads for weighted bincount (ZERO ballots/shuffles!).
//     - 512-bin 4-bank ballot fallback preserved for huge single-WG t_len (>=500K/1M).
// =============================================================================
std::string build_b211_hist_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wg2048 = "!spirv.ptr<!spirv.array<2048 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformBallot, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shHist : " << wg2048 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b211::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b211::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b211::kSbI16 << "\n";
  for (std::size_t i = 3U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_bb = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ph = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_act = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_ok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_bin = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_al = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ah = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_af = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b4 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b5 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b6 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b7 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w4 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w5 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w6 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w7 = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c768 = spirv.Constant 768 : i32\n"
      << "    %c896 = spirv.Constant 896 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c1536 = spirv.Constant 1536 : i32\n"
      << "    %c_500k = spirv.Constant 500000 : i32\n"
      << "    %c_1m = spirv.Constant 1000000 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_10000 = spirv.Constant 65536 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shHist = spirv.mlir.addressof @shHist : " << wg2048 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
      << "    %bank_b = spirv.ShiftLeftLogical %warp, %c9 : i32, i32\n"
      // Wave32 + Wave64 portable bank/phase bijections (zero cross-warp races, zero bank conflicts!)
      << "    %w32_id = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %w32_4 = spirv.ShiftLeftLogical %w32_id, %c2 : i32, i32\n"
      << "    %tid_m3 = spirv.BitwiseAnd %tid, %c3 : i32\n"
      << "    %bank16 = spirv.BitwiseOr %w32_4, %tid_m3 : i32\n"
      << "    %tid_s2 = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "    %phase8 = spirv.BitwiseAnd %tid_s2, %c7 : i32\n"
      << "    %w32_2 = spirv.ShiftLeftLogical %w32_id, %c1 : i32, i32\n"
      << "    %tid_m1 = spirv.BitwiseAnd %tid, %c1 : i32\n"
      << "    %bank8 = spirv.BitwiseOr %w32_2, %tid_m1 : i32\n"
      << "    %tid_s1 = spirv.ShiftRightLogical %tid, %c1 : i32, i32\n"
      << "    %phase16 = spirv.BitwiseAnd %tid_s1, %c15 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b211::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b211::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b211::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b211::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b211::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b211::kSbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b211::kSbV4I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b211::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b211::kSbI16 << "\n";
  const char* const s_names[6] = {"n_elems", "n_bins", "flags", "min_bits", "max_bits", "tile_sz"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  auto emit_store_rt_f32 = [&](const std::string& tag, const std::string& idx_ssa,
                               const std::string& val_f, const std::string& force_f32) {
    out << "            %sf32_" << tag << " = spirv.LogicalOr %dt_f32, " << force_f32 << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %sf32_" << tag << ", ^stf_" << tag << ", ^sth_"
        << tag << "\n"
        << "            ^stf_" << tag << ":\n";
    b211::emit_store_f32_dt(out, tag + "f", 0, "%b0_f32", "%b0_i16", idx_ssa, val_f);
    out << "              spirv.Branch ^std_" << tag << "\n"
        << "            ^sth_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^stb_" << tag << ", ^st16_" << tag
        << "\n"
        << "              ^stb_" << tag << ":\n";
    b211::emit_store_f32_dt(out, tag + "b", 1, "%b0_f32", "%b0_i16", idx_ssa, val_f);
    out << "                spirv.Branch ^sthd_" << tag << "\n"
        << "              ^st16_" << tag << ":\n";
    b211::emit_store_f32_dt(out, tag + "h", 2, "%b0_f32", "%b0_i16", idx_ssa, val_f);
    out << "                spirv.Branch ^sthd_" << tag << "\n"
        << "              ^sthd_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^std_" << tag << "\n"
        << "            ^std_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_store_unweighted_bin = [&](const std::string& tag, const std::string& gb_ssa,
                                       const std::string& cnt_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_m1, ^ru1_" << tag << ", ^ru0_" << tag << "\n"
        << "            ^ru1_" << tag << ":\n"
        << "              %tiu_" << tag << " = spirv.IAdd %tile_out_b, " << gb_ssa << " : i32\n"
        << "              %tpu_" << tag << " = spirv.AccessChain %b0_i32[%c0, %tiu_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %tpu_" << tag << ", " << cnt_ssa << " : i32\n"
        << "              spirv.Branch ^rud_" << tag << "\n"
        << "            ^ru0_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_hc, ^ru0h_" << tag << ", ^ru0b_" << tag
        << "\n"
        << "              ^ru0h_" << tag << ":\n"
        << "                %cf_" << tag << " = spirv.ConvertUToF " << cnt_ssa << " : i32 to f32\n";
    emit_store_rt_f32("ru0" + tag, gb_ssa, "%cf_" + tag, "%false_b");
    out << "                spirv.Branch ^ru0d_" << tag << "\n"
        << "              ^ru0b_" << tag << ":\n"
        << "                %ov_" << tag << " = spirv.CompositeConstruct " << cnt_ssa
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                %op_" << tag << " = spirv.AccessChain %b0_v2i[%c0, " << gb_ssa
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %op_" << tag << ", %ov_" << tag
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^ru0d_" << tag << "\n"
        << "              ^ru0d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^rud_" << tag << "\n"
        << "            ^rud_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_zero_lds = [&](const std::string& pfx) {
    for (int z = 0; z < 16; ++z) {
      out << "        %zc_" << pfx << z << " = spirv.Constant " << (z * 128) << " : i32\n"
          << "        %zi_" << pfx << z << " = spirv.IAdd %tid, %zc_" << pfx << z << " : i32\n"
          << "        %zp_" << pfx << z << " = spirv.AccessChain %shHist[%zi_" << pfx << z
          << "] : " << wg2048 << ", i32 -> " << b211::kPWgI32 << "\n"
          << "        spirv.Store \"Workgroup\" %zp_" << pfx << z << ", %c0 : i32\n";
    }
    out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  };

  auto emit_histc_map = [&](const std::string& tag, const std::string& v_ssa,
                            const std::string& in_ok, const std::string& cur_b_ssa,
                            const std::string& out_ok, const std::string& out_lb) {
    out << "            %ge_" << tag << " = spirv.FOrdGreaterThanEqual " << v_ssa
        << ", %hc_lo : f32\n"
        << "            %le_" << tag << " = spirv.FOrdLessThanEqual " << v_ssa
        << ", %hc_hi : f32\n"
        << "            %ir_" << tag << " = spirv.LogicalAnd %ge_" << tag << ", %le_" << tag
        << " : i1\n"
        << "            %ah_" << tag << " = spirv.FOrdEqual " << v_ssa << ", %hc_hi : f32\n"
        << "            %dv_" << tag << " = spirv.FSub " << v_ssa << ", %hc_lo : f32\n"
        << "            %nm_" << tag << " = spirv.FMul %dv_" << tag << ", %hc_nbf : f32\n"
        << "            %q_" << tag << " = spirv.FMul %nm_" << tag << ", %hc_inv : f32\n"
        << "            %fl_" << tag << " = spirv.GL.Floor %q_" << tag << " : f32\n"
        << "            %hmc0_" << tag << " = spirv.GL.FMax %fl_" << tag << ", %z_f : f32\n"
        << "            %hmc1_" << tag << " = spirv.GL.FMin %hmc0_" << tag << ", %hc_nbm1f : f32\n"
        << "            %bi0_" << tag << " = spirv.ConvertFToS %hmc1_" << tag << " : f32 to i32\n"
        << "            %bup_" << tag << " = spirv.IAdd %bi0_" << tag << ", %c1 : i32\n"
        << "            %bupf_" << tag << " = spirv.ConvertSToF %bup_" << tag << " : i32 to f32\n"
        << "            %upb_" << tag << " = spirv.FMul %bupf_" << tag << ", %hc_sp : f32\n"
        << "            %up0_" << tag << " = spirv.FOrdGreaterThanEqual %nm_" << tag << ", %upb_"
        << tag << " : f32\n"
        << "            %up1_" << tag << " = spirv.ULessThan %bi0_" << tag << ", %hc_nbm1 : i32\n"
        << "            %upok_" << tag << " = spirv.LogicalAnd %up0_" << tag << ", %up1_" << tag
        << " : i1\n"
        << "            %bdn_" << tag << " = spirv.ISub %bi0_" << tag << ", %c1 : i32\n"
        << "            %b0f_" << tag << " = spirv.ConvertSToF %bi0_" << tag << " : i32 to f32\n"
        << "            %dnb_" << tag << " = spirv.FMul %b0f_" << tag << ", %hc_sp : f32\n"
        << "            %dn0_" << tag << " = spirv.FOrdLessThan %nm_" << tag << ", %dnb_" << tag
        << " : f32\n"
        << "            %dn1_" << tag << " = spirv.UGreaterThan %bi0_" << tag << ", %c0 : i32\n"
        << "            %dnok_" << tag << " = spirv.LogicalAnd %dn0_" << tag << ", %dn1_" << tag
        << " : i1\n"
        << "            %bi1a_" << tag << " = spirv.Select %dnok_" << tag << ", %bdn_" << tag
        << ", %bi0_" << tag << " : i1, i32\n"
        << "            %bi1_" << tag << " = spirv.Select %upok_" << tag << ", %bup_" << tag
        << ", %bi1a_" << tag << " : i1, i32\n"
        << "            %bi_" << tag << " = spirv.Select %ah_" << tag << ", %hc_nbm1, %bi1_" << tag
        << " : i1, i32\n"
        << "            " << out_lb << " = spirv.ISub %bi_" << tag << ", %bb : i32\n"
        << "            %inb_" << tag << " = spirv.ULessThan " << out_lb << ", " << cur_b_ssa
        << " : i32\n"
        << "            %ok0_" << tag << " = spirv.LogicalAnd " << in_ok << ", %ir_" << tag
        << " : i1\n"
        << "            " << out_ok << " = spirv.LogicalAnd %ok0_" << tag << ", %inb_" << tag
        << " : i1\n";
  };

  // Conflict-free packed-u16 phase commit: commits n_el (1 or 4) local bins (%v_b0..%v_b{n_el-1};
  // sentinel >= %p_cur_b means invalid) across %p_nph phases with 0 ballots & 0 bank conflicts!
  auto emit_packed_phase_commit = [&](const std::string& tag, int n_el) {
    out << "            spirv.Store \"Function\" %v_ph, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^pc_h_" << tag << "\n"
        << "            ^pc_h_" << tag << ":\n"
        << "              %p_" << tag << " = spirv.Load \"Function\" %v_ph : i32\n"
        << "              %pl_" << tag << " = spirv.ULessThan %p_" << tag << ", %p_nph : i32\n"
        << "              spirv.BranchConditional %pl_" << tag << ", ^pc_b_" << tag << ", ^pc_e_"
        << tag << "\n"
        << "            ^pc_b_" << tag << ":\n"
        << "              %my_" << tag << " = spirv.IEqual %p_phase, %p_" << tag << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %my_" << tag << ", ^pc_a_" << tag << ", ^pc_d_"
        << tag << "\n"
        << "              ^pc_a_" << tag << ":\n";
    for (int q = 0; q < n_el; ++q) {
      const std::string qt = tag + "_" + std::to_string(q);
      out << "                %lb_" << qt << " = spirv.Load \"Function\" %v_b" << q << " : i32\n"
          << "                %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %p_cur : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << qt << ", ^pu_" << qt << ", ^pue_"
          << qt << "\n"
          << "                ^pu_" << qt << ":\n"
          << "                  %pr_" << qt << " = spirv.ShiftRightLogical %lb_" << qt
          << ", %c1 : i32, i32\n"
          << "                  %ps_" << qt << " = spirv.ShiftLeftLogical %pr_" << qt
          << ", %p_bsh : i32, i32\n"
          << "                  %sl_" << qt << " = spirv.BitwiseOr %ps_" << qt
          << ", %p_bank : i32\n"
          << "                  %od_" << qt << " = spirv.BitwiseAnd %lb_" << qt << ", %c1 : i32\n"
          << "                  %io_" << qt << " = spirv.INotEqual %od_" << qt << ", %c0 : i32\n"
          << "                  %in_" << qt << " = spirv.Select %io_" << qt
          << ", %c_10000, %c1 : i1, i32\n"
          << "                  %hp_" << qt << " = spirv.AccessChain %shHist[%sl_" << qt
          << "] : " << wg2048 << ", i32 -> " << b211::kPWgI32 << "\n"
          << "                  %ov_" << qt << " = spirv.Load \"Workgroup\" %hp_" << qt << " : i32\n"
          << "                  %nv_" << qt << " = spirv.IAdd %ov_" << qt << ", %in_" << qt
          << " : i32\n"
          << "                  spirv.Store \"Workgroup\" %hp_" << qt << ", %nv_" << qt << " : i32\n"
          << "                  spirv.Branch ^pue_" << qt << "\n"
          << "                ^pue_" << qt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^pc_d_" << tag << "\n"
        << "              ^pc_d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "              %pn_" << tag << " = spirv.IAdd %p_" << tag << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_ph, %pn_" << tag << " : i32\n"
        << "              spirv.Branch ^pc_h_" << tag << "\n"
        << "            ^pc_e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Conflict-free 8-bank f32 16-phase commit for weighted bincount!
  auto emit_wt_phase_commit = [&](const std::string& tag, int n_el) {
    out << "            spirv.Store \"Function\" %v_ph, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^wc_h_" << tag << "\n"
        << "            ^wc_h_" << tag << ":\n"
        << "              %p_" << tag << " = spirv.Load \"Function\" %v_ph : i32\n"
        << "              %pl_" << tag << " = spirv.ULessThan %p_" << tag << ", %c16 : i32\n"
        << "              spirv.BranchConditional %pl_" << tag << ", ^wc_b_" << tag << ", ^wc_e_"
        << tag << "\n"
        << "            ^wc_b_" << tag << ":\n"
        << "              %my_" << tag << " = spirv.IEqual %phase16, %p_" << tag << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %my_" << tag << ", ^wc_a_" << tag << ", ^wc_d_"
        << tag << "\n"
        << "              ^wc_a_" << tag << ":\n";
    for (int q = 0; q < n_el; ++q) {
      const std::string qt = tag + "_" + std::to_string(q);
      out << "                %lb_" << qt << " = spirv.Load \"Function\" %v_b" << q << " : i32\n"
          << "                %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %w_cur : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << qt << ", ^wu_" << qt << ", ^wue_"
          << qt << "\n"
          << "                ^wu_" << qt << ":\n"
          << "                  %wt_" << qt << " = spirv.Load \"Function\" %v_w" << q << " : f32\n"
          << "                  %ps_" << qt << " = spirv.ShiftLeftLogical %lb_" << qt
          << ", %c3 : i32, i32\n"
          << "                  %sl_" << qt << " = spirv.BitwiseOr %ps_" << qt
          << ", %bank8 : i32\n"
          << "                  %hp_" << qt << " = spirv.AccessChain %shHist[%sl_" << qt
          << "] : " << wg2048 << ", i32 -> " << b211::kPWgI32 << "\n"
          << "                  %oi_" << qt << " = spirv.Load \"Workgroup\" %hp_" << qt << " : i32\n"
          << "                  %of_" << qt << " = spirv.Bitcast %oi_" << qt << " : i32 to f32\n"
          << "                  %nf_" << qt << " = spirv.FAdd %of_" << qt << ", %wt_" << qt
          << " : f32\n"
          << "                  %ni_" << qt << " = spirv.Bitcast %nf_" << qt << " : f32 to i32\n"
          << "                  spirv.Store \"Workgroup\" %hp_" << qt << ", %ni_" << qt << " : i32\n"
          << "                  spirv.Branch ^wue_" << qt << "\n"
          << "                ^wue_" << qt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^wc_d_" << tag << "\n"
        << "              ^wc_d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "              %pn_" << tag << " = spirv.IAdd %p_" << tag << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_ph, %pn_" << tag << " : i32\n"
        << "              spirv.Branch ^wc_h_" << tag << "\n"
        << "            ^wc_e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub_m = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %i32_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "    %in_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "    %hc_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %hc_b = spirv.BitwiseAnd %hc_sh, %c1 : i32\n"
      << "    %is_hc = spirv.INotEqual %hc_b, %c0 : i32\n"
      << "    %hw_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_sh, %c1 : i32\n"
      << "    %has_wt = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %of_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %of_b = spirv.BitwiseAnd %of_sh, %c1 : i32\n"
      << "    %out_f32 = spirv.INotEqual %of_b, %c0 : i32\n"
      << "    %is_m2 = spirv.IEqual %sub_m, %c2 : i32\n"
      << "    %is_m1 = spirv.IEqual %sub_m, %c1 : i32\n"
      << "    %not_hc = spirv.LogicalNot %is_hc : i1\n"
      << "    %use_wt = spirv.LogicalAnd %not_hc, %has_wt : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m2, ^mode2_red, ^mode01_hist\n"
      // =======================================================================
      // Sub-mode 2: Reduce tile_hists[0..num_tiles-1, b] -> out[b]
      // =======================================================================
      << "    ^mode2_red:\n"
      << "      %m2_ok = spirv.ULessThan %gidx, %n_bins : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %m2_ok, ^m2_go, ^m2_dn\n"
      << "      ^m2_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_wt, ^m2_wf, ^m2_ui\n"
      << "        ^m2_wf:\n"
      << "          spirv.Store \"Function\" %v_af, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m2w_h\n"
      << "          ^m2w_h:\n"
      << "            %t = spirv.Load \"Function\" %v_it : i32\n"
      << "            %tc = spirv.ULessThan %t, %n_elems : i32\n"
      << "            spirv.BranchConditional %tc, ^m2w_b, ^m2w_e\n"
      << "          ^m2w_b:\n"
      << "            %tb = spirv.IMul %t, %n_bins : i32\n"
      << "            %ti = spirv.IAdd %tb, %gidx : i32\n"
      << "            %tp = spirv.AccessChain %b1_f32[%c0, %ti] : " << b211::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %tv = spirv.Load \"StorageBuffer\" %tp : f32\n"
      << "            %oa = spirv.Load \"Function\" %v_af : f32\n"
      << "            %na = spirv.FAdd %oa, %tv : f32\n"
      << "            spirv.Store \"Function\" %v_af, %na : f32\n"
      << "            %tn = spirv.IAdd %t, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %tn : i32\n"
      << "            spirv.Branch ^m2w_h\n"
      << "          ^m2w_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m2_wf_fin = spirv.Load \"Function\" %v_af : f32\n";
  emit_store_rt_f32("m2w", "%gidx", "%m2_wf_fin", "%out_f32");
  out << "          spirv.Branch ^m2_td\n"
      << "        ^m2_ui:\n"
      << "          spirv.Store \"Function\" %v_al, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_ah, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m2u_h\n"
      << "          ^m2u_h:\n"
      << "            %ut = spirv.Load \"Function\" %v_it : i32\n"
      << "            %utc = spirv.ULessThan %ut, %n_elems : i32\n"
      << "            spirv.BranchConditional %utc, ^m2u_b, ^m2u_e\n"
      << "          ^m2u_b:\n"
      << "            %utb = spirv.IMul %ut, %n_bins : i32\n"
      << "            %uti = spirv.IAdd %utb, %gidx : i32\n"
      << "            %utp = spirv.AccessChain %b1_i32[%c0, %uti] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %utv = spirv.Load \"StorageBuffer\" %utp : i32\n"
      << "            %ol = spirv.Load \"Function\" %v_al : i32\n"
      << "            %oh = spirv.Load \"Function\" %v_ah : i32\n"
      << "            %nl = spirv.IAdd %ol, %utv : i32\n"
      << "            %cy = spirv.ULessThan %nl, %ol : i32\n"
      << "            %ci = spirv.Select %cy, %c1, %c0 : i1, i32\n"
      << "            %nh = spirv.IAdd %oh, %ci : i32\n"
      << "            spirv.Store \"Function\" %v_al, %nl : i32\n"
      << "            spirv.Store \"Function\" %v_ah, %nh : i32\n"
      << "            %utn = spirv.IAdd %ut, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %utn : i32\n"
      << "            spirv.Branch ^m2u_h\n"
      << "          ^m2u_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fl = spirv.Load \"Function\" %v_al : i32\n"
      << "          %fh = spirv.Load \"Function\" %v_ah : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_hc, ^m2u_hc, ^m2u_bc\n"
      << "          ^m2u_hc:\n"
      << "            %cf = spirv.ConvertUToF %fl : i32 to f32\n";
  emit_store_rt_f32("m2hc", "%gidx", "%cf", "%false_b");
  out << "            spirv.Branch ^m2u_sd\n"
      << "          ^m2u_bc:\n"
      << "            %ov = spirv.CompositeConstruct %fl, %fh : (i32, i32) -> vector<2xi32>\n"
      << "            %op = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %op, %ov : vector<2xi32>\n"
      << "            spirv.Branch ^m2u_sd\n"
      << "          ^m2u_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m2_td\n"
      << "        ^m2_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m2_dn\n"
      << "      ^m2_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // Sub-modes 0 & 1: Zero-Atomic Privatized LDS Histogram
      // =======================================================================
      << "    ^mode01_hist:\n"
      << "      %st_raw = spirv.IMul %wid, %tile_sz : i32\n"
      << "      %st0 = spirv.Select %is_m1, %st_raw, %c0 : i1, i32\n"
      << "      %st_lt = spirv.ULessThan %st0, %n_elems : i32\n"
      << "      %t_start = spirv.Select %st_lt, %st0, %n_elems : i1, i32\n"
      << "      %en_raw = spirv.IAdd %t_start, %tile_sz : i32\n"
      << "      %en_lt = spirv.ULessThan %en_raw, %n_elems : i32\n"
      << "      %en1 = spirv.Select %en_lt, %en_raw, %n_elems : i1, i32\n"
      << "      %t_end = spirv.Select %is_m1, %en1, %n_elems : i1, i32\n"
      << "      %t_len = spirv.ISub %t_end, %t_start : i32\n"
      // Relaxed alignment: i64 v4i only needs (t_start & 1) == 0; i32/histc needs (t_start & 3) == 0!
      << "      %not_i32 = spirv.LogicalNot %in_i32 : i1\n"
      << "      %not_wt = spirv.LogicalNot %has_wt : i1\n"
      << "      %i64_uw0 = spirv.LogicalAnd %not_hc, %not_wt : i1\n"
      << "      %is_i64_uw = spirv.LogicalAnd %i64_uw0, %not_i32 : i1\n"
      << "      %al_msk = spirv.Select %is_i64_uw, %c1, %c3 : i1, i32\n"
      << "      %st_al_b = spirv.BitwiseAnd %t_start, %al_msk : i32\n"
      << "      %st_al = spirv.IEqual %st_al_b, %c0 : i32\n"
      << "      %vc_raw = spirv.ShiftRightLogical %t_len, %c9 : i32, i32\n"
      << "      %vc_cnt = spirv.Select %st_al, %vc_raw, %c0 : i1, i32\n"
      << "      %vc_el = spirv.ShiftLeftLogical %vc_cnt, %c9 : i32, i32\n"
      << "      %t_vend = spirv.IAdd %t_start, %vc_el : i32\n"
      << "      %vc1k_raw = spirv.ShiftRightLogical %t_len, %c10 : i32, i32\n"
      << "      %vc1k_cnt = spirv.Select %st_al, %vc1k_raw, %c0 : i1, i32\n"
      << "      %vc1k_el = spirv.ShiftLeftLogical %vc1k_cnt, %c10 : i32, i32\n"
      << "      %t_v1k = spirv.IAdd %t_start, %vc1k_el : i32\n"
      << "      %wt_vc = spirv.ShiftLeftLogical %vc1k_raw, %c10 : i32, i32\n"
      << "      %wt_vend = spirv.IAdd %t_start, %wt_vc : i32\n"
      // Precompute histc parameters
      << "      %hc_lor = spirv.Bitcast %min_bits : i32 to f32\n"
      << "      %hc_hir = spirv.Bitcast %max_bits : i32 to f32\n"
      << "      %hc_eq = spirv.FOrdEqual %hc_lor, %hc_hir : f32\n"
      << "      %hc_lom = spirv.FSub %hc_lor, %half_f : f32\n"
      << "      %hc_hip = spirv.FAdd %hc_hir, %half_f : f32\n"
      << "      %hc_lo = spirv.Select %hc_eq, %hc_lom, %hc_lor : i1, f32\n"
      << "      %hc_hi = spirv.Select %hc_eq, %hc_hip, %hc_hir : i1, f32\n"
      << "      %hc_sp = spirv.FSub %hc_hi, %hc_lo : f32\n"
      << "      %hc_spok = spirv.FOrdGreaterThan %hc_sp, %z_f : f32\n"
      << "      %hc_sps = spirv.Select %hc_spok, %hc_sp, %one_f : i1, f32\n"
      << "      %hc_inv = spirv.FDiv %one_f, %hc_sps : f32\n"
      << "      %nb_z = spirv.IEqual %n_bins, %c0 : i32\n"
      << "      %nb_s = spirv.Select %nb_z, %c1, %n_bins : i1, i32\n"
      << "      %hc_nbf = spirv.ConvertUToF %nb_s : i32 to f32\n"
      << "      %hc_nbm1 = spirv.ISub %nb_s, %c1 : i32\n"
      << "      %hc_nbm1f = spirv.ConvertUToF %hc_nbm1 : i32 to f32\n"
      << "      %tile_out_b = spirv.IMul %wid, %n_bins : i32\n"
      // Dispatch between: (1) Weighted 8-bank 16-phase f32 engine,
      //                   (2) Unweighted packed-u16 phase engine (16-bank/8-phase or 8-bank/16-phase),
      //                   (3) Unweighted 512-bin 4-bank ballot fallback (huge t_len >= 500K/1M).
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %use_wt, ^eng_wt, ^eng_uw\n"
      // =======================================================================
      // Engine 2: Weighted Bincount — 8-Bank f32 16-Phase Conflict-Free LDS!
      //   256 bins x 8 banks = 2048 i32 (8192 B), hoisted dt & in_i32, 4x coalesced!
      // =======================================================================
      << "      ^eng_wt:\n"
      << "        spirv.Store \"Function\" %v_bb, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^wbs_h\n"
      << "        ^wbs_h:\n"
      << "          %wbb = spirv.Load \"Function\" %v_bb : i32\n"
      << "          %wbb_lt = spirv.ULessThan %wbb, %n_bins : i32\n"
      << "          spirv.BranchConditional %wbb_lt, ^wbs_b, ^wbs_e\n"
      << "        ^wbs_b:\n"
      << "          %wrem = spirv.ISub %n_bins, %wbb : i32\n"
      << "          %wrlt = spirv.ULessThan %wrem, %c256 : i32\n"
      << "          %w_cur = spirv.Select %wrlt, %wrem, %c256 : i1, i32\n";
  emit_zero_lds("w");
  auto emit_wt_body = [&](const std::string& t, int dm, bool idx32) {
    // 8x-unrolled 1024-elem coalesced loop (2x fewer Subgroup barriers per element!)
    out << "            spirv.Store \"Function\" %v_it, %t_start : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^wtv_h_" << t << "\n"
        << "            ^wtv_h_" << t << ":\n"
        << "              %bs_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %vc_" << t << " = spirv.ULessThan %bs_" << t << ", %wt_vend : i32\n"
        << "              spirv.BranchConditional %vc_" << t << ", ^wtv_b_" << t << ", ^wtv_e_" << t
        << "\n"
        << "            ^wtv_b_" << t << ":\n";
    const char* const offs[8] = {"%c0",   "%c128", "%c256", "%c384",
                                 "%c512", "%c640", "%c768", "%c896"};
    for (int q = 0; q < 8; ++q) {
      const std::string qt = t + "_q" + std::to_string(q);
      out << "              %e0_" << qt << " = spirv.IAdd %bs_" << t << ", %tid : i32\n"
          << "              %ei_" << qt << " = spirv.IAdd %e0_" << qt << ", " << offs[q]
          << " : i32\n";
      if (idx32) {
        out << "              %ip_" << qt << " = spirv.AccessChain %b1_i32[%c0, %ei_" << qt
            << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              %iv_" << qt << " = spirv.Load \"StorageBuffer\" %ip_" << qt
            << " : i32\n"
            << "              %lb_" << qt << " = spirv.ISub %iv_" << qt << ", %wbb : i32\n"
            << "              %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %w_cur : i32\n";
      } else {
        out << "              %ip_" << qt << " = spirv.AccessChain %b1_v2i[%c0, %ei_" << qt
            << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "              %iv_" << qt << " = spirv.Load \"StorageBuffer\" %ip_" << qt
            << " : vector<2xi32>\n"
            << "              %lo_" << qt << " = spirv.CompositeExtract %iv_" << qt
            << "[0 : i32] : vector<2xi32>\n"
            << "              %hi_" << qt << " = spirv.CompositeExtract %iv_" << qt
            << "[1 : i32] : vector<2xi32>\n"
            << "              %hz_" << qt << " = spirv.IEqual %hi_" << qt << ", %c0 : i32\n"
            << "              %lb_" << qt << " = spirv.ISub %lo_" << qt << ", %wbb : i32\n"
            << "              %in_" << qt << " = spirv.ULessThan %lb_" << qt << ", %w_cur : i32\n"
            << "              %ok_" << qt << " = spirv.LogicalAnd %hz_" << qt << ", %in_" << qt
            << " : i1\n";
      }
      out << "              %ef_" << qt << " = spirv.Select %ok_" << qt << ", %lb_" << qt
          << ", %c256 : i1, i32\n"
          << "              spirv.Store \"Function\" %v_b" << q << ", %ef_" << qt << " : i32\n"
          << "              spirv.Store \"Function\" %v_w" << q << ", %z_f : f32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %ok_" << qt << ", ^wl_" << qt << ", ^wle_"
          << qt << "\n"
          << "              ^wl_" << qt << ":\n";
      b211::emit_load_f32_dt(out, qt + "w", dm, "%b2_f32", "%b2_i16", "%ei_" + qt, "%wv_" + qt);
      out << "                spirv.Store \"Function\" %v_w" << q << ", %wv_" << qt << " : f32\n"
          << "                spirv.Branch ^wle_" << qt << "\n"
          << "              ^wle_" << qt << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    emit_wt_phase_commit(t + "v", 8);
    out << "              %bn_" << t << " = spirv.IAdd %bs_" << t << ", %c1024 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bn_" << t << " : i32\n"
        << "              spirv.Branch ^wtv_h_" << t << "\n"
        << "            ^wtv_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        // Scalar tail (< 512 elems, 128/iter)
        << "            spirv.Store \"Function\" %v_it, %wt_vend : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^wts_h_" << t << "\n"
        << "            ^wts_h_" << t << ":\n"
        << "              %bss_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %sc_" << t << " = spirv.ULessThan %bss_" << t << ", %t_end : i32\n"
        << "              spirv.BranchConditional %sc_" << t << ", ^wts_b_" << t << ", ^wts_e_" << t
        << "\n"
        << "            ^wts_b_" << t << ":\n"
        << "              %eis_" << t << " = spirv.IAdd %bss_" << t << ", %tid : i32\n"
        << "              %eks_" << t << " = spirv.ULessThan %eis_" << t << ", %t_end : i32\n"
        << "              spirv.Store \"Function\" %v_b0, %c256 : i32\n"
        << "              spirv.Store \"Function\" %v_w0, %z_f : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eks_" << t << ", ^wsl_" << t << ", ^wsle_" << t
        << "\n"
        << "              ^wsl_" << t << ":\n";
    if (idx32) {
      out << "                %ips_" << t << " = spirv.AccessChain %b1_i32[%c0, %eis_" << t
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %ivs_" << t << " = spirv.Load \"StorageBuffer\" %ips_" << t
          << " : i32\n"
          << "                %lbs_" << t << " = spirv.ISub %ivs_" << t << ", %wbb : i32\n"
          << "                %oks_" << t << " = spirv.ULessThan %lbs_" << t << ", %w_cur : i32\n";
    } else {
      out << "                %ips_" << t << " = spirv.AccessChain %b1_v2i[%c0, %eis_" << t
          << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                %ivs_" << t << " = spirv.Load \"StorageBuffer\" %ips_" << t
          << " : vector<2xi32>\n"
          << "                %los_" << t << " = spirv.CompositeExtract %ivs_" << t
          << "[0 : i32] : vector<2xi32>\n"
          << "                %his_" << t << " = spirv.CompositeExtract %ivs_" << t
          << "[1 : i32] : vector<2xi32>\n"
          << "                %hzs_" << t << " = spirv.IEqual %his_" << t << ", %c0 : i32\n"
          << "                %lbs_" << t << " = spirv.ISub %los_" << t << ", %wbb : i32\n"
          << "                %ins_" << t << " = spirv.ULessThan %lbs_" << t << ", %w_cur : i32\n"
          << "                %oks_" << t << " = spirv.LogicalAnd %hzs_" << t << ", %ins_" << t
          << " : i1\n";
    }
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %oks_" << t << ", ^wsw_" << t << ", ^wswe_"
        << t << "\n"
        << "                ^wsw_" << t << ":\n";
    b211::emit_load_f32_dt(out, t + "sw", dm, "%b2_f32", "%b2_i16", "%eis_" + t, "%wvs_" + t);
    out << "                  spirv.Store \"Function\" %v_b0, %lbs_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_w0, %wvs_" << t << " : f32\n"
        << "                  spirv.Branch ^wswe_" << t << "\n"
        << "                ^wswe_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^wsle_" << t << "\n"
        << "              ^wsle_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    emit_wt_phase_commit(t + "s", 1);
    out << "              %bns_" << t << " = spirv.IAdd %bss_" << t << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bns_" << t << " : i32\n"
        << "              spirv.Branch ^wts_h_" << t << "\n"
        << "            ^wts_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  auto emit_wt_dt = [&](const std::string& t, int dm) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %in_i32, ^w32_" << t << ", ^w64_" << t << "\n"
        << "            ^w32_" << t << ":\n";
    emit_wt_body(t + "3", dm, true);
    out << "              spirv.Branch ^wd_" << t << "\n"
        << "            ^w64_" << t << ":\n";
    emit_wt_body(t + "6", dm, false);
    out << "              spirv.Branch ^wd_" << t << "\n"
        << "            ^wd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^ew_f, ^ew_h\n"
      << "          ^ew_f:\n";
  emit_wt_dt("wf", 0);
  out << "            spirv.Branch ^ew_d\n"
      << "          ^ew_h:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^ew_b, ^ew_16\n"
      << "            ^ew_b:\n";
  emit_wt_dt("wb", 1);
  out << "              spirv.Branch ^ew_hd\n"
      << "            ^ew_16:\n";
  emit_wt_dt("wh", 2);
  out << "              spirv.Branch ^ew_hd\n"
      << "            ^ew_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ew_d\n"
      << "          ^ew_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  // Reduce 8 banks for 256 bins (2 bins/thread: tid and tid + 128) with XOR bank swizzle!
  for (int q = 0; q < 2; ++q) {
    const std::string qt = "wr" + std::to_string(q);
    out << "          %qo_" << qt << " = spirv.Constant " << (q * 128) << " : i32\n"
        << "          %lb_" << qt << " = spirv.IAdd %tid, %qo_" << qt << " : i32\n"
        << "          %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %w_cur : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ok_" << qt << ", ^wrg_" << qt << ", ^wre_" << qt
        << "\n"
        << "          ^wrg_" << qt << ":\n"
        << "            %gb_" << qt << " = spirv.IAdd %wbb, %lb_" << qt << " : i32\n"
        << "            %bs_" << qt << " = spirv.ShiftLeftLogical %lb_" << qt << ", %c3 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_af, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_rk, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^wrl_h_" << qt << "\n"
        << "            ^wrl_h_" << qt << ":\n"
        << "              %k_" << qt << " = spirv.Load \"Function\" %v_rk : i32\n"
        << "              %kl_" << qt << " = spirv.ULessThan %k_" << qt << ", %c8 : i32\n"
        << "              spirv.BranchConditional %kl_" << qt << ", ^wrl_b_" << qt << ", ^wrl_e_"
        << qt << "\n"
        << "            ^wrl_b_" << qt << ":\n"
        << "              %kx_" << qt << " = spirv.BitwiseXor %k_" << qt << ", %tid : i32\n"
        << "              %kb_" << qt << " = spirv.BitwiseAnd %kx_" << qt << ", %c7 : i32\n"
        << "              %sl_" << qt << " = spirv.BitwiseOr %bs_" << qt << ", %kb_" << qt
        << " : i32\n"
        << "              %hp_" << qt << " = spirv.AccessChain %shHist[%sl_" << qt
        << "] : " << wg2048 << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              %wi_" << qt << " = spirv.Load \"Workgroup\" %hp_" << qt << " : i32\n"
        << "              %wf_" << qt << " = spirv.Bitcast %wi_" << qt << " : i32 to f32\n"
        << "              %oa_" << qt << " = spirv.Load \"Function\" %v_af : f32\n"
        << "              %na_" << qt << " = spirv.FAdd %oa_" << qt << ", %wf_" << qt << " : f32\n"
        << "              spirv.Store \"Function\" %v_af, %na_" << qt << " : f32\n"
        << "              %kn_" << qt << " = spirv.IAdd %k_" << qt << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_rk, %kn_" << qt << " : i32\n"
        << "              spirv.Branch ^wrl_h_" << qt << "\n"
        << "            ^wrl_e_" << qt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %fs_" << qt << " = spirv.Load \"Function\" %v_af : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_m1, ^wr1_" << qt << ", ^wr0_" << qt << "\n"
        << "            ^wr1_" << qt << ":\n"
        << "              %ti_" << qt << " = spirv.IAdd %tile_out_b, %gb_" << qt << " : i32\n"
        << "              %tp_" << qt << " = spirv.AccessChain %b0_f32[%c0, %ti_" << qt
        << "] : " << b211::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %tp_" << qt << ", %fs_" << qt << " : f32\n"
        << "              spirv.Branch ^wrd_" << qt << "\n"
        << "            ^wr0_" << qt << ":\n";
    emit_store_rt_f32("wr0" + qt, "%gb_" + qt, "%fs_" + qt, "%out_f32");
    out << "              spirv.Branch ^wrd_" << qt << "\n"
        << "            ^wrd_" << qt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^wre_" << qt << "\n"
        << "          ^wre_" << qt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  }
  out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %wbb_n = spirv.IAdd %wbb, %c256 : i32\n"
      << "          spirv.Store \"Function\" %v_bb, %wbb_n : i32\n"
      << "          spirv.Branch ^wbs_h\n"
      << "        ^wbs_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^eng_done\n"
      // =======================================================================
      // Unweighted bincount (i32/i64) & histc (f32/bf16/f16):
      //   Choose Engine 1 (Packed-u16 16-bank/8-phase or 8-bank/16-phase, 0 ballots!)
      //   vs Engine 3 (512-bin 4-bank ballot fallback for huge single-WG t_len).
      // =======================================================================
      << "      ^eng_uw:\n"
      << "        %nb_le256 = spirv.ULessThanEqual %n_bins, %c256 : i32\n"
      << "        %tl_lt1m = spirv.ULessThan %t_len, %c_1m : i32\n"
      << "        %tl_lt500k = spirv.ULessThan %t_len, %c_500k : i32\n"
      << "        %use_p16 = spirv.LogicalAnd %nb_le256, %tl_lt1m : i1\n"
      << "        %use_pk = spirv.Select %nb_le256, %tl_lt1m, %tl_lt500k : i1, i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_pk, ^eng_pk, ^eng_bal\n"
      // =======================================================================
      // Engine 1: Conflict-Free Packed-u16 Phase-Scheduled LDS Engine!
      //   use_p16 == 1: 256-bin stripe, 16 banks, 8 phases  (1 pass for n_bins<=256!)
      //   use_p16 == 0: 512-bin stripe,  8 banks, 16 phases (2 passes for n_bins=1024!)
      // =======================================================================
      << "        ^eng_pk:\n"
      << "          %p_stripe = spirv.Select %use_p16, %c256, %c512 : i1, i32\n"
      << "          %p_nph = spirv.Select %use_p16, %c8, %c16 : i1, i32\n"
      << "          %p_bsh = spirv.Select %use_p16, %c4, %c3 : i1, i32\n"
      << "          %p_bank = spirv.Select %use_p16, %bank16, %bank8 : i1, i32\n"
      << "          %p_phase = spirv.Select %use_p16, %phase8, %phase16 : i1, i32\n"
      << "          %p_nbanks = spirv.Select %use_p16, %c16, %c8 : i1, i32\n"
      << "          %p_bmsk = spirv.ISub %p_nbanks, %c1 : i32\n"
      << "          %p_npairs = spirv.ShiftRightLogical %p_stripe, %c1 : i32, i32\n"
      << "          spirv.Store \"Function\" %v_bb, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pbs_h\n"
      << "          ^pbs_h:\n"
      << "            %bb = spirv.Load \"Function\" %v_bb : i32\n"
      << "            %pbb_lt = spirv.ULessThan %bb, %n_bins : i32\n"
      << "            spirv.BranchConditional %pbb_lt, ^pbs_b, ^pbs_e\n"
      << "          ^pbs_b:\n"
      << "            %prem = spirv.ISub %n_bins, %bb : i32\n"
      << "            %prlt = spirv.ULessThan %prem, %p_stripe : i32\n"
      << "            %p_cur = spirv.Select %prlt, %prem, %p_stripe : i1, i32\n";
  emit_zero_lds("p");
  // Emit packed-u16 histc dt path (8 elems/thread = 1024/iter -> 2x fewer barriers!)
  auto emit_pk_hc_dt = [&](const std::string& t, int dm) {
    out << "            spirv.Store \"Function\" %v_it, %t_start : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^phv_h_" << t << "\n"
        << "            ^phv_h_" << t << ":\n"
        << "              %bs_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %vc_" << t << " = spirv.ULessThan %bs_" << t << ", %t_v1k : i32\n"
        << "              spirv.BranchConditional %vc_" << t << ", ^phv_b_" << t << ", ^phv_e_" << t
        << "\n"
        << "            ^phv_b_" << t << ":\n"
        << "              %b4_" << t << " = spirv.ShiftRightLogical %bs_" << t << ", %c2 : i32, i32\n"
        << "              %vi0_" << t << " = spirv.IAdd %b4_" << t << ", %tid : i32\n"
        << "              %vi1_" << t << " = spirv.IAdd %vi0_" << t << ", %c128 : i32\n";
    b211::emit_load4_f32_dt(out, t + "v0", dm, "%b1_v4f", "%b1_v2i", "%vi0_" + t, "%f0_" + t,
                            "%f1_" + t, "%f2_" + t, "%f3_" + t);
    b211::emit_load4_f32_dt(out, t + "v1", dm, "%b1_v4f", "%b1_v2i", "%vi1_" + t, "%f4_" + t,
                            "%f5_" + t, "%f6_" + t, "%f7_" + t);
    for (int q = 0; q < 8; ++q) {
      const std::string qt = t + "_q" + std::to_string(q);
      emit_histc_map(qt, "%f" + std::to_string(q) + "_" + t, "%hc_spok", "%p_cur", "%ok_" + qt,
                     "%lb_" + qt);
      out << "              %ef_" << qt << " = spirv.Select %ok_" << qt << ", %lb_" << qt
          << ", %c512 : i1, i32\n"
          << "              spirv.Store \"Function\" %v_b" << q << ", %ef_" << qt << " : i32\n";
    }
    emit_packed_phase_commit(t + "v", 8);
    out << "              %bn_" << t << " = spirv.IAdd %bs_" << t << ", %c1024 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bn_" << t << " : i32\n"
        << "              spirv.Branch ^phv_h_" << t << "\n"
        << "            ^phv_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Store \"Function\" %v_it, %t_v1k : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^phs_h_" << t << "\n"
        << "            ^phs_h_" << t << ":\n"
        << "              %bss_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %sc_" << t << " = spirv.ULessThan %bss_" << t << ", %t_end : i32\n"
        << "              spirv.BranchConditional %sc_" << t << ", ^phs_b_" << t << ", ^phs_e_" << t
        << "\n"
        << "            ^phs_b_" << t << ":\n"
        << "              %ei_" << t << " = spirv.IAdd %bss_" << t << ", %tid : i32\n"
        << "              %ek_" << t << " = spirv.ULessThan %ei_" << t << ", %t_end : i32\n"
        << "              spirv.Store \"Function\" %v_b0, %c512 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ek_" << t << ", ^phl_" << t << ", ^phle_" << t
        << "\n"
        << "              ^phl_" << t << ":\n";
    b211::emit_load_f32_dt(out, t + "s", dm, "%b1_f32", "%b1_i16", "%ei_" + t, "%sv_" + t);
    emit_histc_map(t + "s", "%sv_" + t, "%ek_" + t, "%p_cur", "%sok_" + t, "%slb_" + t);
    out << "                %sef_" << t << " = spirv.Select %sok_" << t << ", %slb_" << t
        << ", %c512 : i1, i32\n"
        << "                spirv.Store \"Function\" %v_b0, %sef_" << t << " : i32\n"
        << "                spirv.Branch ^phle_" << t << "\n"
        << "              ^phle_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    emit_packed_phase_commit(t + "s", 1);
    out << "              %bns_" << t << " = spirv.IAdd %bss_" << t << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bns_" << t << " : i32\n"
        << "              spirv.Branch ^phs_h_" << t << "\n"
        << "            ^phs_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_hc, ^pk_hc, ^pk_bc\n"
      << "            ^pk_hc:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %hc_spok, ^pkh_r, ^pkh_d\n"
      << "              ^pkh_r:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_f32, ^pkh_f, ^pkh_h\n"
      << "                ^pkh_f:\n";
  emit_pk_hc_dt("phf", 0);
  out << "                  spirv.Branch ^pkh_dtd\n"
      << "                ^pkh_h:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_bf, ^pkh_b, ^pkh_16\n"
      << "                  ^pkh_b:\n";
  emit_pk_hc_dt("phb", 1);
  out << "                    spirv.Branch ^pkh_hd\n"
      << "                  ^pkh_16:\n";
  emit_pk_hc_dt("phh", 2);
  out << "                    spirv.Branch ^pkh_hd\n"
      << "                  ^pkh_hd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^pkh_dtd\n"
      << "                ^pkh_dtd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^pkh_d\n"
      << "              ^pkh_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^pk_ad\n"
      // Unweighted bincount (i32 & coalesced i64!) -> packed-u16 phase engine!
      << "            ^pk_bc:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %in_i32, ^pk_32, ^pk_64\n"
      << "              ^pk_32:\n"
      << "                spirv.Store \"Function\" %v_it, %t_start : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^p32v_h\n"
      << "                ^p32v_h:\n"
      << "                  %bs32p = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %vc32p = spirv.ULessThan %bs32p, %t_v1k : i32\n"
      << "                  spirv.BranchConditional %vc32p, ^p32v_b, ^p32v_e\n"
      << "                ^p32v_b:\n"
      << "                  %b4p = spirv.ShiftRightLogical %bs32p, %c2 : i32, i32\n"
      << "                  %vi0p3 = spirv.IAdd %b4p, %tid : i32\n"
      << "                  %vi1p3 = spirv.IAdd %vi0p3, %c128 : i32\n"
      << "                  %vp0p3 = spirv.AccessChain %b1_v4i[%c0, %vi0p3] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vp1p3 = spirv.AccessChain %b1_v4i[%c0, %vi1p3] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vv0p3 = spirv.Load \"StorageBuffer\" %vp0p3 : vector<4xi32>\n"
      << "                  %vv1p3 = spirv.Load \"StorageBuffer\" %vp1p3 : vector<4xi32>\n";
  for (int q = 0; q < 8; ++q) {
    const char* vv = (q < 4) ? "%vv0p3" : "%vv1p3";
    out << "                  %x32p" << q << " = spirv.CompositeExtract " << vv << "[" << (q & 3)
        << " : i32] : vector<4xi32>\n"
        << "                  %lb32p" << q << " = spirv.ISub %x32p" << q << ", %bb : i32\n"
        << "                  spirv.Store \"Function\" %v_b" << q << ", %lb32p" << q << " : i32\n";
  }
  emit_packed_phase_commit("p32v", 8);
  out << "                  %bn32p = spirv.IAdd %bs32p, %c1024 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn32p : i32\n"
      << "                  spirv.Branch ^p32v_h\n"
      << "                ^p32v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Store \"Function\" %v_it, %t_v1k : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^p32s_h\n"
      << "                ^p32s_h:\n"
      << "                  %bs32ps = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %sc32p = spirv.ULessThan %bs32ps, %t_end : i32\n"
      << "                  spirv.BranchConditional %sc32p, ^p32s_b, ^p32s_e\n"
      << "                ^p32s_b:\n"
      << "                  %ei32p = spirv.IAdd %bs32ps, %tid : i32\n"
      << "                  %ek32p = spirv.ULessThan %ei32p, %t_end : i32\n"
      << "                  spirv.Store \"Function\" %v_b0, %c512 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ek32p, ^p32l, ^p32le\n"
      << "                  ^p32l:\n"
      << "                    %ep32p = spirv.AccessChain %b1_i32[%c0, %ei32p] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %ev32p = spirv.Load \"StorageBuffer\" %ep32p : i32\n"
      << "                    %lb32ps = spirv.ISub %ev32p, %bb : i32\n"
      << "                    spirv.Store \"Function\" %v_b0, %lb32ps : i32\n"
      << "                    spirv.Branch ^p32le\n"
      << "                  ^p32le:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n";
  emit_packed_phase_commit("p32s", 1);
  out << "                  %bn32ps = spirv.IAdd %bs32ps, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn32ps : i32\n"
      << "                  spirv.Branch ^p32s_h\n"
      << "                ^p32s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^pk_bcd\n"
      // i64 unweighted: 4x 16B v4i coalesced loads = 8 i64s/thread (1024/iter -> 2x fewer barriers!)
      << "              ^pk_64:\n"
      << "                spirv.Store \"Function\" %v_it, %t_start : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^p64v_h\n"
      << "                ^p64v_h:\n"
      << "                  %bs64p = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %vc64p = spirv.ULessThan %bs64p, %t_v1k : i32\n"
      << "                  spirv.BranchConditional %vc64p, ^p64v_b, ^p64v_e\n"
      << "                ^p64v_b:\n"
      << "                  %b2p = spirv.ShiftRightLogical %bs64p, %c1 : i32, i32\n"
      << "                  %vi0p = spirv.IAdd %b2p, %tid : i32\n"
      << "                  %vi1p = spirv.IAdd %vi0p, %c128 : i32\n"
      << "                  %vi2p = spirv.IAdd %vi0p, %c256 : i32\n"
      << "                  %vi3p = spirv.IAdd %vi0p, %c384 : i32\n"
      << "                  %vp0p = spirv.AccessChain %b1_v4i[%c0, %vi0p] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vp1p = spirv.AccessChain %b1_v4i[%c0, %vi1p] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vp2p = spirv.AccessChain %b1_v4i[%c0, %vi2p] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vp3p = spirv.AccessChain %b1_v4i[%c0, %vi3p] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vv0p = spirv.Load \"StorageBuffer\" %vp0p : vector<4xi32>\n"
      << "                  %vv1p = spirv.Load \"StorageBuffer\" %vp1p : vector<4xi32>\n"
      << "                  %vv2p = spirv.Load \"StorageBuffer\" %vp2p : vector<4xi32>\n"
      << "                  %vv3p = spirv.Load \"StorageBuffer\" %vp3p : vector<4xi32>\n";
  const char* const vv64[4] = {"%vv0p", "%vv1p", "%vv2p", "%vv3p"};
  for (int q = 0; q < 8; ++q) {
    const char* vv = vv64[q >> 1];
    const int lo_i = (q & 1) * 2;
    const int hi_i = lo_i + 1;
    out << "                  %lo64p" << q << " = spirv.CompositeExtract " << vv << "[" << lo_i
        << " : i32] : vector<4xi32>\n"
        << "                  %hi64p" << q << " = spirv.CompositeExtract " << vv << "[" << hi_i
        << " : i32] : vector<4xi32>\n"
        << "                  %hz64p" << q << " = spirv.IEqual %hi64p" << q << ", %c0 : i32\n"
        << "                  %lb64p" << q << " = spirv.ISub %lo64p" << q << ", %bb : i32\n"
        << "                  %ef64p" << q << " = spirv.Select %hz64p" << q << ", %lb64p" << q
        << ", %c512 : i1, i32\n"
        << "                  spirv.Store \"Function\" %v_b" << q << ", %ef64p" << q << " : i32\n";
  }
  emit_packed_phase_commit("p64v", 8);
  out << "                  %bn64p = spirv.IAdd %bs64p, %c1024 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn64p : i32\n"
      << "                  spirv.Branch ^p64v_h\n"
      << "                ^p64v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Store \"Function\" %v_it, %t_v1k : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^p64s_h\n"
      << "                ^p64s_h:\n"
      << "                  %bs64ps = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %sc64p = spirv.ULessThan %bs64ps, %t_end : i32\n"
      << "                  spirv.BranchConditional %sc64p, ^p64s_b, ^p64s_e\n"
      << "                ^p64s_b:\n"
      << "                  %ei64p = spirv.IAdd %bs64ps, %tid : i32\n"
      << "                  %ek64p = spirv.ULessThan %ei64p, %t_end : i32\n"
      << "                  spirv.Store \"Function\" %v_b0, %c512 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ek64p, ^p64l, ^p64le\n"
      << "                  ^p64l:\n"
      << "                    %ep64p = spirv.AccessChain %b1_v2i[%c0, %ei64p] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                    %ev64p = spirv.Load \"StorageBuffer\" %ep64p : vector<2xi32>\n"
      << "                    %lop = spirv.CompositeExtract %ev64p[0 : i32] : vector<2xi32>\n"
      << "                    %hip = spirv.CompositeExtract %ev64p[1 : i32] : vector<2xi32>\n"
      << "                    %hzp = spirv.IEqual %hip, %c0 : i32\n"
      << "                    %lb64ps = spirv.ISub %lop, %bb : i32\n"
      << "                    %ef64ps = spirv.Select %hzp, %lb64ps, %c512 : i1, i32\n"
      << "                    spirv.Store \"Function\" %v_b0, %ef64ps : i32\n"
      << "                    spirv.Branch ^p64le\n"
      << "                  ^p64le:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n";
  emit_packed_phase_commit("p64s", 1);
  out << "                  %bn64ps = spirv.IAdd %bs64ps, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn64ps : i32\n"
      << "                  spirv.Branch ^p64s_h\n"
      << "                ^p64s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^pk_bcd\n"
      << "              ^pk_bcd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^pk_ad\n"
      << "            ^pk_ad:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Reduce packed-u16 pairs across p_nbanks (16 or 8) into 32-bit even & odd sums!
      << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^prd_h\n"
      << "            ^prd_h:\n"
      << "              %pb = spirv.Load \"Function\" %v_it : i32\n"
      << "              %pbl = spirv.ULessThan %pb, %p_npairs : i32\n"
      << "              spirv.BranchConditional %pbl, ^prd_b, ^prd_e\n"
      << "            ^prd_b:\n"
      << "              %pr = spirv.IAdd %pb, %tid : i32\n"
      << "              %lbe = spirv.ShiftLeftLogical %pr, %c1 : i32, i32\n"
      << "              %lbo = spirv.IAdd %lbe, %c1 : i32\n"
      << "              %eok = spirv.ULessThan %lbe, %p_cur : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eok, ^prg, ^pre\n"
      << "              ^prg:\n"
      << "                %pbase = spirv.ShiftLeftLogical %pr, %p_bsh : i32, i32\n"
      << "                spirv.Store \"Function\" %v_al, %c0 : i32\n"
      << "                spirv.Store \"Function\" %v_ah, %c0 : i32\n"
      << "                spirv.Store \"Function\" %v_rk, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^prk_h\n"
      << "                ^prk_h:\n"
      << "                  %pk = spirv.Load \"Function\" %v_rk : i32\n"
      << "                  %pkl = spirv.ULessThan %pk, %p_nbanks : i32\n"
      << "                  spirv.BranchConditional %pkl, ^prk_b, ^prk_e\n"
      << "                ^prk_b:\n"
      << "                  %pkx = spirv.BitwiseXor %pk, %tid : i32\n"
      << "                  %pkb = spirv.BitwiseAnd %pkx, %p_bmsk : i32\n"
      << "                  %psl = spirv.BitwiseOr %pbase, %pkb : i32\n"
      << "                  %php = spirv.AccessChain %shHist[%psl] : " << wg2048 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "                  %pw = spirv.Load \"Workgroup\" %php : i32\n"
      << "                  %plo = spirv.BitwiseAnd %pw, %c_ffff : i32\n"
      << "                  %phi = spirv.ShiftRightLogical %pw, %c16 : i32, i32\n"
      << "                  %oal = spirv.Load \"Function\" %v_al : i32\n"
      << "                  %oah = spirv.Load \"Function\" %v_ah : i32\n"
      << "                  %nal = spirv.IAdd %oal, %plo : i32\n"
      << "                  %nah = spirv.IAdd %oah, %phi : i32\n"
      << "                  spirv.Store \"Function\" %v_al, %nal : i32\n"
      << "                  spirv.Store \"Function\" %v_ah, %nah : i32\n"
      << "                  %pkn = spirv.IAdd %pk, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_rk, %pkn : i32\n"
      << "                  spirv.Branch ^prk_h\n"
      << "                ^prk_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %se = spirv.Load \"Function\" %v_al : i32\n"
      << "                %so = spirv.Load \"Function\" %v_ah : i32\n"
      << "                %gbe = spirv.IAdd %bb, %lbe : i32\n";
  emit_store_unweighted_bin("pke", "%gbe", "%se");
  out << "                %ook = spirv.ULessThan %lbo, %p_cur : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %ook, ^pro, ^proe\n"
      << "                ^pro:\n"
      << "                  %gbo = spirv.IAdd %bb, %lbo : i32\n";
  emit_store_unweighted_bin("pko", "%gbo", "%so");
  out << "                  spirv.Branch ^proe\n"
      << "                ^proe:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^pre\n"
      << "              ^pre:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %pbn = spirv.IAdd %pb, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_it, %pbn : i32\n"
      << "              spirv.Branch ^prd_h\n"
      << "            ^prd_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %pbb_n = spirv.IAdd %bb, %p_stripe : i32\n"
      << "            spirv.Store \"Function\" %v_bb, %pbb_n : i32\n"
      << "            spirv.Branch ^pbs_h\n"
      << "          ^pbs_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eng_uwd\n"
      // =======================================================================
      // Engine 3: 512-Bin 4-Bank Ballot Fallback (huge single-WG t_len >= 500K/1M,
      //           with coalesced i64 v4i loads & zero redundant bounds checks!)
      // =======================================================================
      << "        ^eng_bal:\n"
      << "          spirv.Store \"Function\" %v_bb, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^bs_h\n"
      << "          ^bs_h:\n"
      << "            %bb = spirv.Load \"Function\" %v_bb : i32\n"
      << "            %bb_lt = spirv.ULessThan %bb, %n_bins : i32\n"
      << "            spirv.BranchConditional %bb_lt, ^bs_b, ^bs_e\n"
      << "          ^bs_b:\n"
      << "            %rem_b = spirv.ISub %n_bins, %bb : i32\n"
      << "            %rb_lt = spirv.ULessThan %rem_b, %c512 : i32\n"
      << "            %cur_b = spirv.Select %rb_lt, %rem_b, %c512 : i1, i32\n";
  emit_zero_lds("b");
  auto emit_hc_dt = [&](const std::string& t, int dm) {
    out << "            spirv.Store \"Function\" %v_it, %t_start : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^hcv_h_" << t << "\n"
        << "            ^hcv_h_" << t << ":\n"
        << "              %bs_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %vc_" << t << " = spirv.ULessThan %bs_" << t << ", %t_vend : i32\n"
        << "              spirv.BranchConditional %vc_" << t << ", ^hcv_b_" << t << ", ^hcv_e_" << t
        << "\n"
        << "            ^hcv_b_" << t << ":\n"
        << "              %b4_" << t << " = spirv.ShiftRightLogical %bs_" << t
        << ", %c2 : i32, i32\n"
        << "              %vi_" << t << " = spirv.IAdd %b4_" << t << ", %tid : i32\n";
    b211::emit_load4_f32_dt(out, t + "v", dm, "%b1_v4f", "%b1_v2i", "%vi_" + t, "%f0_" + t,
                            "%f1_" + t, "%f2_" + t, "%f3_" + t);
    for (int q = 0; q < 4; ++q) {
      const std::string qt = t + "_q" + std::to_string(q);
      emit_histc_map(qt, "%f" + std::to_string(q) + "_" + t, "%hc_spok", "%cur_b", "%ok_" + qt,
                     "%lb_" + qt);
      b211::emit_warp_ballot_hist_add(out, qt, wg2048, "%shHist", "%bank_b", "%ok_" + qt,
                                      "%lb_" + qt, false);
    }
    out << "              %bn_" << t << " = spirv.IAdd %bs_" << t << ", %c512 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bn_" << t << " : i32\n"
        << "              spirv.Branch ^hcv_h_" << t << "\n"
        << "            ^hcv_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Store \"Function\" %v_it, %t_vend : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^hcs_h_" << t << "\n"
        << "            ^hcs_h_" << t << ":\n"
        << "              %bss_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %sc_" << t << " = spirv.ULessThan %bss_" << t << ", %t_end : i32\n"
        << "              spirv.BranchConditional %sc_" << t << ", ^hcs_b_" << t << ", ^hcs_e_" << t
        << "\n"
        << "            ^hcs_b_" << t << ":\n"
        << "              %ei_" << t << " = spirv.IAdd %bss_" << t << ", %tid : i32\n"
        << "              %ek_" << t << " = spirv.ULessThan %ei_" << t << ", %t_end : i32\n"
        << "              spirv.Store \"Function\" %v_ok, %false_b : i1\n"
        << "              spirv.Store \"Function\" %v_bin, %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ek_" << t << ", ^hcl_" << t << ", ^hcle_" << t
        << "\n"
        << "              ^hcl_" << t << ":\n";
    b211::emit_load_f32_dt(out, t + "s", dm, "%b1_f32", "%b1_i16", "%ei_" + t, "%sv_" + t);
    emit_histc_map(t + "s", "%sv_" + t, "%ek_" + t, "%cur_b", "%sok_" + t, "%slb_" + t);
    out << "                spirv.Store \"Function\" %v_ok, %sok_" << t << " : i1\n"
        << "                spirv.Store \"Function\" %v_bin, %slb_" << t << " : i32\n"
        << "                spirv.Branch ^hcle_" << t << "\n"
        << "              ^hcle_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %fok_" << t << " = spirv.Load \"Function\" %v_ok : i1\n"
        << "              %flb_" << t << " = spirv.Load \"Function\" %v_bin : i32\n";
    b211::emit_warp_ballot_hist_add(out, t + "s", wg2048, "%shHist", "%bank_b", "%fok_" + t,
                                    "%flb_" + t, false);
    out << "              %bns_" << t << " = spirv.IAdd %bss_" << t << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bns_" << t << " : i32\n"
        << "              spirv.Branch ^hcs_h_" << t << "\n"
        << "            ^hcs_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_hc, ^do_hc, ^do_bc\n"
      << "            ^do_hc:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %hc_spok, ^hc_run, ^hc_dn\n"
      << "              ^hc_run:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_f32, ^hc_f, ^hc_h\n"
      << "                ^hc_f:\n";
  emit_hc_dt("hcf", 0);
  out << "                  spirv.Branch ^hc_dtd\n"
      << "                ^hc_h:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_bf, ^hc_b, ^hc_16\n"
      << "                  ^hc_b:\n";
  emit_hc_dt("hcb", 1);
  out << "                    spirv.Branch ^hc_hd\n"
      << "                  ^hc_16:\n";
  emit_hc_dt("hch", 2);
  out << "                    spirv.Branch ^hc_hd\n"
      << "                  ^hc_hd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^hc_dtd\n"
      << "                ^hc_dtd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^hc_dn\n"
      << "              ^hc_dn:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^acc_dn\n"
      << "            ^do_bc:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %in_i32, ^bcu_32, ^bcu_64\n"
      << "              ^bcu_32:\n"
      << "                spirv.Store \"Function\" %v_it, %t_start : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^b32v_h\n"
      << "                ^b32v_h:\n"
      << "                  %bs32v = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %vc32 = spirv.ULessThan %bs32v, %t_vend : i32\n"
      << "                  spirv.BranchConditional %vc32, ^b32v_b, ^b32v_e\n"
      << "                ^b32v_b:\n"
      << "                  %b4 = spirv.ShiftRightLogical %bs32v, %c2 : i32, i32\n"
      << "                  %vi = spirv.IAdd %b4, %tid : i32\n"
      << "                  %vp = spirv.AccessChain %b1_v4i[%c0, %vi] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vv = spirv.Load \"StorageBuffer\" %vp : vector<4xi32>\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qt = "b32q" + std::to_string(q);
    out << "                  %x_" << qt << " = spirv.CompositeExtract %vv[" << q
        << " : i32] : vector<4xi32>\n"
        << "                  %lb_" << qt << " = spirv.ISub %x_" << qt << ", %bb : i32\n"
        << "                  %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %cur_b : i32\n";
    b211::emit_warp_ballot_hist_add(out, qt, wg2048, "%shHist", "%bank_b", "%ok_" + qt,
                                    "%lb_" + qt, false);
  }
  out << "                  %bn32v = spirv.IAdd %bs32v, %c512 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn32v : i32\n"
      << "                  spirv.Branch ^b32v_h\n"
      << "                ^b32v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Store \"Function\" %v_it, %t_vend : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^b32s_h\n"
      << "                ^b32s_h:\n"
      << "                  %bs32s = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %sc32 = spirv.ULessThan %bs32s, %t_end : i32\n"
      << "                  spirv.BranchConditional %sc32, ^b32s_b, ^b32s_e\n"
      << "                ^b32s_b:\n"
      << "                  %ei32 = spirv.IAdd %bs32s, %tid : i32\n"
      << "                  %ek32 = spirv.ULessThan %ei32, %t_end : i32\n"
      << "                  spirv.Store \"Function\" %v_ok, %false_b : i1\n"
      << "                  spirv.Store \"Function\" %v_bin, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ek32, ^b32l, ^b32le\n"
      << "                  ^b32l:\n"
      << "                    %ep32 = spirv.AccessChain %b1_i32[%c0, %ei32] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %ev32 = spirv.Load \"StorageBuffer\" %ep32 : i32\n"
      << "                    %lb32 = spirv.ISub %ev32, %bb : i32\n"
      << "                    %ok32 = spirv.ULessThan %lb32, %cur_b : i32\n"
      << "                    spirv.Store \"Function\" %v_ok, %ok32 : i1\n"
      << "                    spirv.Store \"Function\" %v_bin, %lb32 : i32\n"
      << "                    spirv.Branch ^b32le\n"
      << "                  ^b32le:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %fok32 = spirv.Load \"Function\" %v_ok : i1\n"
      << "                  %flb32 = spirv.Load \"Function\" %v_bin : i32\n";
  b211::emit_warp_ballot_hist_add(out, "b32s", wg2048, "%shHist", "%bank_b", "%fok32", "%flb32", false);
  out << "                  %bn32s = spirv.IAdd %bs32s, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn32s : i32\n"
      << "                  spirv.Branch ^b32s_h\n"
      << "                ^b32s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bcu_d\n"
      << "              ^bcu_64:\n"
      << "                spirv.Store \"Function\" %v_it, %t_start : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^b64v_h\n"
      << "                ^b64v_h:\n"
      << "                  %bs64v = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %vc64 = spirv.ULessThan %bs64v, %t_vend : i32\n"
      << "                  spirv.BranchConditional %vc64, ^b64v_b, ^b64v_e\n"
      << "                ^b64v_b:\n"
      << "                  %b2 = spirv.ShiftRightLogical %bs64v, %c1 : i32, i32\n"
      << "                  %vi0 = spirv.IAdd %b2, %tid : i32\n"
      << "                  %vi1 = spirv.IAdd %vi0, %c128 : i32\n"
      << "                  %vp0 = spirv.AccessChain %b1_v4i[%c0, %vi0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vp1 = spirv.AccessChain %b1_v4i[%c0, %vi1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vv0 = spirv.Load \"StorageBuffer\" %vp0 : vector<4xi32>\n"
      << "                  %vv1 = spirv.Load \"StorageBuffer\" %vp1 : vector<4xi32>\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qt = "b64q" + std::to_string(q);
    const char* vv = (q < 2) ? "%vv0" : "%vv1";
    const int lo_i = (q & 1) * 2;
    const int hi_i = lo_i + 1;
    out << "                  %lo_" << qt << " = spirv.CompositeExtract " << vv << "[" << lo_i
        << " : i32] : vector<4xi32>\n"
        << "                  %hi_" << qt << " = spirv.CompositeExtract " << vv << "[" << hi_i
        << " : i32] : vector<4xi32>\n"
        << "                  %hz_" << qt << " = spirv.IEqual %hi_" << qt << ", %c0 : i32\n"
        << "                  %lb_" << qt << " = spirv.ISub %lo_" << qt << ", %bb : i32\n"
        << "                  %ok1_" << qt << " = spirv.ULessThan %lb_" << qt << ", %cur_b : i32\n"
        << "                  %ok_" << qt << " = spirv.LogicalAnd %hz_" << qt << ", %ok1_" << qt
        << " : i1\n";
    b211::emit_warp_ballot_hist_add(out, qt, wg2048, "%shHist", "%bank_b", "%ok_" + qt,
                                    "%lb_" + qt, false);
  }
  out << "                  %bn64v = spirv.IAdd %bs64v, %c512 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn64v : i32\n"
      << "                  spirv.Branch ^b64v_h\n"
      << "                ^b64v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Store \"Function\" %v_it, %t_vend : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^b64s_h\n"
      << "                ^b64s_h:\n"
      << "                  %bs64s = spirv.Load \"Function\" %v_it : i32\n"
      << "                  %sc64 = spirv.ULessThan %bs64s, %t_end : i32\n"
      << "                  spirv.BranchConditional %sc64, ^b64s_b, ^b64s_e\n"
      << "                ^b64s_b:\n"
      << "                  %ei64 = spirv.IAdd %bs64s, %tid : i32\n"
      << "                  %ek64 = spirv.ULessThan %ei64, %t_end : i32\n"
      << "                  spirv.Store \"Function\" %v_ok, %false_b : i1\n"
      << "                  spirv.Store \"Function\" %v_bin, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ek64, ^b64l, ^b64le\n"
      << "                  ^b64l:\n"
      << "                    %ep64 = spirv.AccessChain %b1_v2i[%c0, %ei64] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                    %ev64 = spirv.Load \"StorageBuffer\" %ep64 : vector<2xi32>\n"
      << "                    %lo = spirv.CompositeExtract %ev64[0 : i32] : vector<2xi32>\n"
      << "                    %hi = spirv.CompositeExtract %ev64[1 : i32] : vector<2xi32>\n"
      << "                    %hz = spirv.IEqual %hi, %c0 : i32\n"
      << "                    %lb64 = spirv.ISub %lo, %bb : i32\n"
      << "                    %ok164 = spirv.ULessThan %lb64, %cur_b : i32\n"
      << "                    %ok64 = spirv.LogicalAnd %hz, %ok164 : i1\n"
      << "                    spirv.Store \"Function\" %v_ok, %ok64 : i1\n"
      << "                    spirv.Store \"Function\" %v_bin, %lb64 : i32\n"
      << "                    spirv.Branch ^b64le\n"
      << "                  ^b64le:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %fok64 = spirv.Load \"Function\" %v_ok : i1\n"
      << "                  %flb64 = spirv.Load \"Function\" %v_bin : i32\n";
  b211::emit_warp_ballot_hist_add(out, "b64s", wg2048, "%shHist", "%bank_b", "%fok64", "%flb64", false);
  out << "                  %bn64s = spirv.IAdd %bs64s, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_it, %bn64s : i32\n"
      << "                  spirv.Branch ^b64s_h\n"
      << "                ^b64s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bcu_d\n"
      << "              ^bcu_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^acc_dn\n"
      << "            ^acc_dn:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qt = "r" + std::to_string(q);
    out << "            %qo_" << qt << " = spirv.Constant " << (q * 128) << " : i32\n"
        << "            %lb_" << qt << " = spirv.IAdd %tid, %qo_" << qt << " : i32\n"
        << "            %ok_" << qt << " = spirv.ULessThan %lb_" << qt << ", %cur_b : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok_" << qt << ", ^rg_" << qt << ", ^re_" << qt
        << "\n"
        << "            ^rg_" << qt << ":\n"
        << "              %gb_" << qt << " = spirv.IAdd %bb, %lb_" << qt << " : i32\n"
        << "              %s1_" << qt << " = spirv.IAdd %lb_" << qt << ", %c512 : i32\n"
        << "              %s2_" << qt << " = spirv.IAdd %lb_" << qt << ", %c1024 : i32\n"
        << "              %s3_" << qt << " = spirv.IAdd %lb_" << qt << ", %c1536 : i32\n"
        << "              %p0_" << qt << " = spirv.AccessChain %shHist[%lb_" << qt << "] : " << wg2048
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              %p1_" << qt << " = spirv.AccessChain %shHist[%s1_" << qt << "] : " << wg2048
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              %p2_" << qt << " = spirv.AccessChain %shHist[%s2_" << qt << "] : " << wg2048
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              %p3_" << qt << " = spirv.AccessChain %shHist[%s3_" << qt << "] : " << wg2048
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              %v0_" << qt << " = spirv.Load \"Workgroup\" %p0_" << qt << " : i32\n"
        << "              %v1_" << qt << " = spirv.Load \"Workgroup\" %p1_" << qt << " : i32\n"
        << "              %v2r_" << qt << " = spirv.Load \"Workgroup\" %p2_" << qt << " : i32\n"
        << "              %v3r_" << qt << " = spirv.Load \"Workgroup\" %p3_" << qt << " : i32\n"
        << "              %v2_" << qt << " = spirv.Select %is_sg64, %c0, %v2r_" << qt
        << " : i1, i32\n"
        << "              %v3_" << qt << " = spirv.Select %is_sg64, %c0, %v3r_" << qt
        << " : i1, i32\n"
        << "              %ia_" << qt << " = spirv.IAdd %v0_" << qt << ", %v1_" << qt << " : i32\n"
        << "              %ib_" << qt << " = spirv.IAdd %v2_" << qt << ", %v3_" << qt << " : i32\n"
        << "              %is_" << qt << " = spirv.IAdd %ia_" << qt << ", %ib_" << qt << " : i32\n";
    emit_store_unweighted_bin("bl" + qt, "%gb_" + qt, "%is_" + qt);
    out << "              spirv.Branch ^re_" << qt << "\n"
        << "            ^re_" << qt << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %bb_n = spirv.IAdd %bb, %c512 : i32\n"
      << "            spirv.Store \"Function\" %v_bb, %bb_n : i32\n"
      << "            spirv.Branch ^bs_h\n"
      << "          ^bs_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eng_uwd\n"
      << "        ^eng_uwd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^eng_done\n"
      << "      ^eng_done:\n"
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
      << "@__builtin_var_SubgroupSize__, @shHist, "
      << "@arg0_f32, @arg0_i16, @arg0_v2i, "
      << "@arg1_f32, @arg1_i16, @arg1_v2i, @arg1_v4f, @arg1_v4i, @arg2_f32";
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 6: metaflux_general_kth_radix_lds
//   9 params = 3 SSBO + 6 PushConstant (24 B), 4,096 B LDS (4 warp banks x 256 bins),
//   LocalSize = 128, 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32+Wave64 portable!
//   4-pass 8-bit Radix Select + exact tie-rank index resolution for arbitrary N!
// =============================================================================
std::string build_b211_kth_radix_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wg1024 = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformBallot, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shHist : " << wg1024 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b211::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b211::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 3U; i < 9U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pm = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pv = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_act = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_wtmp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_dg = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_fn = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_early = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_seen = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_iter = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_fnd = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_key = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nan = spirv.Variable : !spirv.ptr<i1, Function>\n"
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
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c513 = spirv.Constant 513 : i32\n"
      << "    %c768 = spirv.Constant 768 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_inf = spirv.Constant 2139095040 : i32\n"
      << "    %c_qnan = spirv.Constant 2143289344 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %true_b = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shHist = spirv.mlir.addressof @shHist : " << wg1024 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
      << "    %lane_gt0 = spirv.UGreaterThan %lane, %c0 : i32\n"
      << "    %lane_m1r = spirv.ISub %lane, %c1 : i32\n"
      << "    %lane_m1 = spirv.Select %lane_gt0, %lane_m1r, %c0 : i1, i32\n"
      << "    %is_last_l = spirv.IEqual %lane, %sg_msk : i32\n"
      << "    %is_lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %is_tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %bank_b = spirv.ShiftLeftLogical %warp, %c8 : i32, i32\n"
      // Wave32 + Wave64 lt-lane bitmasks for O(1) ballot prefix count
      << "    %l_lt32 = spirv.ULessThan %lane, %c32 : i32\n"
      << "    %shl0 = spirv.ShiftLeftLogical %c1, %lane : i32, i32\n"
      << "    %m0r = spirv.ISub %shl0, %c1 : i32\n"
      << "    %lt_m0 = spirv.Select %l_lt32, %m0r, %c_m1 : i1, i32\n"
      << "    %lm32 = spirv.ISub %lane, %c32 : i32\n"
      << "    %shl1 = spirv.ShiftLeftLogical %c1, %lm32 : i32, i32\n"
      << "    %m1r = spirv.ISub %shl1, %c1 : i32\n"
      << "    %lt_m1 = spirv.Select %l_lt32, %c0, %m1r : i1, i32\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b211::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1 : " << b211::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b211::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b211::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b211::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b211::kSbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b211::kSbV4I32 << "\n";
  const char* const s_names[6] = {"total_rows", "flags", "N", "K", "inner", "src_os_arg"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (3U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Scalar load of ordered 32-bit key (+ isnan flag) for runtime dt (0=f32, 1=bf16, 2=f16, 3=i32).
  auto emit_load_key_rt = [&](const std::string& tag, const std::string& pos_ssa,
                              const std::string& out_k, const std::string& out_nan) {
    out << "            spirv.Store \"Function\" %v_nan, %false_b : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_i32, ^lki_" << tag << ", ^lkf_" << tag << "\n"
        << "            ^lki_" << tag << ":\n"
        << "              %pi_" << tag << " = spirv.AccessChain %b2_i32[%c0, " << pos_ssa
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %vi_" << tag << " = spirv.Load \"StorageBuffer\" %pi_" << tag << " : i32\n"
        << "              %ki0_" << tag << " = spirv.BitwiseXor %vi_" << tag << ", %c_sign : i32\n"
        << "              %kii_" << tag << " = spirv.BitwiseXor %ki0_" << tag << ", %c_m1 : i32\n"
        << "              %kif_" << tag << " = spirv.Select %largest, %kii_" << tag << ", %ki0_"
        << tag << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_key, %kif_" << tag << " : i32\n"
        << "              spirv.Branch ^lkd_" << tag << "\n"
        << "            ^lkf_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^lk32_" << tag << ", ^lk16_" << tag
        << "\n"
        << "              ^lk32_" << tag << ":\n";
    b211::emit_load_f32_dt(out, tag + "f", 0, "%b2_f32", "%b2_i16", pos_ssa, "%vf32_" + tag);
    b211::emit_f32_to_ord_key(out, tag + "f", "%vf32_" + tag, "%kf32_" + tag, "%nf32_" + tag);
    out << "                spirv.Store \"Function\" %v_key, %kf32_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_nan, %nf32_" << tag << " : i1\n"
        << "                spirv.Branch ^lkfd_" << tag << "\n"
        << "              ^lk16_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_bf, ^lkbf_" << tag << ", ^lkfp16_" << tag
        << "\n"
        << "                ^lkbf_" << tag << ":\n";
    b211::emit_load_f32_dt(out, tag + "b", 1, "%b2_f32", "%b2_i16", pos_ssa, "%vbf_" + tag);
    b211::emit_f32_to_ord_key(out, tag + "b", "%vbf_" + tag, "%kbf_" + tag, "%nbf_" + tag);
    out << "                  spirv.Store \"Function\" %v_key, %kbf_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_nan, %nbf_" << tag << " : i1\n"
        << "                  spirv.Branch ^lk16d_" << tag << "\n"
        << "                ^lkfp16_" << tag << ":\n";
    b211::emit_load_f32_dt(out, tag + "h", 2, "%b2_f32", "%b2_i16", pos_ssa, "%vh_" + tag);
    b211::emit_f32_to_ord_key(out, tag + "h", "%vh_" + tag, "%kh_" + tag, "%nh_" + tag);
    out << "                  spirv.Store \"Function\" %v_key, %kh_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_nan, %nh_" << tag << " : i1\n"
        << "                  spirv.Branch ^lk16d_" << tag << "\n"
        << "                ^lk16d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^lkfd_" << tag << "\n"
        << "              ^lkfd_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^lkd_" << tag << "\n"
        << "            ^lkd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_k << " = spirv.Load \"Function\" %v_key : i32\n";
    if (!out_nan.empty()) {
      out << "            " << out_nan << " = spirv.Load \"Function\" %v_nan : i1\n";
    }
  };

  // Emit raw output write by thread 0 for winning index win_idx_ssa!
  auto emit_write_result = [&](const std::string& tag, const std::string& win_idx) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_tid0, ^wr_" << tag << ", ^wre_" << tag << "\n"
        << "          ^wr_" << tag << ":\n"
        << "            %wi_in_" << tag << " = spirv.IMul " << win_idx << ", %inner : i32\n"
        << "            %src_p_" << tag << " = spirv.IAdd %sbase, %wi_in_" << tag << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_32b, ^w32_" << tag << ", ^w16_" << tag << "\n"
        << "            ^w32_" << tag << ":\n"
        << "              %sp32_" << tag << " = spirv.AccessChain %b2_i32[%c0, %src_p_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %dp32_" << tag << " = spirv.AccessChain %b0_i32[%c0, %wid] : "
        << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %rv32_" << tag << " = spirv.Load \"StorageBuffer\" %sp32_" << tag
        << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %dp32_" << tag << ", %rv32_" << tag
        << " : i32\n"
        << "              spirv.Branch ^wvd_" << tag << "\n"
        << "            ^w16_" << tag << ":\n"
        << "              %sp16_" << tag << " = spirv.AccessChain %b2_i16[%c0, %src_p_" << tag
        << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %dp16_" << tag << " = spirv.AccessChain %b0_i16[%c0, %wid] : "
        << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %rv16_" << tag << " = spirv.Load \"StorageBuffer\" %sp16_" << tag
        << " : i16\n"
        << "              spirv.Store \"StorageBuffer\" %dp16_" << tag << ", %rv16_" << tag
        << " : i16\n"
        << "              spirv.Branch ^wvd_" << tag << "\n"
        << "            ^wvd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %write_idx, ^wi_" << tag << ", ^wie_" << tag
        << "\n"
        << "            ^wi_" << tag << ":\n"
        << "              %iv_" << tag << " = spirv.CompositeConstruct " << win_idx
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "              %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %wid] : "
        << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
        << " : vector<2xi32>\n"
        << "              spirv.Branch ^wie_" << tag << "\n"
        << "            ^wie_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^wre_" << tag << "\n"
        << "          ^wre_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Emit 512-elem vectorized radix histogram pass for hoisted dt_mode (0=f32,1=bf16,2=f16,3=i32)
  auto emit_radix_vec_dt = [&](const std::string& t, int dm) {
    out << "            spirv.Store \"Function\" %v_it, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^rv_h_" << t << "\n"
        << "            ^rv_h_" << t << ":\n"
        << "              %bs_" << t << " = spirv.Load \"Function\" %v_it : i32\n"
        << "              %vc_" << t << " = spirv.ULessThan %bs_" << t << ", %vec_end : i32\n"
        << "              spirv.BranchConditional %vc_" << t << ", ^rv_b_" << t << ", ^rv_e_" << t
        << "\n"
        << "            ^rv_b_" << t << ":\n"
        << "              %b4_" << t << " = spirv.ShiftRightLogical %bs_" << t << ", %c2 : i32, i32\n"
        << "              %vi0_" << t << " = spirv.IAdd %sbase4, %b4_" << t << " : i32\n"
        << "              %vi_" << t << " = spirv.IAdd %vi0_" << t << ", %tid : i32\n";
    if (dm == 3) {
      out << "              %vp_" << t << " = spirv.AccessChain %b2_v4i[%c0, %vi_" << t
          << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "              %vv_" << t << " = spirv.Load \"StorageBuffer\" %vp_" << t
          << " : vector<4xi32>\n";
      for (int q = 0; q < 4; ++q) {
        const std::string qt = t + "_q" + std::to_string(q);
        out << "              %x_" << qt << " = spirv.CompositeExtract %vv_" << t << "[" << q
            << " : i32] : vector<4xi32>\n"
            << "              %k0_" << qt << " = spirv.BitwiseXor %x_" << qt << ", %c_sign : i32\n"
            << "              %ki_" << qt << " = spirv.BitwiseXor %k0_" << qt << ", %c_m1 : i32\n"
            << "              %k_" << qt << " = spirv.Select %largest, %ki_" << qt << ", %k0_" << qt
            << " : i1, i32\n";
      }
    } else {
      b211::emit_load4_f32_dt(out, t + "v", dm, "%b2_v4f", "%b2_v2i", "%vi_" + t, "%f0_" + t,
                              "%f1_" + t, "%f2_" + t, "%f3_" + t);
      for (int q = 0; q < 4; ++q) {
        const std::string qt = t + "_q" + std::to_string(q);
        b211::emit_f32_to_ord_key(out, qt, "%f" + std::to_string(q) + "_" + t, "%k_" + qt);
      }
    }
    for (int q = 0; q < 4; ++q) {
      const std::string qt = t + "_q" + std::to_string(q);
      out << "              %mk_" << qt << " = spirv.BitwiseAnd %k_" << qt << ", %pm : i32\n"
          << "              %ok_" << qt << " = spirv.IEqual %mk_" << qt << ", %pv : i32\n"
          << "              %ks_" << qt << " = spirv.ShiftRightLogical %k_" << qt
          << ", %shift : i32, i32\n"
          << "              %dg_" << qt << " = spirv.BitwiseAnd %ks_" << qt << ", %c_ff : i32\n";
      b211::emit_warp_ballot_hist_add(out, qt, wg1024, "%shHist", "%bank_b", "%ok_" + qt,
                                      "%dg_" + qt, false);
    }
    out << "              %bn_" << t << " = spirv.IAdd %bs_" << t << ", %c512 : i32\n"
        << "              spirv.Store \"Function\" %v_it, %bn_" << t << " : i32\n"
        << "              spirv.Branch ^rv_h_" << t << "\n"
        << "            ^rv_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %wg_ok = spirv.ULessThan %wid, %total_rows : i32\n"
      << "    %n_gt0 = spirv.UGreaterThan %N, %c0 : i32\n"
      << "    %run_ok = spirv.LogicalAnd %wg_ok, %n_gt0 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %run_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "      %dt_32b = spirv.LogicalOr %dt_f32, %dt_i32 : i1\n"
      << "      %lg_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "      %lg_b = spirv.BitwiseAnd %lg_sh, %c1 : i32\n"
      << "      %lg_raw = spirv.INotEqual %lg_b, %c0 : i32\n"
      << "      %mm_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %mm_b = spirv.BitwiseAnd %mm_sh, %c1 : i32\n"
      << "      %med_mode = spirv.INotEqual %mm_b, %c0 : i32\n"
      << "      %in_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %in_b = spirv.BitwiseAnd %in_sh, %c1 : i32\n"
      << "      %ign_nan = spirv.INotEqual %in_b, %c0 : i32\n"
      << "      %si_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %si_b = spirv.BitwiseAnd %si_sh, %c1 : i32\n"
      << "      %write_idx = spirv.IEqual %si_b, %c0 : i32\n"
      // Median always uses smallest-first ordering (largest=false)
      << "      %not_med = spirv.LogicalNot %med_mode : i1\n"
      << "      %largest = spirv.LogicalAnd %lg_raw, %not_med : i1\n"
      << "      %in_z = spirv.IEqual %inner, %c0 : i32\n"
      << "      %in_s = spirv.Select %in_z, %c1, %inner : i1, i32\n"
      << "      %out_i = spirv.UDiv %wid, %in_s : i32\n"
      << "      %in_i = spirv.UMod %wid, %in_s : i32\n"
      << "      %sos_def = spirv.IMul %N, %in_s : i32\n"
      << "      %sos_nz = spirv.INotEqual %src_os_arg, %c0 : i32\n"
      << "      %src_os = spirv.Select %sos_nz, %src_os_arg, %sos_def : i1, i32\n"
      << "      %sb0 = spirv.IMul %out_i, %src_os : i32\n"
      << "      %sbase = spirv.IAdd %sb0, %in_i : i32\n"
      << "      %sbase4 = spirv.ShiftRightLogical %sbase, %c2 : i32, i32\n"
      << "      %in_eq1 = spirv.IEqual %inner, %c1 : i32\n"
      << "      %sb_al_b = spirv.BitwiseAnd %sbase, %c3 : i32\n"
      << "      %sb_al = spirv.IEqual %sb_al_b, %c0 : i32\n"
      << "      %vec_ok = spirv.LogicalAnd %in_eq1, %sb_al : i1\n"
      << "      %vc_raw = spirv.ShiftRightLogical %N, %c9 : i32, i32\n"
      << "      %vc_cnt = spirv.Select %vec_ok, %vc_raw, %c0 : i1, i32\n"
      << "      %vec_end = spirv.ShiftLeftLogical %vc_cnt, %c9 : i32, i32\n"
      // Default rem_rank (kthvalue: clamp K-1 in [0, N-1]; median int: (N-1)>>1)
      << "      %nm1 = spirv.ISub %N, %c1 : i32\n"
      << "      %k_gt0 = spirv.UGreaterThan %K, %c0 : i32\n"
      << "      %km1r = spirv.ISub %K, %c1 : i32\n"
      << "      %km1a = spirv.Select %k_gt0, %km1r, %c0 : i1, i32\n"
      << "      %km1l = spirv.ULessThan %km1a, %N : i32\n"
      << "      %km1 = spirv.Select %km1l, %km1a, %nm1 : i1, i32\n"
      << "      %med_rk = spirv.ShiftRightLogical %nm1, %c1 : i32, i32\n"
      << "      %init_rk = spirv.Select %med_mode, %med_rk, %km1 : i1, i32\n"
      << "      spirv.Store \"Function\" %v_rk, %init_rk : i32\n"
      << "      spirv.Store \"Function\" %v_early, %false_b : i1\n"
      // =======================================================================
      // Step 0: Median / NaNMedian pre-scan (only when med_mode && !dt_i32)
      // =======================================================================
      << "      %not_i32 = spirv.LogicalNot %dt_i32 : i1\n"
      << "      %do_pre = spirv.LogicalAnd %med_mode, %not_i32 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_pre, ^pre_go, ^pre_dn\n"
      << "      ^pre_go:\n"
      << "        spirv.Store \"Function\" %v_nc, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_fn, %c_m1 : i32\n"
      << "        spirv.Store \"Function\" %v_it, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^pn_h\n"
      << "        ^pn_h:\n"
      << "          %pj = spirv.Load \"Function\" %v_it : i32\n"
      << "          %pl = spirv.ULessThan %pj, %N : i32\n"
      << "          spirv.BranchConditional %pl, ^pn_b, ^pn_e\n"
      << "        ^pn_b:\n"
      << "          %pji = spirv.IMul %pj, %inner : i32\n"
      << "          %pso = spirv.IAdd %sbase, %pji : i32\n";
  emit_load_key_rt("pn", "%pso", "%pn_k", "%pn_nan");
  out << "          %pn_inc = spirv.Select %pn_nan, %c1, %c0 : i1, i32\n"
      << "          %pnc0 = spirv.Load \"Function\" %v_nc : i32\n"
      << "          %pnc1 = spirv.IAdd %pnc0, %pn_inc : i32\n"
      << "          spirv.Store \"Function\" %v_nc, %pnc1 : i32\n"
      << "          %pnf0 = spirv.Load \"Function\" %v_fn : i32\n"
      << "          %pnfc = spirv.Select %pn_nan, %pj, %c_m1 : i1, i32\n"
      << "          %pnfl = spirv.ULessThan %pnfc, %pnf0 : i32\n"
      << "          %pnf1 = spirv.Select %pnfl, %pnfc, %pnf0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_fn, %pnf1 : i32\n"
      << "          %pjn = spirv.IAdd %pj, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %pjn : i32\n"
      << "          spirv.Branch ^pn_h\n"
      << "        ^pn_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Wave32 + Wave64 subgroup reduce of (v_nc sum, v_fn umin)
      << "        %pnc_0 = spirv.Load \"Function\" %v_nc : i32\n"
      << "        %pnf_0 = spirv.Load \"Function\" %v_fn : i32\n";
  const char* const xm5[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int s = 0; s < 5; ++s) {
    const std::string c = std::to_string(s), n = std::to_string(s + 1);
    out << "        %pncp_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %pnc_" << c
        << ", " << xm5[s] << " : i32, i32\n"
        << "        %pnfp_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %pnf_" << c
        << ", " << xm5[s] << " : i32, i32\n"
        << "        %pnc_" << n << " = spirv.IAdd %pnc_" << c << ", %pncp_" << c << " : i32\n"
        << "        %pnflt_" << c << " = spirv.ULessThan %pnfp_" << c << ", %pnf_" << c << " : i32\n"
        << "        %pnf_" << n << " = spirv.Select %pnflt_" << c << ", %pnfp_" << c << ", %pnf_"
        << c << " : i1, i32\n";
  }
  out << "        spirv.Store \"Function\" %v_nc, %pnc_5 : i32\n"
      << "        spirv.Store \"Function\" %v_fn, %pnf_5 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_sg64, ^pn64, ^pn64d\n"
      << "        ^pn64:\n"
      << "          %pncp5 = spirv.GroupNonUniformShuffleXor <Subgroup> %pnc_5, %c32 : i32, i32\n"
      << "          %pnfp5 = spirv.GroupNonUniformShuffleXor <Subgroup> %pnf_5, %c32 : i32, i32\n"
      << "          %pnc6 = spirv.IAdd %pnc_5, %pncp5 : i32\n"
      << "          %pnfl5 = spirv.ULessThan %pnfp5, %pnf_5 : i32\n"
      << "          %pnf6 = spirv.Select %pnfl5, %pnfp5, %pnf_5 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_nc, %pnc6 : i32\n"
      << "          spirv.Store \"Function\" %v_fn, %pnf6 : i32\n"
      << "          spirv.Branch ^pn64d\n"
      << "        ^pn64d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %pnc_w = spirv.Load \"Function\" %v_nc : i32\n"
      << "        %pnf_w = spirv.Load \"Function\" %v_fn : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_lane0, ^pnw, ^pnwe\n"
      << "        ^pnw:\n"
      << "          %pnw4 = spirv.IAdd %warp, %c4 : i32\n"
      << "          %pnpc = spirv.AccessChain %shHist[%warp] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %pnpf = spirv.AccessChain %shHist[%pnw4] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          spirv.Store \"Workgroup\" %pnpc, %pnc_w : i32\n"
      << "          spirv.Store \"Workgroup\" %pnpf, %pnf_w : i32\n"
      << "          spirv.Branch ^pnwe\n"
      << "        ^pnwe:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "        %pcr_" << w << " = spirv.AccessChain %shHist[%c" << w << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "        %pcv_" << w << " = spirv.Load \"Workgroup\" %pcr_" << w << " : i32\n"
        << "        %pfr_" << w << " = spirv.AccessChain %shHist[%c" << (4 + w) << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "        %pfv_" << w << " = spirv.Load \"Workgroup\" %pfr_" << w << " : i32\n";
  }
  out << "        %pc2e = spirv.Select %is_sg64, %c0, %pcv_2 : i1, i32\n"
      << "        %pc3e = spirv.Select %is_sg64, %c0, %pcv_3 : i1, i32\n"
      << "        %pf2e = spirv.Select %is_sg64, %c_m1, %pfv_2 : i1, i32\n"
      << "        %pf3e = spirv.Select %is_sg64, %c_m1, %pfv_3 : i1, i32\n"
      << "        %pcs01 = spirv.IAdd %pcv_0, %pcv_1 : i32\n"
      << "        %pcs23 = spirv.IAdd %pc2e, %pc3e : i32\n"
      << "        %tot_nan = spirv.IAdd %pcs01, %pcs23 : i32\n"
      << "        %pfl01 = spirv.ULessThan %pfv_1, %pfv_0 : i32\n"
      << "        %pfm01 = spirv.Select %pfl01, %pfv_1, %pfv_0 : i1, i32\n"
      << "        %pfl23 = spirv.ULessThan %pf3e, %pf2e : i32\n"
      << "        %pfm23 = spirv.Select %pfl23, %pf3e, %pf2e : i1, i32\n"
      << "        %pfla = spirv.ULessThan %pfm23, %pfm01 : i32\n"
      << "        %min_nan = spirv.Select %pfla, %pfm23, %pfm01 : i1, i32\n"
      << "        %has_nan = spirv.UGreaterThan %tot_nan, %c0 : i32\n"
      << "        %all_nan = spirv.IEqual %tot_nan, %N : i32\n"
      << "        %not_ign = spirv.LogicalNot %ign_nan : i1\n"
      << "        %early0 = spirv.LogicalAnd %not_ign, %has_nan : i1\n"
      << "        %early1 = spirv.LogicalAnd %ign_nan, %all_nan : i1\n"
      << "        %do_early = spirv.LogicalOr %early0, %early1 : i1\n"
      << "        spirv.Store \"Function\" %v_early, %do_early : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_early, ^pe_wr, ^pe_rk\n"
      << "        ^pe_wr:\n";
  emit_write_result("nan", "%min_nan");
  out << "          spirv.Branch ^pe_d\n"
      << "        ^pe_rk:\n"
      << "          %vn0 = spirv.ISub %N, %tot_nan : i32\n"
      << "          %vn = spirv.Select %ign_nan, %vn0, %N : i1, i32\n"
      << "          %vnm1 = spirv.ISub %vn, %c1 : i32\n"
      << "          %nrk = spirv.ShiftRightLogical %vnm1, %c1 : i32, i32\n"
      << "          spirv.Store \"Function\" %v_rk, %nrk : i32\n"
      << "          spirv.Branch ^pe_d\n"
      << "        ^pe_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^pre_dn\n"
      << "      ^pre_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %early_done = spirv.Load \"Function\" %v_early : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %early_done, ^skip_rad, ^run_rad\n"
      << "      ^skip_rad:\n"
      << "        spirv.Branch ^rad_all_dn\n"
      // =======================================================================
      // Step 1: 4-Pass 8-bit Radix Select (shift = 24, 16, 8, 0) in 4 KB LDS!
      // =======================================================================
      << "      ^run_rad:\n"
      << "        spirv.Store \"Function\" %v_pm, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_pv, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_p, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^rp_h\n"
      << "        ^rp_h:\n"
      << "          %p = spirv.Load \"Function\" %v_p : i32\n"
      << "          %plt = spirv.ULessThan %p, %c4 : i32\n"
      << "          spirv.BranchConditional %plt, ^rp_b, ^rp_e\n"
      << "        ^rp_b:\n"
      << "          %p8 = spirv.ShiftLeftLogical %p, %c3 : i32, i32\n"
      << "          %shift = spirv.ISub %c24, %p8 : i32\n"
      << "          %pm = spirv.Load \"Function\" %v_pm : i32\n"
      << "          %pv = spirv.Load \"Function\" %v_pv : i32\n";
  // Zero 1024 LDS slots (8 stores/thread)
  for (int z = 0; z < 8; ++z) {
    out << "          %rzc_" << z << " = spirv.Constant " << (z * 128) << " : i32\n"
        << "          %rzi_" << z << " = spirv.IAdd %tid, %rzc_" << z << " : i32\n"
        << "          %rzp_" << z << " = spirv.AccessChain %shHist[%rzi_" << z << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          spirv.Store \"Workgroup\" %rzp_" << z << ", %c0 : i32\n";
  }
  out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Vectorized 512-elem streaming (when inner==1 && (sbase&3)==0 && N>=512)
      << "          %has_vec = spirv.UGreaterThan %vec_end, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_vec, ^rv_go, ^rv_dn\n"
      << "          ^rv_go:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_i32, ^rv_i, ^rv_f\n"
      << "            ^rv_i:\n";
  emit_radix_vec_dt("rvi", 3);
  out << "              spirv.Branch ^rv_dtd\n"
      << "            ^rv_f:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_f32, ^rv_f32, ^rv_16\n"
      << "              ^rv_f32:\n";
  emit_radix_vec_dt("rvf", 0);
  out << "                spirv.Branch ^rv_fd\n"
      << "              ^rv_16:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_bf, ^rv_bf, ^rv_fp16\n"
      << "                ^rv_bf:\n";
  emit_radix_vec_dt("rvb", 1);
  out << "                  spirv.Branch ^rv_16d\n"
      << "                ^rv_fp16:\n";
  emit_radix_vec_dt("rvh", 2);
  out << "                  spirv.Branch ^rv_16d\n"
      << "                ^rv_16d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^rv_fd\n"
      << "              ^rv_fd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rv_dtd\n"
      << "            ^rv_dtd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rv_dn\n"
      << "          ^rv_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Scalar tail loop [vec_end .. N) — 100% subgroup-uniform!
      << "          spirv.Store \"Function\" %v_it, %vec_end : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^rs_h\n"
      << "          ^rs_h:\n"
      << "            %bs = spirv.Load \"Function\" %v_it : i32\n"
      << "            %sc = spirv.ULessThan %bs, %N : i32\n"
      << "            spirv.BranchConditional %sc, ^rs_b, ^rs_e\n"
      << "          ^rs_b:\n"
      << "            %ej = spirv.IAdd %bs, %tid : i32\n"
      << "            %ek = spirv.ULessThan %ej, %N : i32\n"
      << "            spirv.Store \"Function\" %v_ok, %false_b : i1\n"
      << "            spirv.Store \"Function\" %v_dg, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ek, ^rsl, ^rsle\n"
      << "            ^rsl:\n"
      << "              %eji = spirv.IMul %ej, %inner : i32\n"
      << "              %eso = spirv.IAdd %sbase, %eji : i32\n";
  emit_load_key_rt("rs", "%eso", "%rsk", "");
  out << "              %rmk = spirv.BitwiseAnd %rsk, %pm : i32\n"
      << "              %rmt = spirv.IEqual %rmk, %pv : i32\n"
      << "              %rks = spirv.ShiftRightLogical %rsk, %shift : i32, i32\n"
      << "              %rdg = spirv.BitwiseAnd %rks, %c_ff : i32\n"
      << "              spirv.Store \"Function\" %v_ok, %rmt : i1\n"
      << "              spirv.Store \"Function\" %v_dg, %rdg : i32\n"
      << "              spirv.Branch ^rsle\n"
      << "            ^rsle:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %fok = spirv.Load \"Function\" %v_ok : i1\n"
      << "            %fdg = spirv.Load \"Function\" %v_dg : i32\n";
  b211::emit_warp_ballot_hist_add(out, "rs", wg1024, "%shHist", "%bank_b", "%fok", "%fdg", false);
  out << "            %bn = spirv.IAdd %bs, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_it, %bn : i32\n"
      << "            spirv.Branch ^rs_h\n"
      << "          ^rs_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  // Reduce 4 warp banks into shHist[0..255] (2 bins/thread: tid & tid+128)
  for (int q = 0; q < 2; ++q) {
    const std::string qt = "rb" + std::to_string(q);
    out << "          %b_" << qt << (q == 0 ? " = spirv.IAdd %tid, %c0 : i32\n"
                                          : " = spirv.IAdd %tid, %c128 : i32\n")
        << "          %s1_" << qt << " = spirv.IAdd %b_" << qt << ", %c256 : i32\n"
        << "          %s2_" << qt << " = spirv.IAdd %b_" << qt << ", %c512 : i32\n"
        << "          %s3_" << qt << " = spirv.IAdd %b_" << qt << ", %c768 : i32\n"
        << "          %p0_" << qt << " = spirv.AccessChain %shHist[%b_" << qt << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %p1_" << qt << " = spirv.AccessChain %shHist[%s1_" << qt << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %p2_" << qt << " = spirv.AccessChain %shHist[%s2_" << qt << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %p3_" << qt << " = spirv.AccessChain %shHist[%s3_" << qt << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %v0_" << qt << " = spirv.Load \"Workgroup\" %p0_" << qt << " : i32\n"
        << "          %v1_" << qt << " = spirv.Load \"Workgroup\" %p1_" << qt << " : i32\n"
        << "          %v2r_" << qt << " = spirv.Load \"Workgroup\" %p2_" << qt << " : i32\n"
        << "          %v3r_" << qt << " = spirv.Load \"Workgroup\" %p3_" << qt << " : i32\n"
        << "          %v2_" << qt << " = spirv.Select %is_sg64, %c0, %v2r_" << qt << " : i1, i32\n"
        << "          %v3_" << qt << " = spirv.Select %is_sg64, %c0, %v3r_" << qt << " : i1, i32\n"
        << "          %sa_" << qt << " = spirv.IAdd %v0_" << qt << ", %v1_" << qt << " : i32\n"
        << "          %sb_" << qt << " = spirv.IAdd %v2_" << qt << ", %v3_" << qt << " : i32\n"
        << "          %sm_" << qt << " = spirv.IAdd %sa_" << qt << ", %sb_" << qt << " : i32\n"
        << "          spirv.Store \"Workgroup\" %p0_" << qt << ", %sm_" << qt << " : i32\n";
  }
  out << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // 256-bin WG prefix sum (each thread owns bins 2*tid & 2*tid+1)
      << "          %b2t0 = spirv.ShiftLeftLogical %tid, %c1 : i32, i32\n"
      << "          %b2t1 = spirv.IAdd %b2t0, %c1 : i32\n"
      << "          %cp0 = spirv.AccessChain %shHist[%b2t0] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %cp1 = spirv.AccessChain %shHist[%b2t1] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %cc0 = spirv.Load \"Workgroup\" %cp0 : i32\n"
      << "          %cc1 = spirv.Load \"Workgroup\" %cp1 : i32\n"
      << "          %cpr = spirv.IAdd %cc0, %cc1 : i32\n";
  b211::emit_wave_scan_i32(out, "rpf", "%cpr", "%winc", "%wexc");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_last_l, ^wsw, ^wswe\n"
      << "          ^wsw:\n"
      << "            %wsi = spirv.IAdd %c256, %warp : i32\n"
      << "            %wsp = spirv.AccessChain %shHist[%wsi] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %wsp, %winc : i32\n"
      << "            spirv.Branch ^wswe\n"
      << "          ^wswe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 3; ++w) {
    out << "          %wci_" << w << " = spirv.Constant " << (256 + w) << " : i32\n"
        << "          %wcp_" << w << " = spirv.AccessChain %shHist[%wci_" << w << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %wcv_" << w << " = spirv.Load \"Workgroup\" %wcp_" << w << " : i32\n";
  }
  out << "          %wgt0 = spirv.UGreaterThan %warp, %c0 : i32\n"
      << "          %wgt1 = spirv.UGreaterThan %warp, %c1 : i32\n"
      << "          %wgt2 = spirv.UGreaterThan %warp, %c2 : i32\n"
      << "          %wo0 = spirv.Select %wgt0, %wcv_0, %c0 : i1, i32\n"
      << "          %wo1a = spirv.IAdd %wo0, %wcv_1 : i32\n"
      << "          %wo1 = spirv.Select %wgt1, %wo1a, %wo0 : i1, i32\n"
      << "          %wo2a = spirv.IAdd %wo1, %wcv_2 : i32\n"
      << "          %woff = spirv.Select %wgt2, %wo2a, %wo1 : i1, i32\n"
      << "          %ex0 = spirv.IAdd %woff, %wexc : i32\n"
      << "          %en0 = spirv.IAdd %ex0, %cc0 : i32\n"
      << "          %ex1 = spirv.IAdd %en0, %c0 : i32\n"
      << "          %en1 = spirv.IAdd %ex1, %cc1 : i32\n"
      << "          %rk = spirv.Load \"Function\" %v_rk : i32\n"
      << "          %g0a = spirv.UGreaterThanEqual %rk, %ex0 : i32\n"
      << "          %g0b = spirv.ULessThan %rk, %en0 : i32\n"
      << "          %h0 = spirv.LogicalAnd %g0a, %g0b : i1\n"
      << "          %g1a = spirv.UGreaterThanEqual %rk, %ex1 : i32\n"
      << "          %g1b = spirv.ULessThan %rk, %en1 : i32\n"
      << "          %h1 = spirv.LogicalAnd %g1a, %g1b : i1\n"
      << "          %h01 = spirv.LogicalOr %h0, %h1 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %h01, ^wbin, ^wbine\n"
      << "          ^wbin:\n"
      << "            %wdg = spirv.Select %h0, %b2t0, %b2t1 : i1, i32\n"
      << "            %wex = spirv.Select %h0, %ex0, %ex1 : i1, i32\n"
      << "            %p512 = spirv.AccessChain %shHist[%c512] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "            %p513 = spirv.AccessChain %shHist[%c513] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %p512, %wdg : i32\n"
      << "            spirv.Store \"Workgroup\" %p513, %wex : i32\n"
      << "            spirv.Branch ^wbine\n"
      << "          ^wbine:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %r512 = spirv.AccessChain %shHist[%c512] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %r513 = spirv.AccessChain %shHist[%c513] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %win_d = spirv.Load \"Workgroup\" %r512 : i32\n"
      << "          %win_e = spirv.Load \"Workgroup\" %r513 : i32\n"
      << "          %wd_sh = spirv.ShiftLeftLogical %win_d, %shift : i32, i32\n"
      << "          %npv = spirv.BitwiseOr %pv, %wd_sh : i32\n"
      << "          %ms_sh = spirv.ShiftLeftLogical %c_ff, %shift : i32, i32\n"
      << "          %npm = spirv.BitwiseOr %pm, %ms_sh : i32\n"
      << "          %nrk2 = spirv.ISub %rk, %win_e : i32\n"
      << "          spirv.Store \"Function\" %v_pv, %npv : i32\n"
      << "          spirv.Store \"Function\" %v_pm, %npm : i32\n"
      << "          spirv.Store \"Function\" %v_rk, %nrk2 : i32\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %pn = spirv.IAdd %p, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_p, %pn : i32\n"
      << "          spirv.Branch ^rp_h\n"
      << "        ^rp_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // =======================================================================
      // Step 2: Exact tie-rank index resolution (double-banked 1 barrier/chunk!)
      // =======================================================================
      << "        %tgt_k = spirv.Load \"Function\" %v_pv : i32\n"
      << "        %tie_rk = spirv.Load \"Function\" %v_rk : i32\n"
      << "        spirv.Store \"Function\" %v_seen, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_iter, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_fnd, %false_b : i1\n"
      << "        spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^fi_h\n"
      << "        ^fi_h:\n"
      << "          %fbs = spirv.Load \"Function\" %v_it : i32\n"
      << "          %fnd = spirv.Load \"Function\" %v_fnd : i1\n"
      << "          %nfnd = spirv.LogicalNot %fnd : i1\n"
      << "          %blt = spirv.ULessThan %fbs, %N : i32\n"
      << "          %go_fi = spirv.LogicalAnd %blt, %nfnd : i1\n"
      << "          spirv.BranchConditional %go_fi, ^fi_b, ^fi_e\n"
      << "        ^fi_b:\n"
      << "          %fj = spirv.IAdd %fbs, %tid : i32\n"
      << "          %fk = spirv.ULessThan %fj, %N : i32\n"
      << "          spirv.Store \"Function\" %v_ok, %false_b : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fk, ^fil, ^file\n"
      << "          ^fil:\n"
      << "            %fji = spirv.IMul %fj, %inner : i32\n"
      << "            %fso = spirv.IAdd %sbase, %fji : i32\n";
  emit_load_key_rt("fi", "%fso", "%fik", "");
  out << "            %feq = spirv.IEqual %fik, %tgt_k : i32\n"
      << "            spirv.Store \"Function\" %v_ok, %feq : i1\n"
      << "            spirv.Branch ^file\n"
      << "          ^file:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %meq = spirv.Load \"Function\" %v_ok : i1\n"
      << "          %mbv = spirv.GroupNonUniformBallot <Subgroup> %meq : vector<4xi32>\n"
      << "          %mm0 = spirv.CompositeExtract %mbv[0 : i32] : vector<4xi32>\n"
      << "          %mm1r = spirv.CompositeExtract %mbv[1 : i32] : vector<4xi32>\n"
      << "          %mm1 = spirv.Select %is_sg64, %mm1r, %c0 : i1, i32\n"
      << "          %ml0 = spirv.BitwiseAnd %mm0, %lt_m0 : i32\n"
      << "          %ml1 = spirv.BitwiseAnd %mm1, %lt_m1 : i32\n"
      << "          %me0 = spirv.BitCount %ml0 : i32\n"
      << "          %me1 = spirv.BitCount %ml1 : i32\n"
      << "          %mw_ex = spirv.IAdd %me0, %me1 : i32\n"
      << "          %mt0 = spirv.BitCount %mm0 : i32\n"
      << "          %mt1 = spirv.BitCount %mm1 : i32\n"
      << "          %mw_tot = spirv.IAdd %mt0, %mt1 : i32\n"
      << "          %itn = spirv.Load \"Function\" %v_iter : i32\n"
      << "          %itp = spirv.BitwiseAnd %itn, %c1 : i32\n"
      << "          %dbk = spirv.ShiftLeftLogical %itp, %c3 : i32, i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_lane0, ^fw, ^fwe\n"
      << "          ^fw:\n"
      << "            %fwi = spirv.IAdd %dbk, %warp : i32\n"
      << "            %fwp = spirv.AccessChain %shHist[%fwi] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %fwp, %mw_tot : i32\n"
      << "            spirv.Branch ^fwe\n"
      << "          ^fwe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "          %fci_" << w << " = spirv.IAdd %dbk, %c" << w << " : i32\n"
        << "          %fcp_" << w << " = spirv.AccessChain %shHist[%fci_" << w << "] : " << wg1024
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %fcv_" << w << " = spirv.Load \"Workgroup\" %fcp_" << w << " : i32\n";
  }
  out << "          %fc2e = spirv.Select %is_sg64, %c0, %fcv_2 : i1, i32\n"
      << "          %fc3e = spirv.Select %is_sg64, %c0, %fcv_3 : i1, i32\n"
      << "          %fwg0 = spirv.UGreaterThan %warp, %c0 : i32\n"
      << "          %fwg1 = spirv.UGreaterThan %warp, %c1 : i32\n"
      << "          %fwg2 = spirv.UGreaterThan %warp, %c2 : i32\n"
      << "          %fwo0 = spirv.Select %fwg0, %fcv_0, %c0 : i1, i32\n"
      << "          %fwo1a = spirv.IAdd %fwo0, %fcv_1 : i32\n"
      << "          %fwo1 = spirv.Select %fwg1, %fwo1a, %fwo0 : i1, i32\n"
      << "          %fwo2a = spirv.IAdd %fwo1, %fc2e : i32\n"
      << "          %fwoff = spirv.Select %fwg2, %fwo2a, %fwo1 : i1, i32\n"
      << "          %fcs01 = spirv.IAdd %fcv_0, %fcv_1 : i32\n"
      << "          %fcs23 = spirv.IAdd %fc2e, %fc3e : i32\n"
      << "          %fcht = spirv.IAdd %fcs01, %fcs23 : i32\n"
      << "          %seen0 = spirv.Load \"Function\" %v_seen : i32\n"
      << "          %mp0 = spirv.IAdd %seen0, %fwoff : i32\n"
      << "          %mpos = spirv.IAdd %mp0, %mw_ex : i32\n"
      << "          %hit_r = spirv.IEqual %mpos, %tie_rk : i32\n"
      << "          %is_win = spirv.LogicalAnd %meq, %hit_r : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_win, ^fwin, ^fwine\n"
      << "          ^fwin:\n"
      << "            %p16 = spirv.AccessChain %shHist[%c16] : " << wg1024 << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %p16, %fj : i32\n"
      << "            spirv.Branch ^fwine\n"
      << "          ^fwine:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %seen1 = spirv.IAdd %seen0, %fcht : i32\n"
      << "          spirv.Store \"Function\" %v_seen, %seen1 : i32\n"
      << "          %done_f = spirv.UGreaterThan %seen1, %tie_rk : i32\n"
      << "          spirv.Store \"Function\" %v_fnd, %done_f : i1\n"
      << "          %itn1 = spirv.IAdd %itn, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_iter, %itn1 : i32\n"
      << "          %bsn = spirv.IAdd %fbs, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %bsn : i32\n"
      << "          spirv.Branch ^fi_h\n"
      << "        ^fi_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        %r16 = spirv.AccessChain %shHist[%c16] : " << wg1024 << ", i32 -> " << b211::kPWgI32
      << "\n"
      << "        %win_idx = spirv.Load \"Workgroup\" %r16 : i32\n";
  emit_write_result("fin", "%win_idx");
  out << "        spirv.Branch ^rad_all_dn\n"
      << "      ^rad_all_dn:\n"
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
      << "@__builtin_var_SubgroupSize__, @shHist, "
      << "@arg0_i16, @arg2_f32, @arg2_i16, @arg2_v2i, @arg2_v4f, @arg2_v4i";
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
