// Batch 214 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving):
// =============================================================================
//   A. `metaflux_general_scatter_add_index_add` (in b212_specializations.hpp):
//        - Upgrades `mode == 1` (`index_add_reduce`), `mode == 2` (`index_put_acc` 1D & 2D),
//          and WG-uniform-`o` `mode == 0 && idx_bcast` with a cooperative 512-index LDS tile
//          cache (`@shIdx0` + `@shIdx1`, 4,096 B LDS total, 16 SG/SIMD, 0 spills): all 128
//          threads cooperatively load 512 indices via coalesced 16B `v4i` loads (1x `v4i` for
//          `i32`, 2x `v4i` for `i64`), normalize negative wrap + validate i64 hi-word ONCE per
//          WG, and scan the LDS tile with 8x-unrolled `ds_read_b128` + 8-bit `hit_mask` fast-skip
//          + `FindILsb` strictly-ordered hit drain! Eliminates 128x redundant global index reads!
//   B. `metaflux_general_groupnorm_bwd` (in b212_specializations.hpp):
//        - Adds exact 8,192 B LDS (`@shBuf[2032 x i32]` + `@shRed[16 x f32]`, 16 SG/SIMD):
//          (1) Wave-Per-Channel Pass 1 (`use_wpc = (D >= num_warps)`): 4 parallel channels on
//              Wave32 (2 on Wave64), ZERO WG barriers per channel, 1 final WG reduction barrier!
//          (2) 2x-unrolled VMEM MLP inner loops in BOTH Pass 1 and Pass 2!
//          (3) Branch-free hoisted-`d` Pass 2 eliminating `(d, s)` recurrence & per-iter branch!
//          (4) 8 KiB LDS single-read `dy`/`x` cache when `want_dx && DS <= 1016` (f32/scalar)
//              or `DS <= 2032` (16b vec) so Pass 2 reads `dy`/`x` from LDS instead of DRAM!
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 215 W3 (`201 -> 207` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant!
// =============================================================================
//   1. build_b214_radix_sort_lds_spirv_mlir:
//      `metaflux_general_radix_sort_lds` (`#202`)
//      ABI: 11 params = 5 SSBO (arg0..1 W, arg2..4 R) + 6 PushConstant (24 B),
//           8,192 B LDS (`@shBuf[2048 x i32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Multi-WG parallel 4-bit (16-bin) STABLE radix sort (`SortKeys` & `SortPairs`) for
//        ARBITRARY `N`! Retires the single-WG `N <= 2048` `general-topk` bottleneck (unlocks
//        fast unsorted `torch.unique`, `torch.sort`, and arbitrary-`L` `EmbeddingBag` backward!).
//        Supports key dtypes: `u32`, `i32`, `f32`, `bf16`, `f16`, `u8`, `i64`, `u64` (order-
//        preserving IEEE-754 float canonicalization on digit extraction ONLY — preserves exact
//        raw `-0.0`/`+0.0`/NaN bit payloads & stability order! NaNs sort to END ascending /
//        START descending matching PyTorch `torch.sort`!). Supports optional `i32` or `i64`
//        value payloads + Pass-0 `init_iota_vals` (skips `src_vals` read & pre-fill!).
//        SSBOs:
//          arg0 (W): sub0: `tile_hist[16 * num_tiles]` (i32, bin-major `[bin * num_tiles + tile]`)
//                    sub1: `tile_offsets[total_bins]` (i32, exclusive scan; may alias arg2!)
//                    sub2: `dst_keys[N]` (same dtype as `src_keys`)
//          arg1 (W): sub2 (`has_values == 1`): `dst_vals[N]` (`i32` or `i64` as `v2i`); else dummy
//          arg2 (R): sub0/sub2: `src_keys[N]`
//                    sub1: `tile_hist[total_bins]` (`i32`)
//          arg3 (R): sub2 (`has_values == 1 && init_iota_vals == 0`): `src_vals[N]`; else dummy
//          arg4 (R): sub2: `tile_offsets[16 * num_tiles]` (`i32`); else dummy
//        PushConstants:
//          arg5:  N (sub0/sub2: number of elements >= 0; sub1: `total_bins = 16 * num_tiles`)
//          arg6:  flags
//                   bits[2:0]    = key_dt (0=u32, 1=i32, 2=f32, 3=bf16, 4=f16, 5=u8, 6=i64, 7=u64)
//                   bit 3 (0x08) = has_values (0=SortKeys, 1=SortPairs)
//                   bit 4 (0x10) = val_is_i64 (0=i32 values, 1=i64 `v2i` values)
//                   bit 5 (0x20) = init_iota_vals (Pass 0: generate `val = idx` without reading arg3)
//                   bit 6 (0x40) = descending (0=ascending, 1=descending)
//                   bits[8:7]    = sub_mode (0=histogram, 1=exclusive_scan_bins, 2=stable_scatter)
//          arg7:  bit_shift (0, 4, 8, ..., 60; step 4; passes: u8=2, f16/bf16=4, 32b=8, 64b=16)
//          arg8:  num_tiles (`ceil(N / tile_size)`, >= 1)
//          arg9:  tile_size (MUST be positive multiple of 128, e.g., 512 / 1024 / 2048)
//          arg10: reserved (0).
//        Launch Grid (repeat per 4-bit pass, ping-ponging keys/vals buffers):
//          sub_mode 0: grid_x = num_tiles
//          sub_mode 1: grid_x = 1 (single-WG streaming exclusive scan over arbitrary `16 * num_tiles`)
//          sub_mode 2: grid_x = num_tiles (100% coalesced global writes via LDS 128-elem slice sort!)
//
//   2. build_b214_logical_bitwise_spirv_mlir:
//      `metaflux_general_logical_bitwise` (`#203`)
//      ABI: 15 params = 3 SSBO (arg0 W, arg1..2 R) + 12 PushConstant (48 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic byte-addressed `general-mask-cond-u8` mode 9 (`bitwise_{and,or,xor,not}`,
//        `logical_{and,or,xor,not}`, `lshift`, `rshift`, `div_floor`, `div_trunc`, `remainder`,
//        `fmod`, `mul`, `add_or_fill` across `bool`/`u8`/`i8`/`i16`/`i32`/`i64`, binary +
//        `scalar_rhs` + `scalar_lhs` + 1D-3D broadcast!) with 16B `v4i` / 8B `v2i` / 4-bool packed
//        `u32` fast paths and exact 0-Int64-cap 64-bit arithmetic!
//        SSBOs:
//          arg0 (W): dst (in-place safe when aliasing arg1 or arg2 with matching layout)
//          arg1 (R): src_a
//          arg2 (R): src_b (dummy if unary `bit_not`/`log_not` or `scalar_rhs`/`scalar_lhs`)
//        PushConstants:
//          arg3:  total_items
//                   fast_mode 0 (general_1d3d):  N
//                   fast_mode 1 (contig_v16):    (N << eb_code) >> 4 (16B v4i; op 0..3 any eb,
//                                                op 8..15 eb_code 2/3 [4xi32 or 2xi64])
//                   fast_mode 2 (contig_v8):     (N << eb_code) >> 3 (8B v2i; op 0..3 any eb,
//                                                op 8..15 eb_code 2/3 [2xi32 or 1xi64])
//                   fast_mode 3 (logical_pack4): N >> 2 (op 4..7 -> 1 aligned u32 of 4 bools;
//                                                4B/8B/16B/2x16B loads for eb_code 0/1/2/3!)
//          arg4:  flags
//                   bits[1:0]     = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bits[5:2]     = op (0=bit_and, 1=bit_or, 2=bit_xor, 3=bit_not,
//                                       4=log_and, 5=log_or, 6=log_xor, 7=log_not,
//                                       8=lshift, 9=rshift, 10=div_floor, 11=div_trunc,
//                                       12=remainder, 13=fmod, 14=mul, 15=add_or_fill)
//                   bits[7:6]     = fast_mode (0=general_1d3d, 1=contig_v16, 2=contig_v8,
//                                              3=logical_pack4)
//                   bits[9:8]     = dm (0=1D, 1=2D, 2=3D; fast_mode 0 only)
//                   bit 10 (0x400)= scalar_rhs (scalar in arg12=sc_lo, arg13=sc_hi)
//                   bit 11 (0x800)= scalar_lhs (op 8..15: a=scalar, b=src_a;
//                                               op 3 bit_not: bool_not [0->1, nonzero->0]!)
//                   bit 12(0x1000)= is_unsigned (op 9: logical rshift; op 10..13: unsigned div/rem)
//          arg5:  size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg6..8:  a_st0, a_st1, a_st2 (element strides, fast_mode 0 only)
//          arg9..11: b_st0, b_st1, b_st2 (element strides, fast_mode 0 only)
//          arg12: sc_lo (raw scalar low 32 bits; auto-broadcast for 1B/2B in fast_mode 1/2)
//          arg13: sc_hi (raw scalar high 32 bits for eb_code==3)
//          arg14: reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   3. build_b214_nan_to_num_spirv_mlir:
//      `metaflux_general_nan_to_num` (`#204`)
//      ABI: 13 params = 2 SSBO (arg0 W, arg1 R) + 11 PushConstant (44 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-mask-cond-u8` mode 10 (`torch.nan_to_num` across
//        f32/bf16/f16, custom `nan`/`posinf`/`neginf` f32 bit values, in-place safe!) with
//        precomputed 16-bit replacement patterns (hardware IEEE-RNE `FConvert` for f16, NaN-safe
//        RNE for bf16), branchless integer bit-classification, 16B `v4i` (4xf32 / 8x16b) &
//        8B `v2i` contiguous fast paths, and 1D-3D strided fallback!
//        SSBOs:
//          arg0 (W): dst (may alias arg1 for in-place `nan_to_num_`)
//          arg1 (R): src
//        PushConstants:
//          arg2:  total_items
//                   fast_mode 0 (general_1d3d): N
//                   fast_mode 1 (contig_v16):   N >> 2 (f32) or N >> 3 (bf16/f16); 16B-aligned
//                   fast_mode 2 (contig_v8):    N >> 1 (f32) or N >> 2 (bf16/f16); 8B-aligned
//          arg3:  flags
//                   bits[1:0] = dt (0=f32, 1=bf16, 2=f16)
//                   bits[3:2] = fast_mode (0=general_1d3d, 1=contig_v16, 2=contig_v8)
//                   bits[5:4] = dm (0=1D, 1=2D, 2=3D; fast_mode 0 only)
//          arg4:  nan_f32_bits (IEEE-754 f32 bits for NaN replacement)
//          arg5:  posinf_f32_bits (IEEE-754 f32 bits for +Inf replacement)
//          arg6:  neginf_f32_bits (IEEE-754 f32 bits for -Inf replacement)
//          arg7:  size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg8..10: s_st0, s_st1, s_st2 (src element strides, fast_mode 0 only)
//          arg11: dst_offset (element offset into arg0; 0 for standard contiguous)
//          arg12: reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   4. build_b214_bool_reduce_lds_spirv_mlir:
//      `metaflux_general_bool_reduce_lds` (`#205`)
//      ABI: 8 params = 2 SSBO (arg0 W, arg1 R) + 6 PushConstant (24 B),
//           64 B LDS (`@shRed[16 x i32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Retires monolithic `general-mask-cond-u8` mode 3 (`torch.all` / `torch.any`) with
//        16B `v4i` SWAR zero-element detection (16 bools/iter for 1B, 8x16b/iter for 2B,
//        4x32b/iter for 4B, 2x64b/iter for 8B), `float_nz` (`-0.0 -> false`), exact empty
//        `cols == 0` identity (`all -> 1`, `any -> 0`), Wave32/64 `Ballot` + LDS reduction,
//        row-WG, multi-WG 1D tile, and small-rows 1-thread/row modes!
//        SSBOs:
//          arg0 (W): dst_bool (`u8`, length `rows` for sub0/sub2 or `grid_x` for sub1)
//          arg1 (R): src (1B/2B/4B/8B elements)
//        PushConstants:
//          arg2:  rows (sub0/sub2: number of rows; sub1: total_elems N)
//          arg3:  cols (sub0/sub2: elements per row, >= 0; sub1: tile_elems per WG, > 0)
//          arg4:  flags
//                   bit 0 (0x01) = is_any (0=all, 1=any)
//                   bits[2:1]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bits[4:3]    = sub_mode (0=row_wg, 1=multi_wg_tile, 2=small_rows_1thr)
//                   bit 5 (0x20) = float_nz (1 -> mask sign bit on f16/bf16/f32 so -0.0 is false)
//                   bit 6 (0x40) = vec16_ok (1 -> 16B-aligned row starts & src for v4i SWAR loop)
//          arg5:  row_stride (sub0/sub2: element stride between rows; 0 -> default cols)
//          arg6:  src_offset (element offset into src; default 0)
//          arg7:  reserved (0).
//        Launch Grid:
//          sub_mode 0: grid_x = rows
//          sub_mode 1: grid_x = ceil(N / tile_elems) (when N == 0, launch grid_x = 1 -> writes id)
//          sub_mode 2: grid_x = ceil(rows / 128).
//
//   5. build_b214_unary_pred_spirv_mlir:
//      `metaflux_general_unary_pred` (`#206`)
//      ABI: 10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-mask-cond-u8` mode 2 (`isneginf`, `isposinf`, `isinf`,
//        `isnan`, `isfinite`, `logical_not`, `fill_u8`) with pure-integer IEEE bit-tests,
//        4-bool packed `u32` stores paired with 16B/8B/4B loads, 16B `v4i` SWAR for
//        `logical_not` & `fill_u8`, and 1D-3D strided fallback!
//        SSBOs:
//          arg0 (W): dst_u8 (`bool`/`u8`; may alias arg1 for `logical_not` / `fill_u8`)
//          arg1 (R): src (dummy for `fill_u8`)
//        PushConstants:
//          arg2:  total_items
//                   fast_mode 0 (general_1d3d): N
//                   fast_mode 1 (pack4):        N >> 2 (4 bools -> 1 aligned u32 store)
//                   fast_mode 2 (v16_u8):       N >> 4 (16B v4i for logical_not & fill_u8)
//          arg3:  flags
//                   bits[1:0] = dt (0=f32, 1=bf16, 2=f16, 3=u8_bool)
//                   bits[4:2] = pred_op (0=isneginf, 1=isposinf, 2=isinf, 3=isnan,
//                                        4=isfinite, 5=logical_not, 6=fill_u8)
//                   bits[6:5] = fast_mode (0=general_1d3d, 1=pack4, 2=v16_u8)
//                   bits[8:7] = dm (0=1D, 1=2D, 2=3D; fast_mode 0 only)
//          arg4:  fill_val (low 8 bits for pred_op == 6 `fill_u8`)
//          arg5:  size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg6..8: s_st0, s_st1, s_st2 (src element strides, fast_mode 0 only)
//          arg9:  reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   6. build_b214_cast_u8_num_spirv_mlir:
//      `metaflux_general_cast_u8_num` (`#207`)
//      ABI: 10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-mask-cond-u8` mode 7 (`bool`/`u8`/`i8` -> `f32`/`f16`/
//        `bf16`/`i32`/`i64`/`i16`) AND inverse (`numeric` -> `bool`, exact `-0.0 -> false`,
//        `NaN -> true`!), with 4-elem packed `u32` <-> 16B `v4i`/8B `v2i` coalesced fast path
//        and 1D-3D strided fallback!
//        SSBOs:
//          arg0 (W): dst
//          arg1 (R): src
//        PushConstants:
//          arg2:  total_items (vec4_ok == 0: N; vec4_ok == 1: N >> 2)
//          arg3:  flags
//                   bit 0 (0x01) = dir (0=byte_to_num, 1=num_to_bool)
//                   bits[3:1]    = num_dt (0=f32, 1=f16, 2=bf16, 3=i32, 4=i64, 5=i16, 6=u8_i8)
//                   bit 4 (0x10) = is_bool_src (dir==0: 1 -> `src!=0 ? 1 : 0`; 0 -> numeric byte)
//                   bit 5 (0x20) = is_signed_byte (dir==0 && !is_bool_src: 0=u8, 1=i8 signed)
//                   bit 6 (0x40) = vec4_ok (contiguous (N&3)==0, 4B-aligned bytes, 4*eb-aligned num)
//                   bits[8:7]    = dm (0=1D, 1=2D, 2=3D; vec4_ok == 0 only)
//          arg4:  size_pack (dm==1: s0; dm==2: (s1 << 16) | s0)
//          arg5..7: s_st0, s_st1, s_st2 (src element strides, vec4_ok == 0 only)
//          arg8:  dst_offset (element offset into dst; 0 for standard contiguous)
//          arg9:  reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).

namespace b214 {

// Emit 1D/2D/3D coordinate decomposition from linear index `gid` using `dm` (0/1/2) & `size_pack`.
// Requires %c0, %c_ffff (0xFFFF), %c16, %dm_is1, %dm_is2, and Function vars %v_k0, %v_k1, %v_k2.
inline void emit_decomp_1d3d(std::ostringstream& out, const std::string& tag,
                             const std::string& gid, const std::string& sp,
                             const std::string& out_k0, const std::string& out_k1,
                             const std::string& out_k2) {
  out << "            spirv.Store \"Function\" %v_k0, " << gid << " : i32\n"
      << "            spirv.Store \"Function\" %v_k1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_k2, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dm_is1, ^d1_" << tag << ", ^d1e_" << tag << "\n"
      << "            ^d1_" << tag << ":\n"
      << "              %d1_k0_" << tag << " = spirv.UMod " << gid << ", " << sp << " : i32\n"
      << "              %d1_k1_" << tag << " = spirv.UDiv " << gid << ", " << sp << " : i32\n"
      << "              spirv.Store \"Function\" %v_k0, %d1_k0_" << tag << " : i32\n"
      << "              spirv.Store \"Function\" %v_k1, %d1_k1_" << tag << " : i32\n"
      << "              spirv.Branch ^d1e_" << tag << "\n"
      << "            ^d1e_" << tag << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dm_is2, ^d2_" << tag << ", ^d2e_" << tag << "\n"
      << "            ^d2_" << tag << ":\n"
      << "              %d2_s0_" << tag << " = spirv.BitwiseAnd " << sp << ", %c_ffff : i32\n"
      << "              %d2_s1_" << tag << " = spirv.ShiftRightLogical " << sp
      << ", %c16 : i32, i32\n"
      << "              %d2_k0_" << tag << " = spirv.UMod " << gid << ", %d2_s0_" << tag
      << " : i32\n"
      << "              %d2_q0_" << tag << " = spirv.UDiv " << gid << ", %d2_s0_" << tag
      << " : i32\n"
      << "              %d2_k1_" << tag << " = spirv.UMod %d2_q0_" << tag << ", %d2_s1_" << tag
      << " : i32\n"
      << "              %d2_k2_" << tag << " = spirv.UDiv %d2_q0_" << tag << ", %d2_s1_" << tag
      << " : i32\n"
      << "              spirv.Store \"Function\" %v_k0, %d2_k0_" << tag << " : i32\n"
      << "              spirv.Store \"Function\" %v_k1, %d2_k1_" << tag << " : i32\n"
      << "              spirv.Store \"Function\" %v_k2, %d2_k2_" << tag << " : i32\n"
      << "              spirv.Branch ^d2e_" << tag << "\n"
      << "            ^d2e_" << tag << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_k0 << " = spirv.Load \"Function\" %v_k0 : i32\n"
      << "            " << out_k1 << " = spirv.Load \"Function\" %v_k1 : i32\n"
      << "            " << out_k2 << " = spirv.Load \"Function\" %v_k2 : i32\n";
}

// Convert IEEE-754 f32 bits (`i32`) to bf16 (`i32` in 0..65535) with NaN-safe RNE (exact mode 10).
// Requires %c1, %c16, %c_7fff, %c_7fffffff, %c_7f800000, %c_7fc0.
inline void emit_f32bits_to_bf16_u32(std::ostringstream& out, const std::string& tag,
                                     const std::string& bits_i32, const std::string& out_u32) {
  out << "            %bfa_" << tag << " = spirv.BitwiseAnd " << bits_i32
      << ", %c_7fffffff : i32\n"
      << "            %bfn_" << tag << " = spirv.UGreaterThan %bfa_" << tag
      << ", %c_7f800000 : i32\n"
      << "            %bfs_" << tag << " = spirv.ShiftRightLogical " << bits_i32
      << ", %c16 : i32, i32\n"
      << "            %bfl_" << tag << " = spirv.BitwiseAnd %bfs_" << tag << ", %c1 : i32\n"
      << "            %bfb_" << tag << " = spirv.IAdd %bfl_" << tag << ", %c_7fff : i32\n"
      << "            %bfm_" << tag << " = spirv.IAdd " << bits_i32 << ", %bfb_" << tag
      << " : i32\n"
      << "            %bfr_" << tag << " = spirv.ShiftRightLogical %bfm_" << tag
      << ", %c16 : i32, i32\n"
      << "            " << out_u32 << " = spirv.Select %bfn_" << tag << ", %c_7fc0, %bfr_" << tag
      << " : i1, i32\n";
}

// Convert IEEE-754 f32 bits (`i32`) to f16 (`i32` in 0..65535) via hardware IEEE-RNE FConvert.
inline void emit_f32bits_to_f16_u32(std::ostringstream& out, const std::string& tag,
                                    const std::string& bits_i32, const std::string& out_u32) {
  out << "            %fhf_" << tag << " = spirv.Bitcast " << bits_i32 << " : i32 to f32\n"
      << "            %fhh_" << tag << " = spirv.FConvert %fhf_" << tag << " : f32 to f16\n"
      << "            %fhi_" << tag << " = spirv.Bitcast %fhh_" << tag << " : f16 to i16\n"
      << "            " << out_u32 << " = spirv.UConvert %fhi_" << tag << " : i16 to i32\n";
}

// Branchless SWAR: 4 packed u8 bytes in `w_ssa` -> 4 bytes each 0x01 if nonzero else 0x00.
// Requires %c_7f7f (0x7F7F7F7F), %c_8080 (0x80808080), %c7.
inline void emit_swar_u8x4_nz01(std::ostringstream& out, const std::string& tag,
                                const std::string& w_ssa, const std::string& out_01) {
  out << "            %sn0_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_7f7f : i32\n"
      << "            %sn1_" << tag << " = spirv.IAdd %sn0_" << tag << ", %c_7f7f : i32\n"
      << "            %sn2_" << tag << " = spirv.BitwiseOr %sn1_" << tag << ", " << w_ssa
      << " : i32\n"
      << "            %sn3_" << tag << " = spirv.BitwiseAnd %sn2_" << tag << ", %c_8080 : i32\n"
      << "            " << out_01 << " = spirv.ShiftRightLogical %sn3_" << tag
      << ", %c7 : i32, i32\n";
}

}  // namespace b214

// =============================================================================
// Kernel #202: metaflux_general_radix_sort_lds
//   11 params = 5 SSBO (arg0..1 W, arg2..4 R) + 6 PushConstant (24 B),
//   8,192 B LDS (`@shBuf[2048 x i32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b214_radix_sort_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupLocalInvocationId__ built_in(\"SubgroupLocalInvocationId\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shBuf : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>\n";
  // arg0 (W): keys / hist / offsets (all width aliases)
  out << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b211::kSbI8 << "\n";
  // arg1 (W): dst_vals (i32 or i64 v2i)
  out << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b211::kSbV2I32 << "\n";
  // arg2 (R): src_keys / tile_hist
  out << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i8 bind(0, 2) {non_writable} : " << b211::kSbI8 << "\n";
  // arg3 (R): src_vals
  out << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_v2i bind(0, 3) {non_writable} : " << b211::kSbV2I32 << "\n";
  // arg4 (R): tile_offsets
  out << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << b211::kSbI32Arr << "\n";
  // PushConstants arg5..arg10 (24 B)
  for (std::size_t i = 5U; i < 11U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Helper: load key at `idx_ssa` from arg2 and compute 4-bit `digit` in 0..15.
  // Stores raw key into (%v_klo, %v_khi) and returns `out_dig`.
  auto emit_load_key_and_digit = [&](const std::string& tag, const std::string& idx_ssa,
                                     const std::string& out_dig) {
    out << "            spirv.Store \"Function\" %v_klo, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_khi, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_dig, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %k_is64, ^k64_" << tag << ", ^kn64_" << tag << "\n"
        << "            ^k64_" << tag << ":\n"
        << "              %kp64_" << tag << " = spirv.AccessChain %b2_v2i[%c0, " << idx_ssa
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %kv64_" << tag << " = spirv.Load \"StorageBuffer\" %kp64_" << tag
        << " : vector<2xi32>\n"
        << "              %kl64_" << tag << " = spirv.CompositeExtract %kv64_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "              %kh64_" << tag << " = spirv.CompositeExtract %kv64_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "              spirv.Store \"Function\" %v_klo, %kl64_" << tag << " : i32\n"
        << "              spirv.Store \"Function\" %v_khi, %kh64_" << tag << " : i32\n"
        << "              %kw64_" << tag << " = spirv.Select %sh_hi, %kh64_" << tag << ", %kl64_"
        << tag << " : i1, i32\n"
        << "              %ks64_" << tag << " = spirv.BitwiseXor %kw64_" << tag
        << ", %c_80000000 : i32\n"
        << "              %ko64_" << tag << " = spirv.Select %flip_i64_hi, %ks64_" << tag
        << ", %kw64_" << tag << " : i1, i32\n"
        << "              %kd64_" << tag << " = spirv.BitwiseXor %ko64_" << tag
        << ", %desc_mask32 : i32\n"
        << "              %ksh64_" << tag << " = spirv.ShiftRightLogical %kd64_" << tag
        << ", %sh5 : i32, i32\n"
        << "              %kdg64_" << tag << " = spirv.BitwiseAnd %ksh64_" << tag << ", %c15 : i32\n"
        << "              spirv.Store \"Function\" %v_dig, %kdg64_" << tag << " : i32\n"
        << "              spirv.Branch ^kd_" << tag << "\n"
        << "            ^kn64_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %k_is32, ^k32_" << tag << ", ^ksm_" << tag
        << "\n"
        << "              ^k32_" << tag << ":\n"
        << "                %kp32_" << tag << " = spirv.AccessChain %b2_i32[%c0, " << idx_ssa
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %kv32_" << tag << " = spirv.Load \"StorageBuffer\" %kp32_" << tag
        << " : i32\n"
        << "                spirv.Store \"Function\" %v_klo, %kv32_" << tag << " : i32\n"
        << "                %ki32_" << tag << " = spirv.BitwiseXor %kv32_" << tag
        << ", %c_80000000 : i32\n"
        << "                %k01_" << tag << " = spirv.Select %k_isi32, %ki32_" << tag << ", %kv32_"
        << tag << " : i1, i32\n"
        // Float32 canonical order key (preserves raw bits in %v_klo!)
        << "                %fa_" << tag << " = spirv.BitwiseAnd %kv32_" << tag
        << ", %c_7fffffff : i32\n"
        << "                %fz_" << tag << " = spirv.IEqual %fa_" << tag << ", %c0 : i32\n"
        << "                %fn_" << tag << " = spirv.UGreaterThan %fa_" << tag
        << ", %c_7f800000 : i32\n"
        << "                %fneg_" << tag << " = spirv.SLessThan %kv32_" << tag << ", %c0 : i32\n"
        << "                %fm_" << tag << " = spirv.Select %fneg_" << tag
        << ", %c_m1, %c_80000000 : i1, i32\n"
        << "                %fo0_" << tag << " = spirv.BitwiseXor %kv32_" << tag << ", %fm_" << tag
        << " : i32\n"
        << "                %fo1_" << tag << " = spirv.Select %fz_" << tag
        << ", %c_80000000, %fo0_" << tag << " : i1, i32\n"
        << "                %fo2_" << tag << " = spirv.Select %fn_" << tag << ", %c_m1, %fo1_"
        << tag << " : i1, i32\n"
        << "                %ko32_" << tag << " = spirv.Select %k_isf32, %fo2_" << tag << ", %k01_"
        << tag << " : i1, i32\n"
        << "                %kd32_" << tag << " = spirv.BitwiseXor %ko32_" << tag
        << ", %desc_mask32 : i32\n"
        << "                %ksh32_" << tag << " = spirv.ShiftRightLogical %kd32_" << tag
        << ", %sh5 : i32, i32\n"
        << "                %kdg32_" << tag << " = spirv.BitwiseAnd %ksh32_" << tag
        << ", %c15 : i32\n"
        << "                spirv.Store \"Function\" %v_dig, %kdg32_" << tag << " : i32\n"
        << "                spirv.Branch ^ksm_d_" << tag << "\n"
        << "              ^ksm_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %k_isu8, ^ku8_" << tag << ", ^k16_" << tag
        << "\n"
        << "                ^ku8_" << tag << ":\n"
        << "                  %kp8_" << tag << " = spirv.AccessChain %b2_i8[%c0, " << idx_ssa
        << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %kv8r_" << tag << " = spirv.Load \"StorageBuffer\" %kp8_" << tag
        << " : i8\n"
        << "                  %kv8_" << tag << " = spirv.UConvert %kv8r_" << tag
        << " : i8 to i32\n"
        << "                  spirv.Store \"Function\" %v_klo, %kv8_" << tag << " : i32\n"
        << "                  %kd8_" << tag << " = spirv.BitwiseXor %kv8_" << tag
        << ", %desc_mask8 : i32\n"
        << "                  %ksh8_" << tag << " = spirv.ShiftRightLogical %kd8_" << tag
        << ", %sh5 : i32, i32\n"
        << "                  %kdg8_" << tag << " = spirv.BitwiseAnd %ksh8_" << tag
        << ", %c15 : i32\n"
        << "                  spirv.Store \"Function\" %v_dig, %kdg8_" << tag << " : i32\n"
        << "                  spirv.Branch ^ku8d_" << tag << "\n"
        << "                ^k16_" << tag << ":\n"
        << "                  %kp16_" << tag << " = spirv.AccessChain %b2_i16[%c0, " << idx_ssa
        << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                  %kv16r_" << tag << " = spirv.Load \"StorageBuffer\" %kp16_" << tag
        << " : i16\n"
        << "                  %kv16_" << tag << " = spirv.UConvert %kv16r_" << tag
        << " : i16 to i32\n"
        << "                  spirv.Store \"Function\" %v_klo, %kv16_" << tag << " : i32\n"
        << "                  %ha_" << tag << " = spirv.BitwiseAnd %kv16_" << tag
        << ", %c_7fff : i32\n"
        << "                  %hz_" << tag << " = spirv.IEqual %ha_" << tag << ", %c0 : i32\n"
        << "                  %hn_" << tag << " = spirv.UGreaterThan %ha_" << tag
        << ", %h_exp_max : i32\n"
        << "                  %hsb_" << tag << " = spirv.BitwiseAnd %kv16_" << tag
        << ", %c_8000 : i32\n"
        << "                  %hneg_" << tag << " = spirv.INotEqual %hsb_" << tag << ", %c0 : i32\n"
        << "                  %hm_" << tag << " = spirv.Select %hneg_" << tag
        << ", %c_ffff, %c_8000 : i1, i32\n"
        << "                  %ho0_" << tag << " = spirv.BitwiseXor %kv16_" << tag << ", %hm_"
        << tag << " : i32\n"
        << "                  %ho1_" << tag << " = spirv.Select %hz_" << tag << ", %c_8000, %ho0_"
        << tag << " : i1, i32\n"
        << "                  %ho2_" << tag << " = spirv.Select %hn_" << tag << ", %c_ffff, %ho1_"
        << tag << " : i1, i32\n"
        << "                  %kd16_" << tag << " = spirv.BitwiseXor %ho2_" << tag
        << ", %desc_mask16 : i32\n"
        << "                  %ksh16_" << tag << " = spirv.ShiftRightLogical %kd16_" << tag
        << ", %sh5 : i32, i32\n"
        << "                  %kdg16_" << tag << " = spirv.BitwiseAnd %ksh16_" << tag
        << ", %c15 : i32\n"
        << "                  spirv.Store \"Function\" %v_dig, %kdg16_" << tag << " : i32\n"
        << "                  spirv.Branch ^ku8d_" << tag << "\n"
        << "                ^ku8d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ksm_d_" << tag << "\n"
        << "              ^ksm_d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^kd_" << tag << "\n"
        << "            ^kd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_dig << " = spirv.Load \"Function\" %v_dig : i32\n";
  };

  // Wave32+Wave64 inclusive prefix scan on a single i32 (no Function var needed except %v_wtmp)
  auto emit_wscan = [&](const std::string& pfx, const std::string& in_v,
                        const std::string& out_inc) {
    b210::emit_wave_scan_i32(out, pfx, in_v, out_inc, "");
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_klo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_khi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vlo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vhi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dig = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wtmp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_first = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cur = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_carry = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bank = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sum = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_st = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wp0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wp1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wp2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wp3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tt0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tt1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tt2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tt3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c672 = spirv.Constant 672 : i32\n"
      << "    %c16384 = spirv.Constant 16384 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_7c00 = spirv.Constant 31744 : i32\n"
      << "    %c_7f80 = spirv.Constant 32640 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_8000 = spirv.Constant 32768 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_00ff00ff = spirv.Constant 16711935 : i32\n"
      << "    %c_7f800000 = spirv.Constant 2139095040 : i32\n"
      << "    %c_7fffffff = spirv.Constant 2147483647 : i32\n"
      << "    %c_80000000 = spirv.Constant -2147483648 : i32\n"
      << "    %sh = spirv.mlir.addressof @shBuf : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b211::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b211::kSbI16 << "\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b211::kSbI8 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b211::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b211::kSbI16 << "\n"
      << "    %b2_i8 = spirv.mlir.addressof @arg2_i8 : " << b211::kSbI8 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3 : " << b211::kSbI32Arr << "\n"
      << "    %b3_v2i = spirv.mlir.addressof @arg3_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b4_i32 = spirv.mlir.addressof @arg4 : " << b211::kSbI32Arr << "\n";
  for (std::size_t i = 5U; i < 11U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %plid = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lidv = spirv.Load \"Input\" %plid : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lidv[0 : i32] : vector<3xi32>\n"
      << "    %pwid = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %widv = spirv.Load \"Input\" %pwid : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %widv[0 : i32] : vector<3xi32>\n"
      << "    %psgs = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %sg_sz = spirv.Load \"Input\" %psgs : i32\n"
      << "    %plne = spirv.mlir.addressof @__builtin_var_SubgroupLocalInvocationId__ : !spirv.ptr<i32, Input>\n"
      << "    %lane = spirv.Load \"Input\" %plne : i32\n"
      << "    %is_sg64 = spirv.UGreaterThanEqual %sg_sz, %c64 : i32\n"
      << "    %sg_m1 = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %is_last_lane = spirv.IEqual %lane, %sg_m1 : i32\n"
      << "    %w_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %warp_id = spirv.ShiftRightLogical %tid, %w_sh : i32, i32\n"
      << "    %num_warps = spirv.Select %is_sg64, %c2, %c4 : i1, i32\n"
      << "    %not_sg64 = spirv.LogicalNot %is_sg64 : i1\n"
      // Decode flags (%a6):
      << "    %key_dt = spirv.BitwiseAnd %a6, %c7 : i32\n"
      << "    %k_isi32 = spirv.IEqual %key_dt, %c1 : i32\n"
      << "    %k_isf32 = spirv.IEqual %key_dt, %c2 : i32\n"
      << "    %k_isbf16 = spirv.IEqual %key_dt, %c3 : i32\n"
      << "    %k_isu8 = spirv.IEqual %key_dt, %c5 : i32\n"
      << "    %k_isi64 = spirv.IEqual %key_dt, %c6 : i32\n"
      << "    %k_is32 = spirv.ULessThan %key_dt, %c3 : i32\n"
      << "    %k_is64 = spirv.UGreaterThanEqual %key_dt, %c6 : i32\n"
      << "    %h_exp_max = spirv.Select %k_isbf16, %c_7f80, %c_7c00 : i1, i32\n"
      << "    %hv_b = spirv.BitwiseAnd %a6, %c8 : i32\n"
      << "    %has_vals = spirv.INotEqual %hv_b, %c0 : i32\n"
      << "    %v64_b = spirv.BitwiseAnd %a6, %c16 : i32\n"
      << "    %val_i64 = spirv.INotEqual %v64_b, %c0 : i32\n"
      << "    %io_b = spirv.BitwiseAnd %a6, %c32 : i32\n"
      << "    %init_iota = spirv.INotEqual %io_b, %c0 : i32\n"
      << "    %ds_b = spirv.BitwiseAnd %a6, %c64 : i32\n"
      << "    %is_desc = spirv.INotEqual %ds_b, %c0 : i32\n"
      << "    %desc_mask32 = spirv.Select %is_desc, %c_m1, %c0 : i1, i32\n"
      << "    %desc_mask16 = spirv.Select %is_desc, %c_ffff, %c0 : i1, i32\n"
      << "    %desc_mask8 = spirv.Select %is_desc, %c255, %c0 : i1, i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %a6, %c7 : i32, i32\n"
      << "    %sub_mode = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %is_sub0 = spirv.IEqual %sub_mode, %c0 : i32\n"
      << "    %is_sub1 = spirv.IEqual %sub_mode, %c1 : i32\n"
      << "    %sh_hi = spirv.UGreaterThanEqual %a7, %c32 : i32\n"
      << "    %sh5 = spirv.BitwiseAnd %a7, %c31 : i32\n"
      << "    %flip_i64_hi = spirv.LogicalAnd %k_isi64, %sh_hi : i1\n"
      // Dispatch sub_mode 0 / 1 / 2
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_sub0, ^sub0, ^not_sub0\n"
      // =====================================================================
      // sub_mode 0: per-tile 4-bit 16-bin histogram (0 atomics, 0 bank conflicts!)
      // =====================================================================
      << "    ^sub0:\n"
      << "      %s0_ok = spirv.ULessThan %wid, %a8 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %s0_ok, ^s0_go, ^s0_ret\n"
      << "      ^s0_go:\n"
      << "        %s0_ts = spirv.IMul %wid, %a9 : i32\n"
      << "        %s0_te0 = spirv.IAdd %s0_ts, %a9 : i32\n"
      << "        %s0_te_c = spirv.ULessThan %s0_te0, %a5 : i32\n"
      << "        %s0_te = spirv.Select %s0_te_c, %s0_te0, %a5 : i1, i32\n"
      << "        spirv.Store \"Function\" %v_first, %c1 : i32\n"
      << "        spirv.Store \"Function\" %v_cur, %s0_ts : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^s0_oh\n"
      << "        ^s0_oh:\n"
      << "          %s0_cb = spirv.Load \"Function\" %v_cur : i32\n"
      << "          %s0_oc = spirv.ULessThan %s0_cb, %s0_te : i32\n"
      << "          spirv.BranchConditional %s0_oc, ^s0_ob, ^s0_om\n"
      << "        ^s0_ob:\n"
      << "          %s0_ce0 = spirv.IAdd %s0_cb, %c16384 : i32\n"
      << "          %s0_cec = spirv.ULessThan %s0_ce0, %s0_te : i32\n"
      << "          %s0_ce = spirv.Select %s0_cec, %s0_ce0, %s0_te : i1, i32\n"
      << "          spirv.Store \"Function\" %v_r0, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_r1, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_r2, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_r3, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_p, %s0_cb : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s0_ih\n"
      << "          ^s0_ih:\n"
      << "            %s0_pv = spirv.Load \"Function\" %v_p : i32\n"
      << "            %s0_idx = spirv.IAdd %s0_pv, %tid : i32\n"
      << "            %s0_ic = spirv.ULessThan %s0_idx, %s0_ce : i32\n"
      << "            spirv.BranchConditional %s0_ic, ^s0_ib, ^s0_im\n"
      << "          ^s0_ib:\n";
  emit_load_key_and_digit("s0", "%s0_idx", "%s0_d");
  out << "            %s0_wb = spirv.ShiftRightLogical %s0_d, %c2 : i32, i32\n"
      << "            %s0_bi = spirv.BitwiseAnd %s0_d, %c3 : i32\n"
      << "            %s0_bsh = spirv.ShiftLeftLogical %s0_bi, %c3 : i32, i32\n"
      << "            %s0_inc = spirv.ShiftLeftLogical %c1, %s0_bsh : i32, i32\n"
      << "            %s0_w0 = spirv.IEqual %s0_wb, %c0 : i32\n"
      << "            %s0_w1 = spirv.IEqual %s0_wb, %c1 : i32\n"
      << "            %s0_w2 = spirv.IEqual %s0_wb, %c2 : i32\n"
      << "            %s0_w3 = spirv.IEqual %s0_wb, %c3 : i32\n"
      << "            %s0_i0 = spirv.Select %s0_w0, %s0_inc, %c0 : i1, i32\n"
      << "            %s0_i1 = spirv.Select %s0_w1, %s0_inc, %c0 : i1, i32\n"
      << "            %s0_i2 = spirv.Select %s0_w2, %s0_inc, %c0 : i1, i32\n"
      << "            %s0_i3 = spirv.Select %s0_w3, %s0_inc, %c0 : i1, i32\n"
      << "            %s0_r0 = spirv.Load \"Function\" %v_r0 : i32\n"
      << "            %s0_r1 = spirv.Load \"Function\" %v_r1 : i32\n"
      << "            %s0_r2 = spirv.Load \"Function\" %v_r2 : i32\n"
      << "            %s0_r3 = spirv.Load \"Function\" %v_r3 : i32\n"
      << "            %s0_n0 = spirv.IAdd %s0_r0, %s0_i0 : i32\n"
      << "            %s0_n1 = spirv.IAdd %s0_r1, %s0_i1 : i32\n"
      << "            %s0_n2 = spirv.IAdd %s0_r2, %s0_i2 : i32\n"
      << "            %s0_n3 = spirv.IAdd %s0_r3, %s0_i3 : i32\n"
      << "            spirv.Store \"Function\" %v_r0, %s0_n0 : i32\n"
      << "            spirv.Store \"Function\" %v_r1, %s0_n1 : i32\n"
      << "            spirv.Store \"Function\" %v_r2, %s0_n2 : i32\n"
      << "            spirv.Store \"Function\" %v_r3, %s0_n3 : i32\n"
      << "            %s0_pn = spirv.IAdd %s0_pv, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_p, %s0_pn : i32\n"
      << "            spirv.Branch ^s0_ih\n"
      << "          ^s0_im:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Flush packed u8x4 counts (r0..r3) into private column shBuf[b*128 + tid]
      << "          %s0_f0 = spirv.Load \"Function\" %v_first : i32\n"
      << "          %s0_is1 = spirv.INotEqual %s0_f0, %c0 : i32\n"
      << "          %s0_fr0 = spirv.Load \"Function\" %v_r0 : i32\n"
      << "          %s0_fr1 = spirv.Load \"Function\" %v_r1 : i32\n"
      << "          %s0_fr2 = spirv.Load \"Function\" %v_r2 : i32\n"
      << "          %s0_fr3 = spirv.Load \"Function\" %v_r3 : i32\n";
  for (int b = 0; b < 16; ++b) {
    const int w = b >> 2;
    const int sh = (b & 3) * 8;
    const std::string bs = std::to_string(b);
    out << "          %s0_bo_" << bs << " = spirv.Constant " << (b * 128) << " : i32\n"
        << "          %s0_si_" << bs << " = spirv.IAdd %s0_bo_" << bs << ", %tid : i32\n"
        << "          %s0_sp_" << bs << " = spirv.AccessChain %sh[%s0_si_" << bs
        << "] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
        << b211::kPWgI32 << "\n";
    if (sh == 0) {
      out << "          %s0_bv_" << bs << " = spirv.BitwiseAnd %s0_fr" << w << ", %c255 : i32\n";
    } else {
      out << "          %s0_bs_" << bs << " = spirv.ShiftRightLogical %s0_fr" << w << ", %c" << sh
          << " : i32, i32\n"
          << "          %s0_bv_" << bs << " = spirv.BitwiseAnd %s0_bs_" << bs << ", %c255 : i32\n";
    }
    out << "          %s0_ov_" << bs << " = spirv.Load \"Workgroup\" %s0_sp_" << bs << " : i32\n"
        << "          %s0_ad_" << bs << " = spirv.IAdd %s0_ov_" << bs << ", %s0_bv_" << bs
        << " : i32\n"
        << "          %s0_nv_" << bs << " = spirv.Select %s0_is1, %s0_bv_" << bs << ", %s0_ad_"
        << bs << " : i1, i32\n"
        << "          spirv.Store \"Workgroup\" %s0_sp_" << bs << ", %s0_nv_" << bs << " : i32\n";
  }
  out << "          spirv.Store \"Function\" %v_first, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_cur, %s0_ce : i32\n"
      << "          spirv.Branch ^s0_oh\n"
      << "        ^s0_om:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // If tile had 0 elements (e.g. N == 0 or extra tiles), zero column tid
      << "        %s0_fend = spirv.Load \"Function\" %v_first : i32\n"
      << "        %s0_empty = spirv.INotEqual %s0_fend, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s0_empty, ^s0_z, ^s0_zd\n"
      << "        ^s0_z:\n"
      << "          spirv.Store \"Function\" %v_b, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s0_zh\n"
      << "          ^s0_zh:\n"
      << "            %s0_zb = spirv.Load \"Function\" %v_b : i32\n"
      << "            %s0_zc = spirv.ULessThan %s0_zb, %c16 : i32\n"
      << "            spirv.BranchConditional %s0_zc, ^s0_zb2, ^s0_zm\n"
      << "          ^s0_zb2:\n"
      << "            %s0_zbo = spirv.ShiftLeftLogical %s0_zb, %c7 : i32, i32\n"
      << "            %s0_zi = spirv.IAdd %s0_zbo, %tid : i32\n"
      << "            %s0_zp = spirv.AccessChain %sh[%s0_zi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %s0_zp, %c0 : i32\n"
      << "            %s0_zn = spirv.IAdd %s0_zb, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_b, %s0_zn : i32\n"
      << "            spirv.Branch ^s0_zh\n"
      << "          ^s0_zm:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s0_zd\n"
      << "        ^s0_zd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // 8 threads per bin (bin = tid>>3, sub = tid&7) sum 16 entries with 0 bank conflicts + ShuffleXor 4,2,1
      << "        %s0_bin = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "        %s0_sub = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "        %s0_bb = spirv.ShiftLeftLogical %s0_bin, %c7 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_sum, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_b, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^s0_rh\n"
      << "        ^s0_rh:\n"
      << "          %s0_rk = spirv.Load \"Function\" %v_b : i32\n"
      << "          %s0_rc = spirv.ULessThan %s0_rk, %c16 : i32\n"
      << "          spirv.BranchConditional %s0_rc, ^s0_rb, ^s0_rm\n"
      << "        ^s0_rb:\n"
      << "          %s0_rk8 = spirv.ShiftLeftLogical %s0_rk, %c3 : i32, i32\n"
      << "          %s0_rc0 = spirv.IAdd %s0_rk8, %s0_sub : i32\n"
      << "          %s0_ri = spirv.IAdd %s0_bb, %s0_rc0 : i32\n"
      << "          %s0_rp = spirv.AccessChain %sh[%s0_ri] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "          %s0_rv = spirv.Load \"Workgroup\" %s0_rp : i32\n"
      << "          %s0_rs0 = spirv.Load \"Function\" %v_sum : i32\n"
      << "          %s0_rs1 = spirv.IAdd %s0_rs0, %s0_rv : i32\n"
      << "          spirv.Store \"Function\" %v_sum, %s0_rs1 : i32\n"
      << "          %s0_rkn = spirv.IAdd %s0_rk, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_b, %s0_rkn : i32\n"
      << "          spirv.Branch ^s0_rh\n"
      << "        ^s0_rm:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %s0_ps = spirv.Load \"Function\" %v_sum : i32\n"
      << "        %s0_x4 = spirv.GroupNonUniformShuffleXor <Subgroup> %s0_ps, %c4 : i32, i32\n"
      << "        %s0_t4 = spirv.IAdd %s0_ps, %s0_x4 : i32\n"
      << "        %s0_x2 = spirv.GroupNonUniformShuffleXor <Subgroup> %s0_t4, %c2 : i32, i32\n"
      << "        %s0_t2 = spirv.IAdd %s0_t4, %s0_x2 : i32\n"
      << "        %s0_x1 = spirv.GroupNonUniformShuffleXor <Subgroup> %s0_t2, %c1 : i32, i32\n"
      << "        %s0_tot = spirv.IAdd %s0_t2, %s0_x1 : i32\n"
      << "        %s0_wr = spirv.IEqual %s0_sub, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s0_wr, ^s0_wb, ^s0_wd\n"
      << "        ^s0_wb:\n"
      << "          %s0_bm = spirv.IMul %s0_bin, %a8 : i32\n"
      << "          %s0_ho = spirv.IAdd %s0_bm, %wid : i32\n"
      << "          %s0_hp = spirv.AccessChain %b0_i32[%c0, %s0_ho] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %s0_hp, %s0_tot : i32\n"
      << "          spirv.Branch ^s0_wd\n"
      << "        ^s0_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s0_ret\n"
      << "      ^s0_ret:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_end\n"
      << "    ^not_sub0:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_sub1, ^sub1, ^sub2\n"
      // =====================================================================
      // sub_mode 1: streaming exclusive prefix scan over tile_hist[0..arg5-1]
      //   grid_x = 1, 1 barrier per 128 bins (double-banked), in-place safe!
      // =====================================================================
      << "      ^sub1:\n"
      << "        %s1_ok = spirv.IEqual %wid, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s1_ok, ^s1_go, ^s1_ret\n"
      << "        ^s1_go:\n"
      << "          spirv.Store \"Function\" %v_cur, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_carry, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s1_lh\n"
      << "          ^s1_lh:\n"
      << "            %s1_b = spirv.Load \"Function\" %v_cur : i32\n"
      << "            %s1_lc = spirv.ULessThan %s1_b, %a5 : i32\n"
      << "            spirv.BranchConditional %s1_lc, ^s1_lb, ^s1_lm\n"
      << "          ^s1_lb:\n"
      << "            %s1_idx = spirv.IAdd %s1_b, %tid : i32\n"
      << "            %s1_in = spirv.ULessThan %s1_idx, %a5 : i32\n"
      << "            spirv.Store \"Function\" %v_klo, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s1_in, ^s1_ld, ^s1_lde\n"
      << "            ^s1_ld:\n"
      << "              %s1_lp = spirv.AccessChain %b2_i32[%c0, %s1_idx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s1_lv = spirv.Load \"StorageBuffer\" %s1_lp : i32\n"
      << "              spirv.Store \"Function\" %v_klo, %s1_lv : i32\n"
      << "              spirv.Branch ^s1_lde\n"
      << "            ^s1_lde:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s1_val = spirv.Load \"Function\" %v_klo : i32\n";
  b210::emit_wave_scan_i32(out, "s1", "%s1_val", "%s1_winc", "%s1_wexc");
  out << "            %s1_bk = spirv.Load \"Function\" %v_bank : i32\n"
      << "            %s1_bo = spirv.ShiftLeftLogical %s1_bk, %c2 : i32, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_last_lane, ^s1_wl, ^s1_wle\n"
      << "            ^s1_wl:\n"
      << "              %s1_wi = spirv.IAdd %s1_bo, %warp_id : i32\n"
      << "              %s1_wp = spirv.AccessChain %sh[%s1_wi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %s1_wp, %s1_winc : i32\n"
      << "              spirv.Branch ^s1_wle\n"
      << "            ^s1_wle:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Store \"Function\" %v_wp, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_st, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_b, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^s1_wh\n"
      << "            ^s1_wh:\n"
      << "              %s1_wk = spirv.Load \"Function\" %v_b : i32\n"
      << "              %s1_wc = spirv.ULessThan %s1_wk, %num_warps : i32\n"
      << "              spirv.BranchConditional %s1_wc, ^s1_wb, ^s1_wm\n"
      << "            ^s1_wb:\n"
      << "              %s1_rwi = spirv.IAdd %s1_bo, %s1_wk : i32\n"
      << "              %s1_rwp = spirv.AccessChain %sh[%s1_rwi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              %s1_rwv = spirv.Load \"Workgroup\" %s1_rwp : i32\n"
      << "              %s1_lt = spirv.ULessThan %s1_wk, %warp_id : i32\n"
      << "              %s1_addw = spirv.Select %s1_lt, %s1_rwv, %c0 : i1, i32\n"
      << "              %s1_wp0 = spirv.Load \"Function\" %v_wp : i32\n"
      << "              %s1_wp1 = spirv.IAdd %s1_wp0, %s1_addw : i32\n"
      << "              spirv.Store \"Function\" %v_wp, %s1_wp1 : i32\n"
      << "              %s1_st0 = spirv.Load \"Function\" %v_st : i32\n"
      << "              %s1_st1 = spirv.IAdd %s1_st0, %s1_rwv : i32\n"
      << "              spirv.Store \"Function\" %v_st, %s1_st1 : i32\n"
      << "              %s1_wkn = spirv.IAdd %s1_wk, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_b, %s1_wkn : i32\n"
      << "              spirv.Branch ^s1_wh\n"
      << "            ^s1_wm:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s1_cry = spirv.Load \"Function\" %v_carry : i32\n"
      << "            %s1_wpv = spirv.Load \"Function\" %v_wp : i32\n"
      << "            %s1_stv = spirv.Load \"Function\" %v_st : i32\n"
      << "            %s1_o0 = spirv.IAdd %s1_cry, %s1_wpv : i32\n"
      << "            %s1_out = spirv.IAdd %s1_o0, %s1_wexc : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s1_in, ^s1_st, ^s1_ste\n"
      << "            ^s1_st:\n"
      << "              %s1_op = spirv.AccessChain %b0_i32[%c0, %s1_idx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s1_op, %s1_out : i32\n"
      << "              spirv.Branch ^s1_ste\n"
      << "            ^s1_ste:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s1_ncry = spirv.IAdd %s1_cry, %s1_stv : i32\n"
      << "            spirv.Store \"Function\" %v_carry, %s1_ncry : i32\n"
      << "            %s1_nbk = spirv.BitwiseXor %s1_bk, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_bank, %s1_nbk : i32\n"
      << "            %s1_bn = spirv.IAdd %s1_b, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_cur, %s1_bn : i32\n"
      << "            spirv.Branch ^s1_lh\n"
      << "          ^s1_lm:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s1_ret\n"
      << "        ^s1_ret:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s12_end\n"
      // =====================================================================
      // sub_mode 2: per-tile stable scatter with LDS slice sort -> 100% coalesced writes!
      //   shBuf[0..127]=KeyLo, [128..255]=KeyHi, [256..383]=ValLo, [384..511]=ValHi,
      //   [512..639]=Meta((d<<8)|rank), [640..671]=shBase[2][16], [672..703]=shWarp[2][4][4].
      // =====================================================================
      << "      ^sub2:\n"
      << "        %s2_ts = spirv.IMul %wid, %a9 : i32\n"
      << "        %s2_w0 = spirv.ULessThan %wid, %a8 : i32\n"
      << "        %s2_w1 = spirv.ULessThan %s2_ts, %a5 : i32\n"
      << "        %s2_ok = spirv.LogicalAnd %s2_w0, %s2_w1 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s2_ok, ^s2_go, ^s2_ret\n"
      << "        ^s2_go:\n"
      << "          %s2_te0 = spirv.IAdd %s2_ts, %a9 : i32\n"
      << "          %s2_tec = spirv.ULessThan %s2_te0, %a5 : i32\n"
      << "          %s2_te = spirv.Select %s2_tec, %s2_te0, %a5 : i1, i32\n"
      // Load initial tile_offsets[d * num_tiles + wid] into shBase[0][0..15]
      << "          %s2_t16 = spirv.ULessThan %tid, %c16 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s2_t16, ^s2_ib0, ^s2_ib0e\n"
      << "          ^s2_ib0:\n"
      << "            %s2_om = spirv.IMul %tid, %a8 : i32\n"
      << "            %s2_oi = spirv.IAdd %s2_om, %wid : i32\n"
      << "            %s2_op = spirv.AccessChain %b4_i32[%c0, %s2_oi] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %s2_ov = spirv.Load \"StorageBuffer\" %s2_op : i32\n"
      << "            %s2_bi = spirv.IAdd %c640, %tid : i32\n"
      << "            %s2_bp = spirv.AccessChain %sh[%s2_bi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %s2_bp, %s2_ov : i32\n"
      << "            spirv.Branch ^s2_ib0e\n"
      << "          ^s2_ib0e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_cur, %s2_ts : i32\n"
      << "          spirv.Store \"Function\" %v_bank, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s2_lh\n"
      << "          ^s2_lh:\n"
      << "            %s2_sb = spirv.Load \"Function\" %v_cur : i32\n"
      << "            %s2_lc = spirv.ULessThan %s2_sb, %s2_te : i32\n"
      << "            spirv.BranchConditional %s2_lc, ^s2_lb, ^s2_lm\n"
      << "          ^s2_lb:\n"
      << "            %s2_idx = spirv.IAdd %s2_sb, %tid : i32\n"
      << "            %s2_in = spirv.ULessThan %s2_idx, %s2_te : i32\n"
      << "            spirv.Store \"Function\" %v_klo, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_khi, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_vlo, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_vhi, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_dig, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2_in, ^s2_ld, ^s2_lde\n"
      << "            ^s2_ld:\n";
  emit_load_key_and_digit("s2", "%s2_idx", "%s2_d_unused");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_vals, ^s2_vl, ^s2_vle\n"
      << "              ^s2_vl:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %init_iota, ^s2_vio, ^s2_vrm\n"
      << "                ^s2_vio:\n"
      << "                  spirv.Store \"Function\" %v_vlo, %s2_idx : i32\n"
      << "                  spirv.Store \"Function\" %v_vhi, %c0 : i32\n"
      << "                  spirv.Branch ^s2_vme\n"
      << "                ^s2_vrm:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %val_i64, ^s2_v64, ^s2_v32\n"
      << "                  ^s2_v64:\n"
      << "                    %s2_vp64 = spirv.AccessChain %b3_v2i[%c0, %s2_idx] : "
      << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                    %s2_vv64 = spirv.Load \"StorageBuffer\" %s2_vp64 : vector<2xi32>\n"
      << "                    %s2_vl64 = spirv.CompositeExtract %s2_vv64[0 : i32] : vector<2xi32>\n"
      << "                    %s2_vh64 = spirv.CompositeExtract %s2_vv64[1 : i32] : vector<2xi32>\n"
      << "                    spirv.Store \"Function\" %v_vlo, %s2_vl64 : i32\n"
      << "                    spirv.Store \"Function\" %v_vhi, %s2_vh64 : i32\n"
      << "                    spirv.Branch ^s2_v64e\n"
      << "                  ^s2_v32:\n"
      << "                    %s2_vp32 = spirv.AccessChain %b3_i32[%c0, %s2_idx] : "
      << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s2_vv32 = spirv.Load \"StorageBuffer\" %s2_vp32 : i32\n"
      << "                    spirv.Store \"Function\" %v_vlo, %s2_vv32 : i32\n"
      << "                    spirv.Branch ^s2_v64e\n"
      << "                  ^s2_v64e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s2_vme\n"
      << "                ^s2_vme:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2_vle\n"
      << "              ^s2_vle:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_lde\n"
      << "            ^s2_lde:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Pack thread's 4-bit digit count into 4 u8x4 words (c0..c3), max count 128 < 256!
      << "            %s2_d = spirv.Load \"Function\" %v_dig : i32\n"
      << "            %s2_wb = spirv.ShiftRightLogical %s2_d, %c2 : i32, i32\n"
      << "            %s2_bi = spirv.BitwiseAnd %s2_d, %c3 : i32\n"
      << "            %s2_bsh = spirv.ShiftLeftLogical %s2_bi, %c3 : i32, i32\n"
      << "            %s2_one = spirv.Select %s2_in, %c1, %c0 : i1, i32\n"
      << "            %s2_bit = spirv.ShiftLeftLogical %s2_one, %s2_bsh : i32, i32\n"
      << "            %s2_mw0 = spirv.IEqual %s2_wb, %c0 : i32\n"
      << "            %s2_mw1 = spirv.IEqual %s2_wb, %c1 : i32\n"
      << "            %s2_mw2 = spirv.IEqual %s2_wb, %c2 : i32\n"
      << "            %s2_mw3 = spirv.IEqual %s2_wb, %c3 : i32\n"
      << "            %s2_c0 = spirv.Select %s2_mw0, %s2_bit, %c0 : i1, i32\n"
      << "            %s2_c1 = spirv.Select %s2_mw1, %s2_bit, %c0 : i1, i32\n"
      << "            %s2_c2 = spirv.Select %s2_mw2, %s2_bit, %c0 : i1, i32\n"
      << "            %s2_c3 = spirv.Select %s2_mw3, %s2_bit, %c0 : i1, i32\n";
  // Wave inclusive prefix scan on (c0..c3)
  emit_wscan("s2c0", "%s2_c0", "%s2_s0");
  emit_wscan("s2c1", "%s2_c1", "%s2_s1");
  emit_wscan("s2c2", "%s2_c2", "%s2_s2");
  emit_wscan("s2c3", "%s2_c3", "%s2_s3");
  out << "            %s2_bk = spirv.Load \"Function\" %v_bank : i32\n"
      << "            %s2_nbk = spirv.BitwiseXor %s2_bk, %c1 : i32\n"
      << "            %s2_bk16 = spirv.ShiftLeftLogical %s2_bk, %c4 : i32, i32\n"
      << "            %s2_nbk16 = spirv.ShiftLeftLogical %s2_nbk, %c4 : i32, i32\n"
      << "            %s2_wbase = spirv.IAdd %c672, %s2_bk16 : i32\n"
      // Last lane writes wave totals (s0..s3) to shWarp[bank][warp_id][0..3]
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_last_lane, ^s2_wl, ^s2_wle\n"
      << "            ^s2_wl:\n"
      << "              %s2_w4 = spirv.ShiftLeftLogical %warp_id, %c2 : i32, i32\n"
      << "              %s2_wo0 = spirv.IAdd %s2_wbase, %s2_w4 : i32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %s2_wi" << ks << " = spirv.IAdd %s2_wo0, %c" << ks << " : i32\n"
        << "              %s2_wp" << ks << " = spirv.AccessChain %sh[%s2_wi" << ks
        << "] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
        << b211::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %s2_wp" << ks << ", %s2_s" << ks << " : i32\n";
  }
  out << "              spirv.Branch ^s2_wle\n"
      << "            ^s2_wle:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Barrier #1: wait for all waves to publish shWarp[bank] (and prior slice reads to finish!)
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Compute warp prefix (wp0..wp3) and slice totals (tt0..tt3) across 0..num_warps-1
      << "            spirv.Store \"Function\" %v_wp0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_wp1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_wp2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_wp3, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_tt0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_tt1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_tt2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_tt3, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_b, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^s2_wh\n"
      << "            ^s2_wh:\n"
      << "              %s2_wk = spirv.Load \"Function\" %v_b : i32\n"
      << "              %s2_wc = spirv.ULessThan %s2_wk, %num_warps : i32\n"
      << "              spirv.BranchConditional %s2_wc, ^s2_wb, ^s2_wm\n"
      << "            ^s2_wb:\n"
      << "              %s2_lt = spirv.ULessThan %s2_wk, %warp_id : i32\n"
      << "              %s2_rk4 = spirv.ShiftLeftLogical %s2_wk, %c2 : i32, i32\n"
      << "              %s2_rb0 = spirv.IAdd %s2_wbase, %s2_rk4 : i32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %s2_ri" << ks << " = spirv.IAdd %s2_rb0, %c" << ks << " : i32\n"
        << "              %s2_rp" << ks << " = spirv.AccessChain %sh[%s2_ri" << ks
        << "] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
        << b211::kPWgI32 << "\n"
        << "              %s2_rv" << ks << " = spirv.Load \"Workgroup\" %s2_rp" << ks << " : i32\n"
        << "              %s2_aw" << ks << " = spirv.Select %s2_lt, %s2_rv" << ks
        << ", %c0 : i1, i32\n"
        << "              %s2_pw" << ks << " = spirv.Load \"Function\" %v_wp" << ks << " : i32\n"
        << "              %s2_nw" << ks << " = spirv.IAdd %s2_pw" << ks << ", %s2_aw" << ks
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_wp" << ks << ", %s2_nw" << ks << " : i32\n"
        << "              %s2_pt" << ks << " = spirv.Load \"Function\" %v_tt" << ks << " : i32\n"
        << "              %s2_nt" << ks << " = spirv.IAdd %s2_pt" << ks << ", %s2_rv" << ks
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_tt" << ks << ", %s2_nt" << ks << " : i32\n";
  }
  out << "              %s2_wkn = spirv.IAdd %s2_wk, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_b, %s2_wkn : i32\n"
      << "              spirv.Branch ^s2_wh\n"
      << "            ^s2_wm:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2_wp0 = spirv.Load \"Function\" %v_wp0 : i32\n"
      << "            %s2_wp1 = spirv.Load \"Function\" %v_wp1 : i32\n"
      << "            %s2_wp2 = spirv.Load \"Function\" %v_wp2 : i32\n"
      << "            %s2_wp3 = spirv.Load \"Function\" %v_wp3 : i32\n"
      << "            %s2_tt0 = spirv.Load \"Function\" %v_tt0 : i32\n"
      << "            %s2_tt1 = spirv.Load \"Function\" %v_tt1 : i32\n"
      << "            %s2_tt2 = spirv.Load \"Function\" %v_tt2 : i32\n"
      << "            %s2_tt3 = spirv.Load \"Function\" %v_tt3 : i32\n";
  // Compute SWAR byte sums g0=0, g1=sum(tt0), g2=g1+sum(tt1), g3=g2+sum(tt2)
  for (int k = 0; k < 3; ++k) {
    const std::string ks = std::to_string(k);
    out << "            %s2_ma" << ks << " = spirv.BitwiseAnd %s2_tt" << ks << ", %c_00ff00ff : i32\n"
        << "            %s2_ms" << ks << " = spirv.ShiftRightLogical %s2_tt" << ks
        << ", %c8 : i32, i32\n"
        << "            %s2_mb" << ks << " = spirv.BitwiseAnd %s2_ms" << ks << ", %c_00ff00ff : i32\n"
        << "            %s2_mc" << ks << " = spirv.IAdd %s2_ma" << ks << ", %s2_mb" << ks
        << " : i32\n"
        << "            %s2_md" << ks << " = spirv.BitwiseAnd %s2_mc" << ks << ", %c_ffff : i32\n"
        << "            %s2_me" << ks << " = spirv.ShiftRightLogical %s2_mc" << ks
        << ", %c16 : i32, i32\n"
        << "            %s2_sw" << ks << " = spirv.IAdd %s2_md" << ks << ", %s2_me" << ks
        << " : i32\n";
  }
  out << "            %s2_g2 = spirv.IAdd %s2_sw0, %s2_sw1 : i32\n"
      << "            %s2_g3 = spirv.IAdd %s2_g2, %s2_sw2 : i32\n"
      // Select word for thread's digit -> compute slice_bin_off & in_slice_rank in registers!
      << "            %s2_g01 = spirv.Select %s2_mw1, %s2_sw0, %c0 : i1, i32\n"
      << "            %s2_g02 = spirv.Select %s2_mw2, %s2_g2, %s2_g01 : i1, i32\n"
      << "            %s2_gw = spirv.Select %s2_mw3, %s2_g3, %s2_g02 : i1, i32\n"
      << "            %s2_ts01 = spirv.Select %s2_mw1, %s2_tt1, %s2_tt0 : i1, i32\n"
      << "            %s2_ts02 = spirv.Select %s2_mw2, %s2_tt2, %s2_ts01 : i1, i32\n"
      << "            %s2_tw = spirv.Select %s2_mw3, %s2_tt3, %s2_ts02 : i1, i32\n"
      // Exclusive within-word byte prefix: (tw<<8) + (tw<<16) + (tw<<24) (0 carry, max 128!)
      << "            %s2_e8 = spirv.ShiftLeftLogical %s2_tw, %c8 : i32, i32\n"
      << "            %s2_e16 = spirv.ShiftLeftLogical %s2_tw, %c16 : i32, i32\n"
      << "            %s2_e24 = spirv.ShiftLeftLogical %s2_tw, %c24 : i32, i32\n"
      << "            %s2_e01 = spirv.IAdd %s2_e8, %s2_e16 : i32\n"
      << "            %s2_ew = spirv.IAdd %s2_e01, %s2_e24 : i32\n"
      << "            %s2_ews = spirv.ShiftRightLogical %s2_ew, %s2_bsh : i32, i32\n"
      << "            %s2_ewb = spirv.BitwiseAnd %s2_ews, %c255 : i32\n"
      << "            %s2_sbo = spirv.IAdd %s2_gw, %s2_ewb : i32\n"
      // In-slice rank = (((wp_w + s_w) >> bsh) & 255) - 1
      << "            %s2_wps0 = spirv.Select %s2_mw1, %s2_wp1, %s2_wp0 : i1, i32\n"
      << "            %s2_wps1 = spirv.Select %s2_mw2, %s2_wp2, %s2_wps0 : i1, i32\n"
      << "            %s2_wpw = spirv.Select %s2_mw3, %s2_wp3, %s2_wps1 : i1, i32\n"
      << "            %s2_ss0 = spirv.Select %s2_mw1, %s2_s1, %s2_s0 : i1, i32\n"
      << "            %s2_ss1 = spirv.Select %s2_mw2, %s2_s2, %s2_ss0 : i1, i32\n"
      << "            %s2_swv = spirv.Select %s2_mw3, %s2_s3, %s2_ss1 : i1, i32\n"
      << "            %s2_rk0 = spirv.IAdd %s2_wpw, %s2_swv : i32\n"
      << "            %s2_rk1 = spirv.ShiftRightLogical %s2_rk0, %s2_bsh : i32, i32\n"
      << "            %s2_rk2 = spirv.BitwiseAnd %s2_rk1, %c255 : i32\n"
      << "            %s2_rank = spirv.ISub %s2_rk2, %c1 : i32\n"
      << "            %s2_lpos = spirv.IAdd %s2_sbo, %s2_rank : i32\n"
      // Scatter into LDS at local_pos (digits grouped contiguously for coalesced global writes!)
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2_in, ^s2_sc, ^s2_sce\n"
      << "            ^s2_sc:\n"
      << "              %s2_sklo = spirv.Load \"Function\" %v_klo : i32\n"
      << "              %s2_pkl = spirv.AccessChain %sh[%s2_lpos] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %s2_pkl, %s2_sklo : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %k_is64, ^s2_skh, ^s2_skhe\n"
      << "              ^s2_skh:\n"
      << "                %s2_skhi = spirv.Load \"Function\" %v_khi : i32\n"
      << "                %s2_ikh = spirv.IAdd %c128, %s2_lpos : i32\n"
      << "                %s2_pkh = spirv.AccessChain %sh[%s2_ikh] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                spirv.Store \"Workgroup\" %s2_pkh, %s2_skhi : i32\n"
      << "                spirv.Branch ^s2_skhe\n"
      << "              ^s2_skhe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_vals, ^s2_sv, ^s2_sve\n"
      << "              ^s2_sv:\n"
      << "                %s2_svlo = spirv.Load \"Function\" %v_vlo : i32\n"
      << "                %s2_ivl = spirv.IAdd %c256, %s2_lpos : i32\n"
      << "                %s2_pvl = spirv.AccessChain %sh[%s2_ivl] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                spirv.Store \"Workgroup\" %s2_pvl, %s2_svlo : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %val_i64, ^s2_svh, ^s2_svhe\n"
      << "                ^s2_svh:\n"
      << "                  %s2_svhi = spirv.Load \"Function\" %v_vhi : i32\n"
      << "                  %s2_ivh = spirv.IAdd %c384, %s2_lpos : i32\n"
      << "                  %s2_pvh = spirv.AccessChain %sh[%s2_ivh] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                  spirv.Store \"Workgroup\" %s2_pvh, %s2_svhi : i32\n"
      << "                  spirv.Branch ^s2_svhe\n"
      << "                ^s2_svhe:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2_sve\n"
      << "              ^s2_sve:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %s2_dsh = spirv.ShiftLeftLogical %s2_d, %c8 : i32, i32\n"
      << "              %s2_meta = spirv.BitwiseOr %s2_dsh, %s2_rank : i32\n"
      << "              %s2_im = spirv.IAdd %c512, %s2_lpos : i32\n"
      << "              %s2_pm = spirv.AccessChain %sh[%s2_im] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %s2_pm, %s2_meta : i32\n"
      << "              spirv.Branch ^s2_sce\n"
      << "            ^s2_sce:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Update shBase[nbank][0..15] = shBase[bank][0..15] + slice_count[0..15]
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2_t16, ^s2_ub, ^s2_ube\n"
      << "            ^s2_ub:\n"
      << "              %s2_twb = spirv.ShiftRightLogical %tid, %c2 : i32, i32\n"
      << "              %s2_tbi = spirv.BitwiseAnd %tid, %c3 : i32\n"
      << "              %s2_tsh = spirv.ShiftLeftLogical %s2_tbi, %c3 : i32, i32\n"
      << "              %s2_t1 = spirv.IEqual %s2_twb, %c1 : i32\n"
      << "              %s2_t2 = spirv.IEqual %s2_twb, %c2 : i32\n"
      << "              %s2_t3 = spirv.IEqual %s2_twb, %c3 : i32\n"
      << "              %s2_tu0 = spirv.Select %s2_t1, %s2_tt1, %s2_tt0 : i1, i32\n"
      << "              %s2_tu1 = spirv.Select %s2_t2, %s2_tt2, %s2_tu0 : i1, i32\n"
      << "              %s2_tuw = spirv.Select %s2_t3, %s2_tt3, %s2_tu1 : i1, i32\n"
      << "              %s2_tus = spirv.ShiftRightLogical %s2_tuw, %s2_tsh : i32, i32\n"
      << "              %s2_cnt = spirv.BitwiseAnd %s2_tus, %c255 : i32\n"
      << "              %s2_ob0 = spirv.IAdd %c640, %s2_bk16 : i32\n"
      << "              %s2_obi = spirv.IAdd %s2_ob0, %tid : i32\n"
      << "              %s2_obp = spirv.AccessChain %sh[%s2_obi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              %s2_obv = spirv.Load \"Workgroup\" %s2_obp : i32\n"
      << "              %s2_nbv = spirv.IAdd %s2_obv, %s2_cnt : i32\n"
      << "              %s2_nb0 = spirv.IAdd %c640, %s2_nbk16 : i32\n"
      << "              %s2_nbi = spirv.IAdd %s2_nb0, %tid : i32\n"
      << "              %s2_nbp = spirv.AccessChain %sh[%s2_nbi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %s2_nbp, %s2_nbv : i32\n"
      << "              spirv.Branch ^s2_ube\n"
      << "            ^s2_ube:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Barrier #2: all threads published LDS sorted slice + shBase[nbank]
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Coalesced global write-back from LDS[tid]!
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2_in, ^s2_wb2, ^s2_wbe2\n"
      << "            ^s2_wb2:\n"
      << "              %s2_rm_i = spirv.IAdd %c512, %tid : i32\n"
      << "              %s2_rm_p = spirv.AccessChain %sh[%s2_rm_i] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              %s2_rm = spirv.Load \"Workgroup\" %s2_rm_p : i32\n"
      << "              %s2_od = spirv.ShiftRightLogical %s2_rm, %c8 : i32, i32\n"
      << "              %s2_or = spirv.BitwiseAnd %s2_rm, %c255 : i32\n"
      << "              %s2_gb0 = spirv.IAdd %c640, %s2_bk16 : i32\n"
      << "              %s2_gbi = spirv.IAdd %s2_gb0, %s2_od : i32\n"
      << "              %s2_gbp = spirv.AccessChain %sh[%s2_gbi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              %s2_gb = spirv.Load \"Workgroup\" %s2_gbp : i32\n"
      << "              %s2_dst = spirv.IAdd %s2_gb, %s2_or : i32\n"
      << "              %s2_oklp = spirv.AccessChain %sh[%tid] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "              %s2_okl = spirv.Load \"Workgroup\" %s2_oklp : i32\n"
      // Store dst_key by width
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %k_is64, ^s2_wk64, ^s2_wkn64\n"
      << "              ^s2_wk64:\n"
      << "                %s2_okhi = spirv.IAdd %c128, %tid : i32\n"
      << "                %s2_okhp = spirv.AccessChain %sh[%s2_okhi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                %s2_okh = spirv.Load \"Workgroup\" %s2_okhp : i32\n"
      << "                %s2_okv = spirv.CompositeConstruct %s2_okl, %s2_okh : (i32, i32) -> vector<2xi32>\n"
      << "                %s2_dk64 = spirv.AccessChain %b0_v2i[%c0, %s2_dst] : "
      << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dk64, %s2_okv : vector<2xi32>\n"
      << "                spirv.Branch ^s2_wke\n"
      << "              ^s2_wkn64:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %k_is32, ^s2_wk32, ^s2_wksm\n"
      << "                ^s2_wk32:\n"
      << "                  %s2_dk32 = spirv.AccessChain %b0_i32[%c0, %s2_dst] : "
      << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %s2_dk32, %s2_okl : i32\n"
      << "                  spirv.Branch ^s2_wksme\n"
      << "                ^s2_wksm:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %k_isu8, ^s2_wk8, ^s2_wk16\n"
      << "                  ^s2_wk8:\n"
      << "                    %s2_ok8 = spirv.UConvert %s2_okl : i32 to i8\n"
      << "                    %s2_dk8 = spirv.AccessChain %b0_i8[%c0, %s2_dst] : "
      << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %s2_dk8, %s2_ok8 : i8\n"
      << "                    spirv.Branch ^s2_wk8e\n"
      << "                  ^s2_wk16:\n"
      << "                    %s2_ok16 = spirv.UConvert %s2_okl : i32 to i16\n"
      << "                    %s2_dk16 = spirv.AccessChain %b0_i16[%c0, %s2_dst] : "
      << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %s2_dk16, %s2_ok16 : i16\n"
      << "                    spirv.Branch ^s2_wk8e\n"
      << "                  ^s2_wk8e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s2_wksme\n"
      << "                ^s2_wksme:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2_wke\n"
      << "              ^s2_wke:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Store dst_val if has_vals
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_vals, ^s2_wv, ^s2_wve\n"
      << "              ^s2_wv:\n"
      << "                %s2_ovli = spirv.IAdd %c256, %tid : i32\n"
      << "                %s2_ovlp = spirv.AccessChain %sh[%s2_ovli] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                %s2_ovl = spirv.Load \"Workgroup\" %s2_ovlp : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %val_i64, ^s2_wv64, ^s2_wv32\n"
      << "                ^s2_wv64:\n"
      << "                  %s2_ovhi = spirv.IAdd %c384, %tid : i32\n"
      << "                  %s2_ovhp = spirv.AccessChain %sh[%s2_ovhi] : !spirv.ptr<!spirv.array<2048 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "                  %s2_ovh = spirv.Load \"Workgroup\" %s2_ovhp : i32\n"
      << "                  %s2_ovv = spirv.CompositeConstruct %s2_ovl, %s2_ovh : (i32, i32) -> vector<2xi32>\n"
      << "                  %s2_dv64 = spirv.AccessChain %b1_v2i[%c0, %s2_dst] : "
      << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %s2_dv64, %s2_ovv : vector<2xi32>\n"
      << "                  spirv.Branch ^s2_wv64e\n"
      << "                ^s2_wv32:\n"
      << "                  %s2_dv32 = spirv.AccessChain %b1_i32[%c0, %s2_dst] : "
      << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %s2_dv32, %s2_ovl : i32\n"
      << "                  spirv.Branch ^s2_wv64e\n"
      << "                ^s2_wv64e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2_wve\n"
      << "              ^s2_wve:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_wbe2\n"
      << "            ^s2_wbe2:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Store \"Function\" %v_bank, %s2_nbk : i32\n"
      << "            %s2_nsb = spirv.IAdd %s2_sb, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_cur, %s2_nsb : i32\n"
      << "            spirv.Branch ^s2_lh\n"
      << "          ^s2_lm:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s2_ret\n"
      << "        ^s2_ret:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s12_end\n"
      << "      ^s12_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_end\n"
      << "    ^sub_end:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @__builtin_var_SubgroupLocalInvocationId__, @shBuf, "
      << "@arg0, @arg0_v2i, @arg0_i16, @arg0_i8, @arg1, @arg1_v2i, "
      << "@arg2, @arg2_v2i, @arg2_i16, @arg2_i8, @arg3, @arg3_v2i, @arg4, "
      << "@arg5, @arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #203: metaflux_general_logical_bitwise
//   15 params = 3 SSBO (arg0 W, arg1..2 R) + 12 PushConstant (48 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b214_logical_bitwise_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 3U; ++i) {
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
  for (std::size_t i = 3U; i < 15U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Emit exact 32-bit arithmetic op (8=lshift, 9=rshift, 10=div_floor, 11=div_trunc,
  // 12=remainder, 13=fmod, 14=mul, 15=add_or_fill) matching PyTorch & mode 9!
  auto emit_arith32 = [&](const std::string& tag, const std::string& al, const std::string& bl,
                          const std::string& out_r) {
    out << "            %a32_lok_" << tag << " = spirv.ULessThan " << bl << ", %c32 : i32\n"
        << "            %a32_ls_" << tag << " = spirv.Select %a32_lok_" << tag << ", " << bl
        << ", %c0 : i1, i32\n"
        << "            %a32_lv0_" << tag << " = spirv.ShiftLeftLogical " << al << ", %a32_ls_"
        << tag << " : i32, i32\n"
        << "            %a32_v8_" << tag << " = spirv.Select %a32_lok_" << tag << ", %a32_lv0_"
        << tag << ", %c0 : i1, i32\n"
        << "            %a32_rlt_" << tag << " = spirv.SLessThan " << bl << ", %c0 : i32\n"
        << "            %a32_rge_" << tag << " = spirv.SGreaterThanEqual " << bl << ", %c32 : i32\n"
        << "            %a32_rs0_" << tag << " = spirv.Select %a32_rlt_" << tag << ", %c0, " << bl
        << " : i1, i32\n"
        << "            %a32_rs1_" << tag << " = spirv.Select %a32_rge_" << tag << ", %c31, %a32_rs0_"
        << tag << " : i1, i32\n"
        << "            %a32_v9s_" << tag << " = spirv.ShiftRightArithmetic " << al
        << ", %a32_rs1_" << tag << " : i32, i32\n"
        << "            %a32_v9u0_" << tag << " = spirv.ShiftRightLogical " << al << ", %a32_ls_"
        << tag << " : i32, i32\n"
        << "            %a32_v9u_" << tag << " = spirv.Select %a32_lok_" << tag << ", %a32_v9u0_"
        << tag << ", %c0 : i1, i32\n"
        << "            %a32_v9_" << tag << " = spirv.Select %is_uns, %a32_v9u_" << tag
        << ", %a32_v9s_" << tag << " : i1, i32\n"
        << "            %a32_v14_" << tag << " = spirv.IMul " << al << ", " << bl << " : i32\n"
        << "            %a32_add_" << tag << " = spirv.IAdd " << al << ", " << bl << " : i32\n"
        << "            %a32_v15_" << tag << " = spirv.Select %any_sc, %a12, %a32_add_" << tag
        << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_t0, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %op_is_divrem, ^d32_" << tag << ", ^nd32_" << tag
        << "\n"
        << "            ^d32_" << tag << ":\n"
        << "              %a32_bnz_" << tag << " = spirv.INotEqual " << bl << ", %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_uns, ^du32_" << tag << ", ^ds32_" << tag
        << "\n"
        << "              ^du32_" << tag << ":\n"
        << "                %u32_bs_" << tag << " = spirv.Select %a32_bnz_" << tag << ", " << bl
        << ", %c1 : i1, i32\n"
        << "                %u32_q_" << tag << " = spirv.UDiv " << al << ", %u32_bs_" << tag
        << " : i32\n"
        << "                %u32_r_" << tag << " = spirv.UMod " << al << ", %u32_bs_" << tag
        << " : i32\n"
        << "                %u32_v_" << tag << " = spirv.Select %op_is_div, %u32_q_" << tag
        << ", %u32_r_" << tag << " : i1, i32\n"
        << "                %u32_o_" << tag << " = spirv.Select %a32_bnz_" << tag << ", %u32_v_"
        << tag << ", %c0 : i1, i32\n"
        << "                spirv.Store \"Function\" %v_t0, %u32_o_" << tag << " : i32\n"
        << "                spirv.Branch ^d32e_" << tag << "\n"
        << "              ^ds32_" << tag << ":\n"
        << "                %s32_am_" << tag << " = spirv.IEqual " << al << ", %c_min32 : i32\n"
        << "                %s32_bm_" << tag << " = spirv.IEqual " << bl << ", %c_m1 : i32\n"
        << "                %s32_ov_" << tag << " = spirv.LogicalAnd %s32_am_" << tag << ", %s32_bm_"
        << tag << " : i1\n"
        << "                %s32_nov_" << tag << " = spirv.LogicalNot %s32_ov_" << tag << " : i1\n"
        << "                %s32_dok_" << tag << " = spirv.LogicalAnd %a32_bnz_" << tag
        << ", %s32_nov_" << tag << " : i1\n"
        << "                %s32_bs_" << tag << " = spirv.Select %s32_dok_" << tag << ", " << bl
        << ", %c1 : i1, i32\n"
        << "                %s32_q0_" << tag << " = spirv.SDiv " << al << ", %s32_bs_" << tag
        << " : i32\n"
        << "                %s32_r0_" << tag << " = spirv.SRem " << al << ", %s32_bs_" << tag
        << " : i32\n"
        << "                %s32_qt0_" << tag << " = spirv.Select %s32_ov_" << tag
        << ", %c_min32, %s32_q0_" << tag << " : i1, i32\n"
        << "                %s32_v11_" << tag << " = spirv.Select %a32_bnz_" << tag << ", %s32_qt0_"
        << tag << ", %c0 : i1, i32\n"
        << "                %s32_rnz_" << tag << " = spirv.INotEqual %s32_r0_" << tag
        << ", %c0 : i32\n"
        << "                %s32_axb_" << tag << " = spirv.BitwiseXor " << al << ", %s32_bs_"
        << tag << " : i32\n"
        << "                %s32_dsg_" << tag << " = spirv.SLessThan %s32_axb_" << tag
        << ", %c0 : i32\n"
        << "                %s32_f0_" << tag << " = spirv.LogicalAnd %s32_rnz_" << tag
        << ", %s32_dsg_" << tag << " : i1\n"
        << "                %s32_fl_" << tag << " = spirv.LogicalAnd %s32_f0_" << tag
        << ", %s32_dok_" << tag << " : i1\n"
        << "                %s32_qm1_" << tag << " = spirv.ISub %s32_v11_" << tag << ", %c1 : i32\n"
        << "                %s32_v10_" << tag << " = spirv.Select %s32_fl_" << tag << ", %s32_qm1_"
        << tag << ", %s32_v11_" << tag << " : i1, i32\n"
        << "                %s32_v13_" << tag << " = spirv.Select %s32_dok_" << tag << ", %s32_r0_"
        << tag << ", %c0 : i1, i32\n"
        << "                %s32_rpb_" << tag << " = spirv.IAdd %s32_v13_" << tag << ", " << bl
        << " : i32\n"
        << "                %s32_v12_" << tag << " = spirv.Select %s32_fl_" << tag << ", %s32_rpb_"
        << tag << ", %s32_v13_" << tag << " : i1, i32\n"
        << "                %s32_d_" << tag << " = spirv.Select %op_is10, %s32_v10_" << tag
        << ", %s32_v11_" << tag << " : i1, i32\n"
        << "                %s32_m_" << tag << " = spirv.Select %op_is12, %s32_v12_" << tag
        << ", %s32_v13_" << tag << " : i1, i32\n"
        << "                %s32_res_" << tag << " = spirv.Select %op_is_div, %s32_d_" << tag
        << ", %s32_m_" << tag << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_t0, %s32_res_" << tag << " : i32\n"
        << "                spirv.Branch ^d32e_" << tag << "\n"
        << "              ^d32e_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^a32d_" << tag << "\n"
        << "            ^nd32_" << tag << ":\n"
        << "              %a32_mf_" << tag << " = spirv.Select %op_is15, %a32_v15_" << tag
        << ", %a32_v14_" << tag << " : i1, i32\n"
        << "              %a32_sh_" << tag << " = spirv.Select %op_is8, %a32_v8_" << tag
        << ", %a32_v9_" << tag << " : i1, i32\n"
        << "              %a32_nd_" << tag << " = spirv.Select %op_is_sh, %a32_sh_" << tag
        << ", %a32_mf_" << tag << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_t0, %a32_nd_" << tag << " : i32\n"
        << "              spirv.Branch ^a32d_" << tag << "\n"
        << "            ^a32d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_r << " = spirv.Load \"Function\" %v_t0 : i32\n";
  };

  // Emit exact 0-Int64-cap 64-bit arithmetic op (8..15) storing result to (%v_rl, %v_rh)!
  auto emit_arith64 = [&](const std::string& tag, const std::string& al, const std::string& ah,
                          const std::string& bl, const std::string& bh) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %op_is_sh, ^s64_" << tag << ", ^ns64_" << tag
        << "\n"
        << "            ^s64_" << tag << ":\n"
        << "              %s64_bhz_" << tag << " = spirv.IEqual " << bh << ", %c0 : i32\n"
        << "              %s64_bl64_" << tag << " = spirv.ULessThan " << bl << ", %c64 : i32\n"
        << "              %s64_ok_" << tag << " = spirv.LogicalAnd %s64_bhz_" << tag
        << ", %s64_bl64_" << tag << " : i1\n"
        << "              %s64_sh0_" << tag << " = spirv.IEqual " << bl << ", %c0 : i32\n"
        << "              %s64_lt32_" << tag << " = spirv.ULessThan " << bl << ", %c32 : i32\n"
        << "              %s64_s31_" << tag << " = spirv.BitwiseAnd " << bl << ", %c31 : i32\n"
        << "              %s64_snz_" << tag << " = spirv.Select %s64_sh0_" << tag
        << ", %c1, %s64_s31_" << tag << " : i1, i32\n"
        << "              %s64_inv_" << tag << " = spirv.ISub %c32, %s64_snz_" << tag << " : i32\n"
        << "              %s64_sfs_" << tag << " = spirv.ShiftRightArithmetic " << ah
        << ", %c31 : i32, i32\n"
        << "              %s64_sf_" << tag << " = spirv.Select %is_uns, %c0, %s64_sfs_" << tag
        << " : i1, i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %op_is8, ^l64_" << tag << ", ^r64_" << tag
        << "\n"
        << "              ^l64_" << tag << ":\n"
        << "                %l64_ll1_" << tag << " = spirv.ShiftLeftLogical " << al
        << ", %s64_s31_" << tag << " : i32, i32\n"
        << "                %l64_lh1a_" << tag << " = spirv.ShiftLeftLogical " << ah
        << ", %s64_s31_" << tag << " : i32, i32\n"
        << "                %l64_lh1b_" << tag << " = spirv.ShiftRightLogical " << al
        << ", %s64_inv_" << tag << " : i32, i32\n"
        << "                %l64_lh1_" << tag << " = spirv.BitwiseOr %l64_lh1a_" << tag
        << ", %l64_lh1b_" << tag << " : i32\n"
        << "                %l64_la_" << tag << " = spirv.Select %s64_lt32_" << tag
        << ", %l64_ll1_" << tag << ", %c0 : i1, i32\n"
        << "                %l64_ha_" << tag << " = spirv.Select %s64_lt32_" << tag
        << ", %l64_lh1_" << tag << ", %l64_ll1_" << tag << " : i1, i32\n"
        << "                %l64_lb_" << tag << " = spirv.Select %s64_sh0_" << tag << ", " << al
        << ", %l64_la_" << tag << " : i1, i32\n"
        << "                %l64_hb_" << tag << " = spirv.Select %s64_sh0_" << tag << ", " << ah
        << ", %l64_ha_" << tag << " : i1, i32\n"
        << "                %l64_lc_" << tag << " = spirv.Select %s64_ok_" << tag << ", %l64_lb_"
        << tag << ", %c0 : i1, i32\n"
        << "                %l64_hc_" << tag << " = spirv.Select %s64_ok_" << tag << ", %l64_hb_"
        << tag << ", %c0 : i1, i32\n"
        << "                spirv.Store \"Function\" %v_rl, %l64_lc_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_rh, %l64_hc_" << tag << " : i32\n"
        << "                spirv.Branch ^lr64d_" << tag << "\n"
        << "              ^r64_" << tag << ":\n"
        << "                %r64_la_" << tag << " = spirv.ShiftRightLogical " << al << ", %s64_s31_"
        << tag << " : i32, i32\n"
        << "                %r64_lb_" << tag << " = spirv.ShiftLeftLogical " << ah << ", %s64_inv_"
        << tag << " : i32, i32\n"
        << "                %r64_l1_" << tag << " = spirv.BitwiseOr %r64_la_" << tag << ", %r64_lb_"
        << tag << " : i32\n"
        << "                %r64_hs_" << tag << " = spirv.ShiftRightArithmetic " << ah
        << ", %s64_s31_" << tag << " : i32, i32\n"
        << "                %r64_hu_" << tag << " = spirv.ShiftRightLogical " << ah << ", %s64_s31_"
        << tag << " : i32, i32\n"
        << "                %r64_h1_" << tag << " = spirv.Select %is_uns, %r64_hu_" << tag
        << ", %r64_hs_" << tag << " : i1, i32\n"
        << "                %r64_ra_" << tag << " = spirv.Select %s64_lt32_" << tag << ", %r64_l1_"
        << tag << ", %r64_h1_" << tag << " : i1, i32\n"
        << "                %r64_ha_" << tag << " = spirv.Select %s64_lt32_" << tag << ", %r64_h1_"
        << tag << ", %s64_sf_" << tag << " : i1, i32\n"
        << "                %r64_rb_" << tag << " = spirv.Select %s64_sh0_" << tag << ", " << al
        << ", %r64_ra_" << tag << " : i1, i32\n"
        << "                %r64_hb_" << tag << " = spirv.Select %s64_sh0_" << tag << ", " << ah
        << ", %r64_ha_" << tag << " : i1, i32\n"
        << "                %r64_bn_" << tag << " = spirv.SLessThan " << bh << ", %c0 : i32\n"
        << "                %r64_bns_" << tag << " = spirv.LogicalAnd %r64_bn_" << tag
        << ", %not_uns : i1\n"
        << "                %r64_rd_" << tag << " = spirv.Select %r64_bns_" << tag << ", " << al
        << ", %s64_sf_" << tag << " : i1, i32\n"
        << "                %r64_hd_" << tag << " = spirv.Select %r64_bns_" << tag << ", " << ah
        << ", %s64_sf_" << tag << " : i1, i32\n"
        << "                %r64_rc_" << tag << " = spirv.Select %s64_ok_" << tag << ", %r64_rb_"
        << tag << ", %r64_rd_" << tag << " : i1, i32\n"
        << "                %r64_hc_" << tag << " = spirv.Select %s64_ok_" << tag << ", %r64_hb_"
        << tag << ", %r64_hd_" << tag << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_rl, %r64_rc_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_rh, %r64_hc_" << tag << " : i32\n"
        << "                spirv.Branch ^lr64d_" << tag << "\n"
        << "              ^lr64d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^a64d_" << tag << "\n"
        << "            ^ns64_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %op_is_mf, ^mf64_" << tag << ", ^dv64_" << tag
        << "\n"
        << "              ^mf64_" << tag << ":\n"
        // Exact 16-bit split i64 mul + exact carry i64 add/fill (0 Int64 cap!)
        << "                %m64_a0_" << tag << " = spirv.BitwiseAnd " << al << ", %c_ffff : i32\n"
        << "                %m64_a1_" << tag << " = spirv.ShiftRightLogical " << al
        << ", %c16 : i32, i32\n"
        << "                %m64_b0_" << tag << " = spirv.BitwiseAnd " << bl << ", %c_ffff : i32\n"
        << "                %m64_b1_" << tag << " = spirv.ShiftRightLogical " << bl
        << ", %c16 : i32, i32\n"
        << "                %m64_p00_" << tag << " = spirv.IMul %m64_a0_" << tag << ", %m64_b0_"
        << tag << " : i32\n"
        << "                %m64_p01_" << tag << " = spirv.IMul %m64_a0_" << tag << ", %m64_b1_"
        << tag << " : i32\n"
        << "                %m64_p10_" << tag << " = spirv.IMul %m64_a1_" << tag << ", %m64_b0_"
        << tag << " : i32\n"
        << "                %m64_p11_" << tag << " = spirv.IMul %m64_a1_" << tag << ", %m64_b1_"
        << tag << " : i32\n"
        << "                %m64_p00h_" << tag << " = spirv.ShiftRightLogical %m64_p00_" << tag
        << ", %c16 : i32, i32\n"
        << "                %m64_p01l_" << tag << " = spirv.BitwiseAnd %m64_p01_" << tag
        << ", %c_ffff : i32\n"
        << "                %m64_p10l_" << tag << " = spirv.BitwiseAnd %m64_p10_" << tag
        << ", %c_ffff : i32\n"
        << "                %m64_m0_" << tag << " = spirv.IAdd %m64_p00h_" << tag << ", %m64_p01l_"
        << tag << " : i32\n"
        << "                %m64_m1_" << tag << " = spirv.IAdd %m64_m0_" << tag << ", %m64_p10l_"
        << tag << " : i32\n"
        << "                %m64_mh_" << tag << " = spirv.ShiftRightLogical %m64_m1_" << tag
        << ", %c16 : i32, i32\n"
        << "                %m64_p01h_" << tag << " = spirv.ShiftRightLogical %m64_p01_" << tag
        << ", %c16 : i32, i32\n"
        << "                %m64_p10h_" << tag << " = spirv.ShiftRightLogical %m64_p10_" << tag
        << ", %c16 : i32, i32\n"
        << "                %m64_u0_" << tag << " = spirv.IAdd %m64_p11_" << tag << ", %m64_p01h_"
        << tag << " : i32\n"
        << "                %m64_u1_" << tag << " = spirv.IAdd %m64_u0_" << tag << ", %m64_p10h_"
        << tag << " : i32\n"
        << "                %m64_u2_" << tag << " = spirv.IAdd %m64_u1_" << tag << ", %m64_mh_"
        << tag << " : i32\n"
        << "                %m64_cr0_" << tag << " = spirv.IMul " << al << ", " << bh << " : i32\n"
        << "                %m64_cr1_" << tag << " = spirv.IMul " << ah << ", " << bl << " : i32\n"
        << "                %m64_h0_" << tag << " = spirv.IAdd %m64_u2_" << tag << ", %m64_cr0_"
        << tag << " : i32\n"
        << "                %m64_mulh_" << tag << " = spirv.IAdd %m64_h0_" << tag << ", %m64_cr1_"
        << tag << " : i32\n"
        << "                %m64_mull_" << tag << " = spirv.IMul " << al << ", " << bl << " : i32\n"
        << "                %m64_adl_" << tag << " = spirv.IAdd " << al << ", " << bl << " : i32\n"
        << "                %m64_cy_" << tag << " = spirv.ULessThan %m64_adl_" << tag << ", " << al
        << " : i32\n"
        << "                %m64_cyi_" << tag << " = spirv.Select %m64_cy_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %m64_adh0_" << tag << " = spirv.IAdd " << ah << ", " << bh << " : i32\n"
        << "                %m64_adh_" << tag << " = spirv.IAdd %m64_adh0_" << tag << ", %m64_cyi_"
        << tag << " : i32\n"
        << "                %m64_o15l_" << tag << " = spirv.Select %any_sc, %a12, %m64_adl_" << tag
        << " : i1, i32\n"
        << "                %m64_o15h_" << tag << " = spirv.Select %any_sc, %a13, %m64_adh_" << tag
        << " : i1, i32\n"
        << "                %m64_ol_" << tag << " = spirv.Select %op_is15, %m64_o15l_" << tag
        << ", %m64_mull_" << tag << " : i1, i32\n"
        << "                %m64_oh_" << tag << " = spirv.Select %op_is15, %m64_o15h_" << tag
        << ", %m64_mulh_" << tag << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_rl, %m64_ol_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_rh, %m64_oh_" << tag << " : i32\n"
        << "                spirv.Branch ^mfd64_" << tag << "\n"
        << "              ^dv64_" << tag << ":\n"
        // 64-step unsigned restoring division for signed/unsigned i64 div_floor/div_trunc/rem/fmod
        << "                %d64_bor_" << tag << " = spirv.BitwiseOr " << bl << ", " << bh
        << " : i32\n"
        << "                %d64_bz_" << tag << " = spirv.IEqual %d64_bor_" << tag << ", %c0 : i32\n"
        << "                %d64_an0_" << tag << " = spirv.SLessThan " << ah << ", %c0 : i32\n"
        << "                %d64_bn0_" << tag << " = spirv.SLessThan " << bh << ", %c0 : i32\n"
        << "                %d64_an_" << tag << " = spirv.LogicalAnd %d64_an0_" << tag
        << ", %not_uns : i1\n"
        << "                %d64_bn_" << tag << " = spirv.LogicalAnd %d64_bn0_" << tag
        << ", %not_uns : i1\n"
        << "                %d64_qn_" << tag << " = spirv.LogicalNotEqual %d64_an_" << tag
        << ", %d64_bn_" << tag << " : i1\n"
        << "                %d64_nal_" << tag << " = spirv.ISub %c0, " << al << " : i32\n"
        << "                %d64_nab_" << tag << " = spirv.INotEqual " << al << ", %c0 : i32\n"
        << "                %d64_nabi_" << tag << " = spirv.Select %d64_nab_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_nah0_" << tag << " = spirv.ISub %c0, " << ah << " : i32\n"
        << "                %d64_nah_" << tag << " = spirv.ISub %d64_nah0_" << tag << ", %d64_nabi_"
        << tag << " : i32\n"
        << "                %d64_ual_" << tag << " = spirv.Select %d64_an_" << tag << ", %d64_nal_"
        << tag << ", " << al << " : i1, i32\n"
        << "                %d64_uah_" << tag << " = spirv.Select %d64_an_" << tag << ", %d64_nah_"
        << tag << ", " << ah << " : i1, i32\n"
        << "                %d64_nbl_" << tag << " = spirv.ISub %c0, " << bl << " : i32\n"
        << "                %d64_nbb_" << tag << " = spirv.INotEqual " << bl << ", %c0 : i32\n"
        << "                %d64_nbbi_" << tag << " = spirv.Select %d64_nbb_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_nbh0_" << tag << " = spirv.ISub %c0, " << bh << " : i32\n"
        << "                %d64_nbh_" << tag << " = spirv.ISub %d64_nbh0_" << tag << ", %d64_nbbi_"
        << tag << " : i32\n"
        << "                %d64_ubl_" << tag << " = spirv.Select %d64_bn_" << tag << ", %d64_nbl_"
        << tag << ", " << bl << " : i1, i32\n"
        << "                %d64_ubh_" << tag << " = spirv.Select %d64_bn_" << tag << ", %d64_nbh_"
        << tag << ", " << bh << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_drl, %c0 : i32\n"
        << "                spirv.Store \"Function\" %v_drh, %c0 : i32\n"
        << "                spirv.Store \"Function\" %v_dql, %d64_ual_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_dqh, %d64_uah_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_di, %c0 : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^d64_h_" << tag << "\n"
        << "                ^d64_h_" << tag << ":\n"
        << "                  %d64_iv_" << tag << " = spirv.Load \"Function\" %v_di : i32\n"
        << "                  %d64_ic_" << tag << " = spirv.ULessThan %d64_iv_" << tag
        << ", %c64 : i32\n"
        << "                  spirv.BranchConditional %d64_ic_" << tag << ", ^d64_b_" << tag
        << ", ^d64_m_" << tag << "\n"
        << "                ^d64_b_" << tag << ":\n"
        << "                  %d64_rl_" << tag << " = spirv.Load \"Function\" %v_drl : i32\n"
        << "                  %d64_rh_" << tag << " = spirv.Load \"Function\" %v_drh : i32\n"
        << "                  %d64_ql_" << tag << " = spirv.Load \"Function\" %v_dql : i32\n"
        << "                  %d64_qh_" << tag << " = spirv.Load \"Function\" %v_dqh : i32\n"
        << "                  %d64_qm_" << tag << " = spirv.ShiftRightLogical %d64_qh_" << tag
        << ", %c31 : i32, i32\n"
        << "                  %d64_rm_" << tag << " = spirv.ShiftRightLogical %d64_rl_" << tag
        << ", %c31 : i32, i32\n"
        << "                  %d64_rhs_" << tag << " = spirv.ShiftLeftLogical %d64_rh_" << tag
        << ", %c1 : i32, i32\n"
        << "                  %d64_rh1_" << tag << " = spirv.BitwiseOr %d64_rhs_" << tag
        << ", %d64_rm_" << tag << " : i32\n"
        << "                  %d64_rls_" << tag << " = spirv.ShiftLeftLogical %d64_rl_" << tag
        << ", %c1 : i32, i32\n"
        << "                  %d64_rl1_" << tag << " = spirv.BitwiseOr %d64_rls_" << tag
        << ", %d64_qm_" << tag << " : i32\n"
        << "                  %d64_qlm_" << tag << " = spirv.ShiftRightLogical %d64_ql_" << tag
        << ", %c31 : i32, i32\n"
        << "                  %d64_qhs_" << tag << " = spirv.ShiftLeftLogical %d64_qh_" << tag
        << ", %c1 : i32, i32\n"
        << "                  %d64_qh1_" << tag << " = spirv.BitwiseOr %d64_qhs_" << tag
        << ", %d64_qlm_" << tag << " : i32\n"
        << "                  %d64_ql1_" << tag << " = spirv.ShiftLeftLogical %d64_ql_" << tag
        << ", %c1 : i32, i32\n"
        << "                  %d64_hg_" << tag << " = spirv.UGreaterThan %d64_rh1_" << tag
        << ", %d64_ubh_" << tag << " : i32\n"
        << "                  %d64_he_" << tag << " = spirv.IEqual %d64_rh1_" << tag << ", %d64_ubh_"
        << tag << " : i32\n"
        << "                  %d64_lg_" << tag << " = spirv.UGreaterThanEqual %d64_rl1_" << tag
        << ", %d64_ubl_" << tag << " : i32\n"
        << "                  %d64_eg_" << tag << " = spirv.LogicalAnd %d64_he_" << tag
        << ", %d64_lg_" << tag << " : i1\n"
        << "                  %d64_ge_" << tag << " = spirv.LogicalOr %d64_hg_" << tag
        << ", %d64_eg_" << tag << " : i1\n"
        << "                  %d64_bw_" << tag << " = spirv.ULessThan %d64_rl1_" << tag
        << ", %d64_ubl_" << tag << " : i32\n"
        << "                  %d64_bwi_" << tag << " = spirv.Select %d64_bw_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                  %d64_sl_" << tag << " = spirv.ISub %d64_rl1_" << tag << ", %d64_ubl_"
        << tag << " : i32\n"
        << "                  %d64_sh0_" << tag << " = spirv.ISub %d64_rh1_" << tag << ", %d64_ubh_"
        << tag << " : i32\n"
        << "                  %d64_sh_" << tag << " = spirv.ISub %d64_sh0_" << tag << ", %d64_bwi_"
        << tag << " : i32\n"
        << "                  %d64_rln_" << tag << " = spirv.Select %d64_ge_" << tag << ", %d64_sl_"
        << tag << ", %d64_rl1_" << tag << " : i1, i32\n"
        << "                  %d64_rhn_" << tag << " = spirv.Select %d64_ge_" << tag << ", %d64_sh_"
        << tag << ", %d64_rh1_" << tag << " : i1, i32\n"
        << "                  %d64_qls_" << tag << " = spirv.BitwiseOr %d64_ql1_" << tag
        << ", %c1 : i32\n"
        << "                  %d64_qln_" << tag << " = spirv.Select %d64_ge_" << tag << ", %d64_qls_"
        << tag << ", %d64_ql1_" << tag << " : i1, i32\n"
        << "                  spirv.Store \"Function\" %v_drl, %d64_rln_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_drh, %d64_rhn_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_dql, %d64_qln_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_dqh, %d64_qh1_" << tag << " : i32\n"
        << "                  %d64_in_" << tag << " = spirv.IAdd %d64_iv_" << tag << ", %c1 : i32\n"
        << "                  spirv.Store \"Function\" %v_di, %d64_in_" << tag << " : i32\n"
        << "                  spirv.Branch ^d64_h_" << tag << "\n"
        << "                ^d64_m_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %d64_rml_" << tag << " = spirv.Load \"Function\" %v_drl : i32\n"
        << "                %d64_rmh_" << tag << " = spirv.Load \"Function\" %v_drh : i32\n"
        << "                %d64_qlf_" << tag << " = spirv.Load \"Function\" %v_dql : i32\n"
        << "                %d64_qhf_" << tag << " = spirv.Load \"Function\" %v_dqh : i32\n"
        << "                %d64_nql_" << tag << " = spirv.ISub %c0, %d64_qlf_" << tag << " : i32\n"
        << "                %d64_nqb_" << tag << " = spirv.INotEqual %d64_qlf_" << tag
        << ", %c0 : i32\n"
        << "                %d64_nqbi_" << tag << " = spirv.Select %d64_nqb_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_nqh0_" << tag << " = spirv.ISub %c0, %d64_qhf_" << tag << " : i32\n"
        << "                %d64_nqh_" << tag << " = spirv.ISub %d64_nqh0_" << tag << ", %d64_nqbi_"
        << tag << " : i32\n"
        << "                %d64_qtl_" << tag << " = spirv.Select %d64_qn_" << tag << ", %d64_nql_"
        << tag << ", %d64_qlf_" << tag << " : i1, i32\n"
        << "                %d64_qth_" << tag << " = spirv.Select %d64_qn_" << tag << ", %d64_nqh_"
        << tag << ", %d64_qhf_" << tag << " : i1, i32\n"
        << "                %d64_ror_" << tag << " = spirv.BitwiseOr %d64_rml_" << tag
        << ", %d64_rmh_" << tag << " : i32\n"
        << "                %d64_rnz_" << tag << " = spirv.INotEqual %d64_ror_" << tag
        << ", %c0 : i32\n"
        << "                %d64_fl0_" << tag << " = spirv.LogicalAnd %op_is10, %d64_rnz_" << tag
        << " : i1\n"
        << "                %d64_fl1_" << tag << " = spirv.LogicalAnd %d64_fl0_" << tag
        << ", %d64_qn_" << tag << " : i1\n"
        << "                %d64_db0_" << tag << " = spirv.IEqual %d64_qtl_" << tag << ", %c0 : i32\n"
        << "                %d64_dbi_" << tag << " = spirv.Select %d64_db0_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_qfl_" << tag << " = spirv.ISub %d64_qtl_" << tag << ", %c1 : i32\n"
        << "                %d64_qfh_" << tag << " = spirv.ISub %d64_qth_" << tag << ", %d64_dbi_"
        << tag << " : i32\n"
        << "                %d64_dl0_" << tag << " = spirv.Select %d64_fl1_" << tag << ", %d64_qfl_"
        << tag << ", %d64_qtl_" << tag << " : i1, i32\n"
        << "                %d64_dh0_" << tag << " = spirv.Select %d64_fl1_" << tag << ", %d64_qfh_"
        << tag << ", %d64_qth_" << tag << " : i1, i32\n"
        << "                %d64_nrl_" << tag << " = spirv.ISub %c0, %d64_rml_" << tag << " : i32\n"
        << "                %d64_nrb_" << tag << " = spirv.INotEqual %d64_rml_" << tag
        << ", %c0 : i32\n"
        << "                %d64_nrbi_" << tag << " = spirv.Select %d64_nrb_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_nrh0_" << tag << " = spirv.ISub %c0, %d64_rmh_" << tag << " : i32\n"
        << "                %d64_nrh_" << tag << " = spirv.ISub %d64_nrh0_" << tag << ", %d64_nrbi_"
        << tag << " : i32\n"
        << "                %d64_rtl_" << tag << " = spirv.Select %d64_an_" << tag << ", %d64_nrl_"
        << tag << ", %d64_rml_" << tag << " : i1, i32\n"
        << "                %d64_rth_" << tag << " = spirv.Select %d64_an_" << tag << ", %d64_nrh_"
        << tag << ", %d64_rmh_" << tag << " : i1, i32\n"
        << "                %d64_ral_" << tag << " = spirv.IAdd %d64_rtl_" << tag << ", " << bl
        << " : i32\n"
        << "                %d64_rac_" << tag << " = spirv.ULessThan %d64_ral_" << tag
        << ", %d64_rtl_" << tag << " : i32\n"
        << "                %d64_raci_" << tag << " = spirv.Select %d64_rac_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %d64_rah0_" << tag << " = spirv.IAdd %d64_rth_" << tag << ", " << bh
        << " : i32\n"
        << "                %d64_rah_" << tag << " = spirv.IAdd %d64_rah0_" << tag << ", %d64_raci_"
        << tag << " : i32\n"
        << "                %d64_rfc_" << tag << " = spirv.LogicalAnd %d64_rnz_" << tag
        << ", %d64_qn_" << tag << " : i1\n"
        << "                %d64_rfl_" << tag << " = spirv.Select %d64_rfc_" << tag << ", %d64_ral_"
        << tag << ", %d64_rtl_" << tag << " : i1, i32\n"
        << "                %d64_rfh_" << tag << " = spirv.Select %d64_rfc_" << tag << ", %d64_rah_"
        << tag << ", %d64_rth_" << tag << " : i1, i32\n"
        << "                %d64_ml_" << tag << " = spirv.Select %op_is12, %d64_rfl_" << tag
        << ", %d64_rtl_" << tag << " : i1, i32\n"
        << "                %d64_mh_" << tag << " = spirv.Select %op_is12, %d64_rfh_" << tag
        << ", %d64_rth_" << tag << " : i1, i32\n"
        << "                %d64_sl2_" << tag << " = spirv.Select %op_is_div, %d64_dl0_" << tag
        << ", %d64_ml_" << tag << " : i1, i32\n"
        << "                %d64_sh2_" << tag << " = spirv.Select %op_is_div, %d64_dh0_" << tag
        << ", %d64_mh_" << tag << " : i1, i32\n"
        << "                %d64_ol_" << tag << " = spirv.Select %d64_bz_" << tag << ", %c0, %d64_sl2_"
        << tag << " : i1, i32\n"
        << "                %d64_oh_" << tag << " = spirv.Select %d64_bz_" << tag << ", %c0, %d64_sh2_"
        << tag << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_rl, %d64_ol_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_rh, %d64_oh_" << tag << " : i32\n"
        << "                spirv.Branch ^mfd64_" << tag << "\n"
        << "              ^mfd64_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^a64d_" << tag << "\n"
        << "            ^a64d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Emit bitwise op (0..3, with bool_not via SWAR when bit11 && op==3) on single i32 lane
  auto emit_bitw_word = [&](const std::string& tag, const std::string& av, const std::string& bv,
                            const std::string& out_r) {
    out << "            %bw_and_" << tag << " = spirv.BitwiseAnd " << av << ", " << bv << " : i32\n"
        << "            %bw_or_" << tag << " = spirv.BitwiseOr " << av << ", " << bv << " : i32\n"
        << "            %bw_xor_" << tag << " = spirv.BitwiseXor " << av << ", " << bv << " : i32\n"
        << "            %bw_not_" << tag << " = spirv.BitwiseXor " << av << ", %c_m1 : i32\n";
    b214::emit_swar_u8x4_nz01(out, "bn_" + tag, av, "%bw_nz01_" + tag);
    out << "            %bw_bnot_" << tag << " = spirv.BitwiseXor %bw_nz01_" << tag
        << ", %c_0101 : i32\n"
        << "            %bw_n_" << tag << " = spirv.Select %is_bnot, %bw_bnot_" << tag
        << ", %bw_not_" << tag << " : i1, i32\n"
        << "            %bw_r2_" << tag << " = spirv.Select %op_is2, %bw_xor_" << tag << ", %bw_n_"
        << tag << " : i1, i32\n"
        << "            %bw_r1_" << tag << " = spirv.Select %op_is1, %bw_or_" << tag << ", %bw_r2_"
        << tag << " : i1, i32\n"
        << "            " << out_r << " = spirv.Select %op_is0, %bw_and_" << tag << ", %bw_r1_"
        << tag << " : i1, i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_t0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_al = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ah = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_drl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_drh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dql = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dqh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_di = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bv4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_bv2 = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_la4 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lb4 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c2048 = spirv.Constant 2048 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_0101 = spirv.Constant 16843009 : i32\n"
      << "    %c_7f7f = spirv.Constant 2139062143 : i32\n"
      << "    %c_8080 = spirv.Constant -2139062144 : i32\n"
      << "    %c_min32 = spirv.Constant -2147483648 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c1_i8 = spirv.Constant 1 : i8\n"
      << "    %c0_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %c0_v2 = spirv.Constant dense<0> : vector<2xi32>\n";
  for (std::size_t i = 0U; i < 3U; ++i) {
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
  for (std::size_t i = 3U; i < 15U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %pgid = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gidv = spirv.Load \"Input\" %pgid : vector<3xi32>\n"
      << "    %gid = spirv.CompositeExtract %gidv[0 : i32] : vector<3xi32>\n"
      << "    %in_b = spirv.ULessThan %gid, %a3 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_b, ^go, ^ret\n"
      << "    ^go:\n"
      // Decode flags (%a4)
      << "      %eb_c = spirv.BitwiseAnd %a4, %c3 : i32\n"
      << "      %eb_is0 = spirv.IEqual %eb_c, %c0 : i32\n"
      << "      %eb_is1 = spirv.IEqual %eb_c, %c1 : i32\n"
      << "      %eb_is2 = spirv.IEqual %eb_c, %c2 : i32\n"
      << "      %eb_is3 = spirv.IEqual %eb_c, %c3 : i32\n"
      << "      %op_s = spirv.ShiftRightLogical %a4, %c2 : i32, i32\n"
      << "      %op = spirv.BitwiseAnd %op_s, %c15 : i32\n"
      << "      %fm_s = spirv.ShiftRightLogical %a4, %c6 : i32, i32\n"
      << "      %fm = spirv.BitwiseAnd %fm_s, %c3 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %a4, %c8 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %dm_is1 = spirv.IEqual %dm, %c1 : i32\n"
      << "      %dm_is2 = spirv.IEqual %dm, %c2 : i32\n"
      << "      %sr_b = spirv.BitwiseAnd %a4, %c1024 : i32\n"
      << "      %sc_rhs = spirv.INotEqual %sr_b, %c0 : i32\n"
      << "      %sl_b = spirv.BitwiseAnd %a4, %c2048 : i32\n"
      << "      %sc_lhs = spirv.INotEqual %sl_b, %c0 : i32\n"
      << "      %un_b = spirv.BitwiseAnd %a4, %c4096 : i32\n"
      << "      %is_uns = spirv.INotEqual %un_b, %c0 : i32\n"
      << "      %not_uns = spirv.LogicalNot %is_uns : i1\n"
      << "      %any_sc = spirv.LogicalOr %sc_rhs, %sc_lhs : i1\n"
      << "      %op_is0 = spirv.IEqual %op, %c0 : i32\n"
      << "      %op_is1 = spirv.IEqual %op, %c1 : i32\n"
      << "      %op_is2 = spirv.IEqual %op, %c2 : i32\n"
      << "      %op_is3 = spirv.IEqual %op, %c3 : i32\n"
      << "      %op_is4 = spirv.IEqual %op, %c4 : i32\n"
      << "      %op_is5 = spirv.IEqual %op, %c5 : i32\n"
      << "      %op_is6 = spirv.IEqual %op, %c6 : i32\n"
      << "      %op_is7 = spirv.IEqual %op, %c7 : i32\n"
      << "      %op_is8 = spirv.IEqual %op, %c8 : i32\n"
      << "      %op_is10 = spirv.IEqual %op, %c10 : i32\n"
      << "      %op_is11 = spirv.IEqual %op, %c11 : i32\n"
      << "      %op_is12 = spirv.IEqual %op, %c12 : i32\n"
      << "      %op_is14 = spirv.IEqual %op, %c14 : i32\n"
      << "      %op_is15 = spirv.IEqual %op, %c15 : i32\n"
      << "      %op_is_bit = spirv.ULessThan %op, %c4 : i32\n"
      << "      %op_is_arith = spirv.UGreaterThanEqual %op, %c8 : i32\n"
      << "      %op_is_sh = spirv.ULessThan %op, %c10 : i32\n"
      << "      %op_is_mf = spirv.UGreaterThanEqual %op, %c14 : i32\n"
      << "      %op_nd0 = spirv.LogicalOr %op_is_sh, %op_is_mf : i1\n"
      << "      %op_is_divrem = spirv.LogicalNot %op_nd0 : i1\n"
      << "      %op_is_div = spirv.LogicalOr %op_is10, %op_is11 : i1\n"
      << "      %is_bnot = spirv.LogicalAnd %sc_lhs, %eb_is0 : i1\n"
      << "      %no_b_bit = spirv.LogicalOr %sc_rhs, %op_is3 : i1\n"
      << "      %need_b_bit = spirv.LogicalNot %no_b_bit : i1\n"
      << "      %need_b_ar = spirv.LogicalNot %any_sc : i1\n"
      // Broadcast scalar word for 1B/2B/4B/8B
      << "      %sc_b8 = spirv.BitwiseAnd %a12, %c255 : i32\n"
      << "      %sc_w8 = spirv.IMul %sc_b8, %c_0101 : i32\n"
      << "      %sc_b16 = spirv.BitwiseAnd %a12, %c_ffff : i32\n"
      << "      %sc_h16 = spirv.ShiftLeftLogical %sc_b16, %c16 : i32, i32\n"
      << "      %sc_w16 = spirv.BitwiseOr %sc_b16, %sc_h16 : i32\n"
      << "      %sc_w01 = spirv.Select %eb_is0, %sc_w8, %sc_w16 : i1, i32\n"
      << "      %sc_wlo = spirv.Select %eb_is2, %a12, %sc_w01 : i1, i32\n"
      << "      %sc_w0 = spirv.Select %eb_is3, %a12, %sc_wlo : i1, i32\n"
      << "      %sc_w1 = spirv.Select %eb_is3, %a13, %sc_w0 : i1, i32\n"
      << "      %sc_v4 = spirv.CompositeConstruct %sc_w0, %sc_w1, %sc_w0, %sc_w1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "      %sc_v2 = spirv.CompositeConstruct %sc_w0, %sc_w1 : (i32, i32) -> vector<2xi32>\n"
      << "      %fm_is1 = spirv.IEqual %fm, %c1 : i32\n"
      << "      %fm_is2 = spirv.IEqual %fm, %c2 : i32\n"
      << "      %fm_is3 = spirv.IEqual %fm, %c3 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fm_is1, ^fm1, ^n_fm1\n"
      // ===================================================================
      // fast_mode 1: contiguous 16B v4i (op 0..3 any eb, op 8..15 i32/i64!)
      // ===================================================================
      << "      ^fm1:\n"
      << "        %f1_ap = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %f1_av = spirv.Load \"StorageBuffer\" %f1_ap : vector<4xi32>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %op_is_bit, ^f1_bit, ^f1_ar\n"
      << "        ^f1_bit:\n"
      << "          spirv.Store \"Function\" %v_bv4, %sc_v4 : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_b_bit, ^f1_bl, ^f1_ble\n"
      << "          ^f1_bl:\n"
      << "            %f1_bp = spirv.AccessChain %b2_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %f1_bv0 = spirv.Load \"StorageBuffer\" %f1_bp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_bv4, %f1_bv0 : vector<4xi32>\n"
      << "            spirv.Branch ^f1_ble\n"
      << "          ^f1_ble:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %f1_bv = spirv.Load \"Function\" %v_bv4 : vector<4xi32>\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "          %f1_aw" << ws << " = spirv.CompositeExtract %f1_av[" << w
        << " : i32] : vector<4xi32>\n"
        << "          %f1_bw" << ws << " = spirv.CompositeExtract %f1_bv[" << w
        << " : i32] : vector<4xi32>\n";
    emit_bitw_word("f1_" + ws, "%f1_aw" + ws, "%f1_bw" + ws, "%f1_rw" + ws);
  }
  out << "          %f1_rv = spirv.CompositeConstruct %f1_rw0, %f1_rw1, %f1_rw2, %f1_rw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %f1_dp = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %f1_dp, %f1_rv : vector<4xi32>\n"
      << "          spirv.Branch ^f1_d\n"
      << "        ^f1_ar:\n"
      << "          spirv.Store \"Function\" %v_bv4, %sc_v4 : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_b_ar, ^f1_abl, ^f1_able\n"
      << "          ^f1_abl:\n"
      << "            %f1_abp = spirv.AccessChain %b2_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %f1_abv = spirv.Load \"StorageBuffer\" %f1_abp : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_bv4, %f1_abv : vector<4xi32>\n"
      << "            spirv.Branch ^f1_able\n"
      << "          ^f1_able:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %f1_t1 = spirv.Load \"Function\" %v_bv4 : vector<4xi32>\n"
      << "          %f1_ea = spirv.Select %sc_lhs, %f1_t1, %f1_av : i1, vector<4xi32>\n"
      << "          %f1_eb = spirv.Select %sc_lhs, %f1_av, %f1_t1 : i1, vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_is3, ^f1_a64, ^f1_a32\n"
      << "          ^f1_a64:\n"
      // 2-iteration loop over the 2 i64 lanes in v4i (keeps code compact & VGPRs <= 48!)
      << "            %f1_e0 = spirv.CompositeExtract %f1_ea[0 : i32] : vector<4xi32>\n"
      << "            %f1_e1 = spirv.CompositeExtract %f1_ea[1 : i32] : vector<4xi32>\n"
      << "            %f1_e2 = spirv.CompositeExtract %f1_ea[2 : i32] : vector<4xi32>\n"
      << "            %f1_e3 = spirv.CompositeExtract %f1_ea[3 : i32] : vector<4xi32>\n"
      << "            %f1_b0 = spirv.CompositeExtract %f1_eb[0 : i32] : vector<4xi32>\n"
      << "            %f1_b1 = spirv.CompositeExtract %f1_eb[1 : i32] : vector<4xi32>\n"
      << "            %f1_b2 = spirv.CompositeExtract %f1_eb[2 : i32] : vector<4xi32>\n"
      << "            %f1_b3 = spirv.CompositeExtract %f1_eb[3 : i32] : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_k0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_bv4, %c0_v4 : vector<4xi32>\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^f1_64h\n"
      << "            ^f1_64h:\n"
      << "              %f1_li = spirv.Load \"Function\" %v_k0 : i32\n"
      << "              %f1_lc = spirv.ULessThan %f1_li, %c2 : i32\n"
      << "              spirv.BranchConditional %f1_lc, ^f1_64b, ^f1_64m\n"
      << "            ^f1_64b:\n"
      << "              %f1_hi = spirv.IEqual %f1_li, %c1 : i32\n"
      << "              %f1_lal = spirv.Select %f1_hi, %f1_e2, %f1_e0 : i1, i32\n"
      << "              %f1_lah = spirv.Select %f1_hi, %f1_e3, %f1_e1 : i1, i32\n"
      << "              %f1_lbl = spirv.Select %f1_hi, %f1_b2, %f1_b0 : i1, i32\n"
      << "              %f1_lbh = spirv.Select %f1_hi, %f1_b3, %f1_b1 : i1, i32\n";
  emit_arith64("f1", "%f1_lal", "%f1_lah", "%f1_lbl", "%f1_lbh");
  out << "              %f1_orl = spirv.Load \"Function\" %v_rl : i32\n"
      << "              %f1_orh = spirv.Load \"Function\" %v_rh : i32\n"
      << "              %f1_ov0 = spirv.Load \"Function\" %v_bv4 : vector<4xi32>\n"
      << "              %f1_ov_a = spirv.CompositeInsert %f1_orl, %f1_ov0[0 : i32] : i32 into vector<4xi32>\n"
      << "              %f1_ov_b = spirv.CompositeInsert %f1_orh, %f1_ov_a[1 : i32] : i32 into vector<4xi32>\n"
      << "              %f1_ov_c = spirv.CompositeInsert %f1_orl, %f1_ov0[2 : i32] : i32 into vector<4xi32>\n"
      << "              %f1_ov_d = spirv.CompositeInsert %f1_orh, %f1_ov_c[3 : i32] : i32 into vector<4xi32>\n"
      << "              %f1_ovn = spirv.Select %f1_hi, %f1_ov_d, %f1_ov_b : i1, vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_bv4, %f1_ovn : vector<4xi32>\n"
      << "              %f1_ln = spirv.IAdd %f1_li, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k0, %f1_ln : i32\n"
      << "              spirv.Branch ^f1_64h\n"
      << "            ^f1_64m:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f1_o64 = spirv.Load \"Function\" %v_bv4 : vector<4xi32>\n"
      << "            %f1_d64 = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f1_d64, %f1_o64 : vector<4xi32>\n"
      << "            spirv.Branch ^f1_ad\n"
      << "          ^f1_a32:\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "            %f1_3a" << ws << " = spirv.CompositeExtract %f1_ea[" << w
        << " : i32] : vector<4xi32>\n"
        << "            %f1_3b" << ws << " = spirv.CompositeExtract %f1_eb[" << w
        << " : i32] : vector<4xi32>\n";
    emit_arith32("f1_" + ws, "%f1_3a" + ws, "%f1_3b" + ws, "%f1_3r" + ws);
  }
  out << "            %f1_o32 = spirv.CompositeConstruct %f1_3r0, %f1_3r1, %f1_3r2, %f1_3r3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %f1_d32 = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f1_d32, %f1_o32 : vector<4xi32>\n"
      << "            spirv.Branch ^f1_ad\n"
      << "          ^f1_ad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f1_d\n"
      << "        ^f1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^n_fm1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fm_is2, ^fm2, ^n_fm2\n"
      // ===================================================================
      // fast_mode 2: contiguous 8B v2i (op 0..3 any eb, op 8..15 i32/i64!)
      // ===================================================================
      << "        ^fm2:\n"
      << "          %f2_ap = spirv.AccessChain %b1_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %f2_av = spirv.Load \"StorageBuffer\" %f2_ap : vector<2xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %op_is_bit, ^f2_bit, ^f2_ar\n"
      << "          ^f2_bit:\n"
      << "            spirv.Store \"Function\" %v_bv2, %sc_v2 : vector<2xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_b_bit, ^f2_bl, ^f2_ble\n"
      << "            ^f2_bl:\n"
      << "              %f2_bp = spirv.AccessChain %b2_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %f2_bv0 = spirv.Load \"StorageBuffer\" %f2_bp : vector<2xi32>\n"
      << "              spirv.Store \"Function\" %v_bv2, %f2_bv0 : vector<2xi32>\n"
      << "              spirv.Branch ^f2_ble\n"
      << "            ^f2_ble:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f2_bv = spirv.Load \"Function\" %v_bv2 : vector<2xi32>\n"
      << "            %f2_aw0 = spirv.CompositeExtract %f2_av[0 : i32] : vector<2xi32>\n"
      << "            %f2_aw1 = spirv.CompositeExtract %f2_av[1 : i32] : vector<2xi32>\n"
      << "            %f2_bw0 = spirv.CompositeExtract %f2_bv[0 : i32] : vector<2xi32>\n"
      << "            %f2_bw1 = spirv.CompositeExtract %f2_bv[1 : i32] : vector<2xi32>\n";
  emit_bitw_word("f2_0", "%f2_aw0", "%f2_bw0", "%f2_rw0");
  emit_bitw_word("f2_1", "%f2_aw1", "%f2_bw1", "%f2_rw1");
  out << "            %f2_rv = spirv.CompositeConstruct %f2_rw0, %f2_rw1 : (i32, i32) -> vector<2xi32>\n"
      << "            %f2_dp = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f2_dp, %f2_rv : vector<2xi32>\n"
      << "            spirv.Branch ^f2_d\n"
      << "          ^f2_ar:\n"
      << "            spirv.Store \"Function\" %v_bv2, %sc_v2 : vector<2xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_b_ar, ^f2_abl, ^f2_able\n"
      << "            ^f2_abl:\n"
      << "              %f2_abp = spirv.AccessChain %b2_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %f2_abv = spirv.Load \"StorageBuffer\" %f2_abp : vector<2xi32>\n"
      << "              spirv.Store \"Function\" %v_bv2, %f2_abv : vector<2xi32>\n"
      << "              spirv.Branch ^f2_able\n"
      << "            ^f2_able:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f2_t1 = spirv.Load \"Function\" %v_bv2 : vector<2xi32>\n"
      << "            %f2_ea = spirv.Select %sc_lhs, %f2_t1, %f2_av : i1, vector<2xi32>\n"
      << "            %f2_eb = spirv.Select %sc_lhs, %f2_av, %f2_t1 : i1, vector<2xi32>\n"
      << "            %f2_a0 = spirv.CompositeExtract %f2_ea[0 : i32] : vector<2xi32>\n"
      << "            %f2_a1 = spirv.CompositeExtract %f2_ea[1 : i32] : vector<2xi32>\n"
      << "            %f2_b0 = spirv.CompositeExtract %f2_eb[0 : i32] : vector<2xi32>\n"
      << "            %f2_b1 = spirv.CompositeExtract %f2_eb[1 : i32] : vector<2xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_is3, ^f2_a64, ^f2_a32\n"
      << "            ^f2_a64:\n";
  emit_arith64("f2", "%f2_a0", "%f2_a1", "%f2_b0", "%f2_b1");
  out << "              %f2_rl = spirv.Load \"Function\" %v_rl : i32\n"
      << "              %f2_rh = spirv.Load \"Function\" %v_rh : i32\n"
      << "              %f2_o64 = spirv.CompositeConstruct %f2_rl, %f2_rh : (i32, i32) -> vector<2xi32>\n"
      << "              %f2_d64 = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %f2_d64, %f2_o64 : vector<2xi32>\n"
      << "              spirv.Branch ^f2_ad\n"
      << "            ^f2_a32:\n";
  emit_arith32("f2_0", "%f2_a0", "%f2_b0", "%f2_3r0");
  emit_arith32("f2_1", "%f2_a1", "%f2_b1", "%f2_3r1");
  out << "              %f2_o32 = spirv.CompositeConstruct %f2_3r0, %f2_3r1 : (i32, i32) -> vector<2xi32>\n"
      << "              %f2_d32 = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %f2_d32, %f2_o32 : vector<2xi32>\n"
      << "              spirv.Branch ^f2_ad\n"
      << "            ^f2_ad:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f2_d\n"
      << "          ^f2_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm23_end\n"
      << "        ^n_fm2:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fm_is3, ^fm3, ^fm0\n"
      // ===================================================================
      // fast_mode 3: logical_pack4 (op 4..7 -> 4 bools packed in 1 aligned u32 store!)
      // ===================================================================
      << "          ^fm3:\n";
  // Helper to load 4 elements from buffer bi (1 or 2) at %gid -> packed 4x 0x01/0x00 in dst_var
  auto emit_load_log4 = [&](const std::string& tag, int bi, const std::string& dst_var) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %eb_is0, ^l4_0_" << tag << ", ^l4_n0_" << tag
        << "\n"
        << "            ^l4_0_" << tag << ":\n"
        << "              %l4p0_" << tag << " = spirv.AccessChain %b" << bi << "_i32[%c0, %gid] : "
        << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %l4v0_" << tag << " = spirv.Load \"StorageBuffer\" %l4p0_" << tag
        << " : i32\n";
    b214::emit_swar_u8x4_nz01(out, "l4_" + tag, "%l4v0_" + tag, "%l4r0_" + tag);
    out << "              spirv.Store \"Function\" " << dst_var << ", %l4r0_" << tag << " : i32\n"
        << "              spirv.Branch ^l4_d_" << tag << "\n"
        << "            ^l4_n0_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb_is1, ^l4_1_" << tag << ", ^l4_n1_" << tag
        << "\n"
        << "              ^l4_1_" << tag << ":\n"
        << "                %l4p1_" << tag << " = spirv.AccessChain %b" << bi
        << "_v2i[%c0, %gid] : " << b211::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %l4v1_" << tag << " = spirv.Load \"StorageBuffer\" %l4p1_" << tag
        << " : vector<2xi32>\n"
        << "                %l4w0_" << tag << " = spirv.CompositeExtract %l4v1_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "                %l4w1_" << tag << " = spirv.CompositeExtract %l4v1_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "                %l4e0_" << tag << " = spirv.BitwiseAnd %l4w0_" << tag
        << ", %c_ffff : i32\n"
        << "                %l4e1_" << tag << " = spirv.ShiftRightLogical %l4w0_" << tag
        << ", %c16 : i32, i32\n"
        << "                %l4e2_" << tag << " = spirv.BitwiseAnd %l4w1_" << tag
        << ", %c_ffff : i32\n"
        << "                %l4e3_" << tag << " = spirv.ShiftRightLogical %l4w1_" << tag
        << ", %c16 : i32, i32\n"
        << "                %l4n0_" << tag << " = spirv.INotEqual %l4e0_" << tag << ", %c0 : i32\n"
        << "                %l4n1_" << tag << " = spirv.INotEqual %l4e1_" << tag << ", %c0 : i32\n"
        << "                %l4n2_" << tag << " = spirv.INotEqual %l4e2_" << tag << ", %c0 : i32\n"
        << "                %l4n3_" << tag << " = spirv.INotEqual %l4e3_" << tag << ", %c0 : i32\n"
        << "                %l4b0_" << tag << " = spirv.Select %l4n0_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %l4b1_" << tag << " = spirv.Select %l4n1_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %l4b2_" << tag << " = spirv.Select %l4n2_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %l4b3_" << tag << " = spirv.Select %l4n3_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %l4s1_" << tag << " = spirv.ShiftLeftLogical %l4b1_" << tag
        << ", %c8 : i32, i32\n"
        << "                %l4s2_" << tag << " = spirv.ShiftLeftLogical %l4b2_" << tag
        << ", %c16 : i32, i32\n"
        << "                %l4s3_" << tag << " = spirv.ShiftLeftLogical %l4b3_" << tag
        << ", %c24 : i32, i32\n"
        << "                %l4o0_" << tag << " = spirv.BitwiseOr %l4b0_" << tag << ", %l4s1_"
        << tag << " : i32\n"
        << "                %l4o1_" << tag << " = spirv.BitwiseOr %l4s2_" << tag << ", %l4s3_"
        << tag << " : i32\n"
        << "                %l4r1_" << tag << " = spirv.BitwiseOr %l4o0_" << tag << ", %l4o1_"
        << tag << " : i32\n"
        << "                spirv.Store \"Function\" " << dst_var << ", %l4r1_" << tag << " : i32\n"
        << "                spirv.Branch ^l4_1d_" << tag << "\n"
        << "              ^l4_n1_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb_is2, ^l4_2_" << tag << ", ^l4_3_" << tag
        << "\n"
        << "                ^l4_2_" << tag << ":\n"
        << "                  %l4p2_" << tag << " = spirv.AccessChain %b" << bi
        << "_v4i[%c0, %gid] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %l4v2_" << tag << " = spirv.Load \"StorageBuffer\" %l4p2_" << tag
        << " : vector<4xi32>\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                  %l42e" << ks << "_" << tag << " = spirv.CompositeExtract %l4v2_"
          << tag << "[" << k << " : i32] : vector<4xi32>\n"
          << "                  %l42n" << ks << "_" << tag << " = spirv.INotEqual %l42e" << ks
          << "_" << tag << ", %c0 : i32\n"
          << "                  %l42b" << ks << "_" << tag << " = spirv.Select %l42n" << ks << "_"
          << tag << ", %c1, %c0 : i1, i32\n";
    }
    out << "                  %l42s1_" << tag << " = spirv.ShiftLeftLogical %l42b1_" << tag
        << ", %c8 : i32, i32\n"
        << "                  %l42s2_" << tag << " = spirv.ShiftLeftLogical %l42b2_" << tag
        << ", %c16 : i32, i32\n"
        << "                  %l42s3_" << tag << " = spirv.ShiftLeftLogical %l42b3_" << tag
        << ", %c24 : i32, i32\n"
        << "                  %l42o0_" << tag << " = spirv.BitwiseOr %l42b0_" << tag << ", %l42s1_"
        << tag << " : i32\n"
        << "                  %l42o1_" << tag << " = spirv.BitwiseOr %l42s2_" << tag << ", %l42s3_"
        << tag << " : i32\n"
        << "                  %l4r2_" << tag << " = spirv.BitwiseOr %l42o0_" << tag << ", %l42o1_"
        << tag << " : i32\n"
        << "                  spirv.Store \"Function\" " << dst_var << ", %l4r2_" << tag << " : i32\n"
        << "                  spirv.Branch ^l4_2d_" << tag << "\n"
        << "                ^l4_3_" << tag << ":\n"
        << "                  %l43i0_" << tag << " = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
        << "                  %l43i1_" << tag << " = spirv.IAdd %l43i0_" << tag << ", %c1 : i32\n"
        << "                  %l43p0_" << tag << " = spirv.AccessChain %b" << bi << "_v4i[%c0, %l43i0_"
        << tag << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %l43p1_" << tag << " = spirv.AccessChain %b" << bi << "_v4i[%c0, %l43i1_"
        << tag << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %l43v0_" << tag << " = spirv.Load \"StorageBuffer\" %l43p0_" << tag
        << " : vector<4xi32>\n"
        << "                  %l43v1_" << tag << " = spirv.Load \"StorageBuffer\" %l43p1_" << tag
        << " : vector<4xi32>\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      const std::string vn = (k < 2) ? ("%l43v0_" + tag) : ("%l43v1_" + tag);
      const int idx0 = (k & 1) * 2;
      out << "                  %l43a" << ks << "_" << tag << " = spirv.CompositeExtract " << vn << "["
          << idx0 << " : i32] : vector<4xi32>\n"
          << "                  %l43b" << ks << "_" << tag << " = spirv.CompositeExtract " << vn << "["
          << (idx0 + 1) << " : i32] : vector<4xi32>\n"
          << "                  %l43o" << ks << "_" << tag << " = spirv.BitwiseOr %l43a" << ks
          << "_" << tag << ", %l43b" << ks << "_" << tag << " : i32\n"
          << "                  %l43n" << ks << "_" << tag << " = spirv.INotEqual %l43o" << ks
          << "_" << tag << ", %c0 : i32\n"
          << "                  %l43z" << ks << "_" << tag << " = spirv.Select %l43n" << ks << "_"
          << tag << ", %c1, %c0 : i1, i32\n";
    }
    out << "                  %l43s1_" << tag << " = spirv.ShiftLeftLogical %l43z1_" << tag
        << ", %c8 : i32, i32\n"
        << "                  %l43s2_" << tag << " = spirv.ShiftLeftLogical %l43z2_" << tag
        << ", %c16 : i32, i32\n"
        << "                  %l43s3_" << tag << " = spirv.ShiftLeftLogical %l43z3_" << tag
        << ", %c24 : i32, i32\n"
        << "                  %l43u0_" << tag << " = spirv.BitwiseOr %l43z0_" << tag << ", %l43s1_"
        << tag << " : i32\n"
        << "                  %l43u1_" << tag << " = spirv.BitwiseOr %l43s2_" << tag << ", %l43s3_"
        << tag << " : i32\n"
        << "                  %l4r3_" << tag << " = spirv.BitwiseOr %l43u0_" << tag << ", %l43u1_"
        << tag << " : i32\n"
        << "                  spirv.Store \"Function\" " << dst_var << ", %l4r3_" << tag << " : i32\n"
        << "                  spirv.Branch ^l4_2d_" << tag << "\n"
        << "                ^l4_2d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^l4_1d_" << tag << "\n"
        << "              ^l4_1d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^l4_d_" << tag << "\n"
        << "            ^l4_d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  emit_load_log4("a", 1, "%v_la4");
  out << "            %f3_sc_or = spirv.BitwiseOr %sc_w0, %sc_w1 : i32\n"
      << "            %f3_sc_nz = spirv.INotEqual %f3_sc_or, %c0 : i32\n"
      << "            %f3_sc4 = spirv.Select %f3_sc_nz, %c_0101, %c0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_lb4, %f3_sc4 : i32\n"
      << "            %f3_no_b = spirv.LogicalOr %sc_rhs, %op_is7 : i1\n"
      << "            %f3_need_b = spirv.LogicalNot %f3_no_b : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f3_need_b, ^f3_bl, ^f3_ble\n"
      << "            ^f3_bl:\n";
  emit_load_log4("b", 2, "%v_lb4");
  out << "              spirv.Branch ^f3_ble\n"
      << "            ^f3_ble:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f3_a = spirv.Load \"Function\" %v_la4 : i32\n"
      << "            %f3_b = spirv.Load \"Function\" %v_lb4 : i32\n"
      << "            %f3_and = spirv.BitwiseAnd %f3_a, %f3_b : i32\n"
      << "            %f3_or = spirv.BitwiseOr %f3_a, %f3_b : i32\n"
      << "            %f3_xor = spirv.BitwiseXor %f3_a, %f3_b : i32\n"
      << "            %f3_not = spirv.BitwiseXor %f3_a, %c_0101 : i32\n"
      << "            %f3_r2 = spirv.Select %op_is6, %f3_xor, %f3_not : i1, i32\n"
      << "            %f3_r1 = spirv.Select %op_is5, %f3_or, %f3_r2 : i1, i32\n"
      << "            %f3_res = spirv.Select %op_is4, %f3_and, %f3_r1 : i1, i32\n"
      << "            %f3_dp = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f3_dp, %f3_res : i32\n"
      << "            spirv.Branch ^fm30_end\n"
      // ===================================================================
      // fast_mode 0: general 1D-3D broadcast/strided (ALL ops 0..15, ALL eb 1B/2B/4B/8B!)
      // ===================================================================
      << "          ^fm0:\n";
  b214::emit_decomp_1d3d(out, "f0", "%gid", "%a5", "%f0_k0", "%f0_k1", "%f0_k2");
  out << "            %f0_am0 = spirv.IMul %f0_k0, %a6 : i32\n"
      << "            %f0_am1 = spirv.IMul %f0_k1, %a7 : i32\n"
      << "            %f0_am2 = spirv.IMul %f0_k2, %a8 : i32\n"
      << "            %f0_a01 = spirv.IAdd %f0_am0, %f0_am1 : i32\n"
      << "            %f0_ael = spirv.IAdd %f0_a01, %f0_am2 : i32\n"
      << "            %f0_bm0 = spirv.IMul %f0_k0, %a9 : i32\n"
      << "            %f0_bm1 = spirv.IMul %f0_k1, %a10 : i32\n"
      << "            %f0_bm2 = spirv.IMul %f0_k2, %a11 : i32\n"
      << "            %f0_b01 = spirv.IAdd %f0_bm0, %f0_bm1 : i32\n"
      << "            %f0_bel = spirv.IAdd %f0_b01, %f0_bm2 : i32\n";
  // Load scalar element of width eb_code into (v_lo, v_hi)
  auto emit_load_elem_eb = [&](const std::string& tag, int bi, const std::string& el_idx,
                               const std::string& v_lo, const std::string& v_hi) {
    out << "            spirv.Store \"Function\" " << v_hi << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %eb_is0, ^le0_" << tag << ", ^len0_" << tag
        << "\n"
        << "            ^le0_" << tag << ":\n"
        << "              %lep0_" << tag << " = spirv.AccessChain %b" << bi << "_i8[%c0, "
        << el_idx << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %lev0_" << tag << " = spirv.Load \"StorageBuffer\" %lep0_" << tag
        << " : i8\n"
        << "              %leu0_" << tag << " = spirv.UConvert %lev0_" << tag << " : i8 to i32\n"
        << "              spirv.Store \"Function\" " << v_lo << ", %leu0_" << tag << " : i32\n"
        << "              spirv.Branch ^led_" << tag << "\n"
        << "            ^len0_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb_is1, ^le1_" << tag << ", ^len1_" << tag
        << "\n"
        << "              ^le1_" << tag << ":\n"
        << "                %lep1_" << tag << " = spirv.AccessChain %b" << bi << "_i16[%c0, "
        << el_idx << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %lev1_" << tag << " = spirv.Load \"StorageBuffer\" %lep1_" << tag
        << " : i16\n"
        << "                %leu1_" << tag << " = spirv.UConvert %lev1_" << tag << " : i16 to i32\n"
        << "                spirv.Store \"Function\" " << v_lo << ", %leu1_" << tag << " : i32\n"
        << "                spirv.Branch ^le1d_" << tag << "\n"
        << "              ^len1_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb_is2, ^le2_" << tag << ", ^le3_" << tag
        << "\n"
        << "                ^le2_" << tag << ":\n"
        << "                  %lep2_" << tag << " = spirv.AccessChain %b" << bi << "_i32[%c0, "
        << el_idx << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %lev2_" << tag << " = spirv.Load \"StorageBuffer\" %lep2_" << tag
        << " : i32\n"
        << "                  spirv.Store \"Function\" " << v_lo << ", %lev2_" << tag << " : i32\n"
        << "                  spirv.Branch ^le2d_" << tag << "\n"
        << "                ^le3_" << tag << ":\n"
        << "                  %lep3_" << tag << " = spirv.AccessChain %b" << bi << "_v2i[%c0, "
        << el_idx << "] : " << b211::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %lev3_" << tag << " = spirv.Load \"StorageBuffer\" %lep3_" << tag
        << " : vector<2xi32>\n"
        << "                  %lel3_" << tag << " = spirv.CompositeExtract %lev3_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "                  %leh3_" << tag << " = spirv.CompositeExtract %lev3_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "                  spirv.Store \"Function\" " << v_lo << ", %lel3_" << tag << " : i32\n"
        << "                  spirv.Store \"Function\" " << v_hi << ", %leh3_" << tag << " : i32\n"
        << "                  spirv.Branch ^le2d_" << tag << "\n"
        << "                ^le2d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^le1d_" << tag << "\n"
        << "              ^le1d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^led_" << tag << "\n"
        << "            ^led_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  emit_load_elem_eb("a", 1, "%f0_ael", "%v_al", "%v_ah");
  out << "            spirv.Store \"Function\" %v_bl, %a12 : i32\n"
      << "            spirv.Store \"Function\" %v_bh, %a13 : i32\n"
      << "            %f0_un = spirv.LogicalOr %op_is3, %op_is7 : i1\n"
      << "            %f0_sc_ar = spirv.LogicalAnd %op_is_arith, %sc_lhs : i1\n"
      << "            %f0_nb0 = spirv.LogicalOr %sc_rhs, %f0_sc_ar : i1\n"
      << "            %f0_nb = spirv.LogicalOr %f0_nb0, %f0_un : i1\n"
      << "            %f0_needb = spirv.LogicalNot %f0_nb : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f0_needb, ^f0_bl, ^f0_ble\n"
      << "            ^f0_bl:\n";
  emit_load_elem_eb("b", 2, "%f0_bel", "%v_bl", "%v_bh");
  out << "              spirv.Branch ^f0_ble\n"
      << "            ^f0_ble:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f0_t0l = spirv.Load \"Function\" %v_al : i32\n"
      << "            %f0_t0h = spirv.Load \"Function\" %v_ah : i32\n"
      << "            %f0_t1l = spirv.Load \"Function\" %v_bl : i32\n"
      << "            %f0_t1h = spirv.Load \"Function\" %v_bh : i32\n"
      << "            %f0_not_log = spirv.LogicalOr %op_is_arith, %op_is_bit : i1\n"
      << "            %f0_is_log = spirv.LogicalNot %f0_not_log : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f0_is_log, ^f0_log, ^f0_nb\n"
      << "            ^f0_log:\n"
      << "              %f0_aor = spirv.BitwiseOr %f0_t0l, %f0_t0h : i32\n"
      << "              %f0_anz = spirv.INotEqual %f0_aor, %c0 : i32\n"
      << "              %f0_bor = spirv.BitwiseOr %f0_t1l, %f0_t1h : i32\n"
      << "              %f0_bnz = spirv.INotEqual %f0_bor, %c0 : i32\n"
      << "              %f0_la = spirv.LogicalAnd %f0_anz, %f0_bnz : i1\n"
      << "              %f0_lo = spirv.LogicalOr %f0_anz, %f0_bnz : i1\n"
      << "              %f0_lx = spirv.LogicalNotEqual %f0_anz, %f0_bnz : i1\n"
      << "              %f0_ln = spirv.LogicalNot %f0_anz : i1\n"
      << "              %f0_lr2 = spirv.Select %op_is6, %f0_lx, %f0_ln : i1, i1\n"
      << "              %f0_lr1 = spirv.Select %op_is5, %f0_lo, %f0_lr2 : i1, i1\n"
      << "              %f0_lr = spirv.Select %op_is4, %f0_la, %f0_lr1 : i1, i1\n"
      << "              %f0_ov = spirv.Select %f0_lr, %c1_i8, %c0_i8 : i1, i8\n"
      << "              %f0_lp = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %f0_lp, %f0_ov : i8\n"
      << "              spirv.Branch ^f0_done\n"
      << "            ^f0_nb:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %op_is_arith, ^f0_ar, ^f0_bit\n"
      << "              ^f0_ar:\n"
      // Sign-extend 1B/2B operands when signed & eb_code < 2 so i8/i16 shifts/div work too!
      << "                %f0_ea0l = spirv.Select %sc_lhs, %f0_t1l, %f0_t0l : i1, i32\n"
      << "                %f0_ea0h = spirv.Select %sc_lhs, %f0_t1h, %f0_t0h : i1, i32\n"
      << "                %f0_eb0l = spirv.Select %sc_lhs, %f0_t0l, %f0_t1l : i1, i32\n"
      << "                %f0_eb0h = spirv.Select %sc_lhs, %f0_t0h, %f0_t1h : i1, i32\n"
      << "                %f0_a8s = spirv.ShiftLeftLogical %f0_ea0l, %c24 : i32, i32\n"
      << "                %f0_a8sx = spirv.ShiftRightArithmetic %f0_a8s, %c24 : i32, i32\n"
      << "                %f0_b8s = spirv.ShiftLeftLogical %f0_eb0l, %c24 : i32, i32\n"
      << "                %f0_b8sx = spirv.ShiftRightArithmetic %f0_b8s, %c24 : i32, i32\n"
      << "                %f0_a16s = spirv.ShiftLeftLogical %f0_ea0l, %c16 : i32, i32\n"
      << "                %f0_a16sx = spirv.ShiftRightArithmetic %f0_a16s, %c16 : i32, i32\n"
      << "                %f0_b16s = spirv.ShiftLeftLogical %f0_eb0l, %c16 : i32, i32\n"
      << "                %f0_b16sx = spirv.ShiftRightArithmetic %f0_b16s, %c16 : i32, i32\n"
      << "                %f0_sx0 = spirv.LogicalAnd %eb_is0, %not_uns : i1\n"
      << "                %f0_sx1 = spirv.LogicalAnd %eb_is1, %not_uns : i1\n"
      << "                %f0_eal1 = spirv.Select %f0_sx0, %f0_a8sx, %f0_ea0l : i1, i32\n"
      << "                %f0_eal = spirv.Select %f0_sx1, %f0_a16sx, %f0_eal1 : i1, i32\n"
      << "                %f0_ebl1 = spirv.Select %f0_sx0, %f0_b8sx, %f0_eb0l : i1, i32\n"
      << "                %f0_ebl = spirv.Select %f0_sx1, %f0_b16sx, %f0_ebl1 : i1, i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb_is3, ^f0_a64, ^f0_a32\n"
      << "                ^f0_a64:\n";
  emit_arith64("f0", "%f0_ea0l", "%f0_ea0h", "%f0_eb0l", "%f0_eb0h");
  out << "                  spirv.Branch ^f0_ad\n"
      << "                ^f0_a32:\n";
  emit_arith32("f0", "%f0_eal", "%f0_ebl", "%f0_r32");
  out << "                  spirv.Store \"Function\" %v_rl, %f0_r32 : i32\n"
      << "                  spirv.Store \"Function\" %v_rh, %c0 : i32\n"
      << "                  spirv.Branch ^f0_ad\n"
      << "                ^f0_ad:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^f0_st\n"
      << "              ^f0_bit:\n";
  emit_bitw_word("f0l", "%f0_t0l", "%f0_t1l", "%f0_bwl");
  emit_bitw_word("f0h", "%f0_t0h", "%f0_t1h", "%f0_bwh");
  out << "                spirv.Store \"Function\" %v_rl, %f0_bwl : i32\n"
      << "                spirv.Store \"Function\" %v_rh, %f0_bwh : i32\n"
      << "                spirv.Branch ^f0_st\n"
      << "              ^f0_st:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %f0_orl = spirv.Load \"Function\" %v_rl : i32\n"
      << "              %f0_orh = spirv.Load \"Function\" %v_rh : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb_is0, ^st0, ^stn0\n"
      << "              ^st0:\n"
      << "                %st_b8 = spirv.UConvert %f0_orl : i32 to i8\n"
      << "                %st_p0 = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %st_p0, %st_b8 : i8\n"
      << "                spirv.Branch ^std\n"
      << "              ^stn0:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb_is1, ^st1, ^stn1\n"
      << "                ^st1:\n"
      << "                  %st_b16 = spirv.UConvert %f0_orl : i32 to i16\n"
      << "                  %st_p1 = spirv.AccessChain %b0_i16[%c0, %gid] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %st_p1, %st_b16 : i16\n"
      << "                  spirv.Branch ^st1d\n"
      << "                ^stn1:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %eb_is2, ^st2, ^st3\n"
      << "                  ^st2:\n"
      << "                    %st_p2 = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %st_p2, %f0_orl : i32\n"
      << "                    spirv.Branch ^st2d\n"
      << "                  ^st3:\n"
      << "                    %st_v2 = spirv.CompositeConstruct %f0_orl, %f0_orh : (i32, i32) -> vector<2xi32>\n"
      << "                    %st_p3 = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %st_p3, %st_v2 : vector<2xi32>\n"
      << "                    spirv.Branch ^st2d\n"
      << "                  ^st2d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^st1d\n"
      << "                ^st1d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^std\n"
      << "              ^std:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^f0_done\n"
      << "            ^f0_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fm30_end\n"
      << "          ^fm30_end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm23_end\n"
      << "        ^fm23_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^fm_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^ret\n"
      << "    ^ret:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4i, "
      << "@arg1, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4i, "
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #204: metaflux_general_nan_to_num
//   13 params = 2 SSBO (arg0 W, arg1 R) + 11 PushConstant (44 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b214_nan_to_num_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Float16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 0U) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 13U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  auto emit_n2n_f32 = [&](const std::string& tag, const std::string& w_ssa,
                          const std::string& out_ssa) {
    out << "            %n32_a_" << tag << " = spirv.BitwiseAnd " << w_ssa
        << ", %c_7fffffff : i32\n"
        << "            %n32_nan_" << tag << " = spirv.UGreaterThan %n32_a_" << tag
        << ", %c_7f800000 : i32\n"
        << "            %n32_pi_" << tag << " = spirv.IEqual " << w_ssa << ", %c_7f800000 : i32\n"
        << "            %n32_ni_" << tag << " = spirv.IEqual " << w_ssa << ", %c_ff800000 : i32\n"
        << "            %n32_s0_" << tag << " = spirv.Select %n32_ni_" << tag << ", %a6, " << w_ssa
        << " : i1, i32\n"
        << "            %n32_s1_" << tag << " = spirv.Select %n32_pi_" << tag << ", %a5, %n32_s0_"
        << tag << " : i1, i32\n"
        << "            " << out_ssa << " = spirv.Select %n32_nan_" << tag << ", %a4, %n32_s1_"
        << tag << " : i1, i32\n";
  };

  auto emit_n2n_16 = [&](const std::string& tag, const std::string& h_ssa,
                         const std::string& out_ssa) {
    out << "            %n16_a_" << tag << " = spirv.BitwiseAnd " << h_ssa << ", %c_7fff : i32\n"
        << "            %n16_nan_" << tag << " = spirv.UGreaterThan %n16_a_" << tag
        << ", %pinf16_m : i32\n"
        << "            %n16_pi_" << tag << " = spirv.IEqual " << h_ssa << ", %pinf16_m : i32\n"
        << "            %n16_ni_" << tag << " = spirv.IEqual " << h_ssa << ", %ninf16_m : i32\n"
        << "            %n16_s0_" << tag << " = spirv.Select %n16_ni_" << tag << ", %rep_ni16, "
        << h_ssa << " : i1, i32\n"
        << "            %n16_s1_" << tag << " = spirv.Select %n16_pi_" << tag
        << ", %rep_pi16, %n16_s0_" << tag << " : i1, i32\n"
        << "            " << out_ssa << " = spirv.Select %n16_nan_" << tag
        << ", %rep_nan16, %n16_s1_" << tag << " : i1, i32\n";
  };

  auto emit_n2n_16x2 = [&](const std::string& tag, const std::string& w_ssa,
                           const std::string& out_ssa) {
    out << "            %p16_lo_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_ffff : i32\n"
        << "            %p16_hi_" << tag << " = spirv.ShiftRightLogical " << w_ssa
        << ", %c16 : i32, i32\n";
    emit_n2n_16(tag + "_l", "%p16_lo_" + tag, "%p16_ol_" + tag);
    emit_n2n_16(tag + "_h", "%p16_hi_" + tag, "%p16_oh_" + tag);
    out << "            %p16_hs_" << tag << " = spirv.ShiftLeftLogical %p16_oh_" << tag
        << ", %c16 : i32, i32\n"
        << "            " << out_ssa << " = spirv.BitwiseOr %p16_ol_" << tag << ", %p16_hs_" << tag
        << " : i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rn16 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rp16 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rm16 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7c00 = spirv.Constant 31744 : i32\n"
      << "    %c_fc00 = spirv.Constant 64512 : i32\n"
      << "    %c_7f80 = spirv.Constant 32640 : i32\n"
      << "    %c_ff80 = spirv.Constant 65408 : i32\n"
      << "    %c_7fc0 = spirv.Constant 32704 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7f800000 = spirv.Constant 2139095040 : i32\n"
      << "    %c_ff800000 = spirv.Constant -8388608 : i32\n"
      << "    %c_7fffffff = spirv.Constant 2147483647 : i32\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI16 << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  for (std::size_t i = 2U; i < 13U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %pgid = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gidv = spirv.Load \"Input\" %pgid : vector<3xi32>\n"
      << "    %gid = spirv.CompositeExtract %gidv[0 : i32] : vector<3xi32>\n"
      << "    %in_b = spirv.ULessThan %gid, %a2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_b, ^go, ^ret\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %a3, %c3 : i32\n"
      << "      %dt_is0 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_is1 = spirv.IEqual %dt, %c1 : i32\n"
      << "      %fm_s = spirv.ShiftRightLogical %a3, %c2 : i32, i32\n"
      << "      %fm = spirv.BitwiseAnd %fm_s, %c3 : i32\n"
      << "      %fm_is1 = spirv.IEqual %fm, %c1 : i32\n"
      << "      %fm_is2 = spirv.IEqual %fm, %c2 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %a3, %c4 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %dm_is1 = spirv.IEqual %dm, %c1 : i32\n"
      << "      %dm_is2 = spirv.IEqual %dm, %c2 : i32\n"
      << "      %pinf16_m = spirv.Select %dt_is1, %c_7f80, %c_7c00 : i1, i32\n"
      << "      %ninf16_m = spirv.Select %dt_is1, %c_ff80, %c_fc00 : i1, i32\n"
      << "      %not_dt0 = spirv.LogicalNot %dt_is0 : i1\n"
      << "      spirv.Store \"Function\" %v_rn16, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_rp16, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_rm16, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %not_dt0, ^cv16_go, ^cv16_end\n"
      << "      ^cv16_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_is1, ^cv_bf, ^cv_fh\n"
      << "        ^cv_bf:\n";
  b214::emit_f32bits_to_bf16_u32(out, "rn_bf", "%a4", "%rn_bf");
  b214::emit_f32bits_to_bf16_u32(out, "rp_bf", "%a5", "%rp_bf");
  b214::emit_f32bits_to_bf16_u32(out, "rm_bf", "%a6", "%rm_bf");
  out << "          spirv.Store \"Function\" %v_rn16, %rn_bf : i32\n"
      << "          spirv.Store \"Function\" %v_rp16, %rp_bf : i32\n"
      << "          spirv.Store \"Function\" %v_rm16, %rm_bf : i32\n"
      << "          spirv.Branch ^cv_16d\n"
      << "        ^cv_fh:\n";
  b214::emit_f32bits_to_f16_u32(out, "rn_fh", "%a4", "%rn_fh");
  b214::emit_f32bits_to_f16_u32(out, "rp_fh", "%a5", "%rp_fh");
  b214::emit_f32bits_to_f16_u32(out, "rm_fh", "%a6", "%rm_fh");
  out << "          spirv.Store \"Function\" %v_rn16, %rn_fh : i32\n"
      << "          spirv.Store \"Function\" %v_rp16, %rp_fh : i32\n"
      << "          spirv.Store \"Function\" %v_rm16, %rm_fh : i32\n"
      << "          spirv.Branch ^cv_16d\n"
      << "        ^cv_16d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^cv16_end\n"
      << "      ^cv16_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %rep_nan16 = spirv.Load \"Function\" %v_rn16 : i32\n"
      << "      %rep_pi16 = spirv.Load \"Function\" %v_rp16 : i32\n"
      << "      %rep_ni16 = spirv.Load \"Function\" %v_rm16 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fm_is1, ^fm1, ^n_fm1\n"
      // fast_mode 1: contiguous 16B v4i (4xf32 or 8x16b)
      << "      ^fm1:\n"
      << "        %f1_sp = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "        %f1_sv = spirv.Load \"StorageBuffer\" %f1_sp : vector<4xi32>\n"
      << "        %f1_w0 = spirv.CompositeExtract %f1_sv[0 : i32] : vector<4xi32>\n"
      << "        %f1_w1 = spirv.CompositeExtract %f1_sv[1 : i32] : vector<4xi32>\n"
      << "        %f1_w2 = spirv.CompositeExtract %f1_sv[2 : i32] : vector<4xi32>\n"
      << "        %f1_w3 = spirv.CompositeExtract %f1_sv[3 : i32] : vector<4xi32>\n"
      << "        %f1_sh = spirv.Select %dt_is0, %c2, %c3 : i1, i32\n"
      << "        %f1_do = spirv.ShiftRightLogical %a11, %f1_sh : i32, i32\n"
      << "        %f1_di = spirv.IAdd %gid, %f1_do : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_is0, ^f1_32, ^f1_16\n"
      << "        ^f1_32:\n";
  for (int w = 0; w < 4; ++w) {
    emit_n2n_f32("f1_" + std::to_string(w), "%f1_w" + std::to_string(w),
                 "%f1_o32_" + std::to_string(w));
  }
  out << "          %f1_v32 = spirv.CompositeConstruct %f1_o32_0, %f1_o32_1, %f1_o32_2, %f1_o32_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %f1_d32 = spirv.AccessChain %b0_v4i[%c0, %f1_di] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %f1_d32, %f1_v32 : vector<4xi32>\n"
      << "          spirv.Branch ^f1_d\n"
      << "        ^f1_16:\n";
  for (int w = 0; w < 4; ++w) {
    emit_n2n_16x2("f1_" + std::to_string(w), "%f1_w" + std::to_string(w),
                  "%f1_o16_" + std::to_string(w));
  }
  out << "          %f1_v16 = spirv.CompositeConstruct %f1_o16_0, %f1_o16_1, %f1_o16_2, %f1_o16_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %f1_d16 = spirv.AccessChain %b0_v4i[%c0, %f1_di] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %f1_d16, %f1_v16 : vector<4xi32>\n"
      << "          spirv.Branch ^f1_d\n"
      << "        ^f1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^n_fm1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fm_is2, ^fm2, ^fm0\n"
      // fast_mode 2: contiguous 8B v2i (2xf32 or 4x16b)
      << "        ^fm2:\n"
      << "          %f2_sp = spirv.AccessChain %b1_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %f2_sv = spirv.Load \"StorageBuffer\" %f2_sp : vector<2xi32>\n"
      << "          %f2_w0 = spirv.CompositeExtract %f2_sv[0 : i32] : vector<2xi32>\n"
      << "          %f2_w1 = spirv.CompositeExtract %f2_sv[1 : i32] : vector<2xi32>\n"
      << "          %f2_sh = spirv.Select %dt_is0, %c1, %c2 : i1, i32\n"
      << "          %f2_do = spirv.ShiftRightLogical %a11, %f2_sh : i32, i32\n"
      << "          %f2_di = spirv.IAdd %gid, %f2_do : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_is0, ^f2_32, ^f2_16\n"
      << "          ^f2_32:\n";
  emit_n2n_f32("f2_0", "%f2_w0", "%f2_o32_0");
  emit_n2n_f32("f2_1", "%f2_w1", "%f2_o32_1");
  out << "            %f2_v32 = spirv.CompositeConstruct %f2_o32_0, %f2_o32_1 : (i32, i32) -> vector<2xi32>\n"
      << "            %f2_d32 = spirv.AccessChain %b0_v2i[%c0, %f2_di] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f2_d32, %f2_v32 : vector<2xi32>\n"
      << "            spirv.Branch ^f2_d\n"
      << "          ^f2_16:\n";
  emit_n2n_16x2("f2_0", "%f2_w0", "%f2_o16_0");
  emit_n2n_16x2("f2_1", "%f2_w1", "%f2_o16_1");
  out << "            %f2_v16 = spirv.CompositeConstruct %f2_o16_0, %f2_o16_1 : (i32, i32) -> vector<2xi32>\n"
      << "            %f2_d16 = spirv.AccessChain %b0_v2i[%c0, %f2_di] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f2_d16, %f2_v16 : vector<2xi32>\n"
      << "            spirv.Branch ^f2_d\n"
      << "          ^f2_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm20_end\n"
      // fast_mode 0: general 1D-3D strided scalar
      << "        ^fm0:\n";
  b214::emit_decomp_1d3d(out, "f0", "%gid", "%a7", "%f0_k0", "%f0_k1", "%f0_k2");
  out << "          %f0_m0 = spirv.IMul %f0_k0, %a8 : i32\n"
      << "          %f0_m1 = spirv.IMul %f0_k1, %a9 : i32\n"
      << "          %f0_m2 = spirv.IMul %f0_k2, %a10 : i32\n"
      << "          %f0_s01 = spirv.IAdd %f0_m0, %f0_m1 : i32\n"
      << "          %f0_si = spirv.IAdd %f0_s01, %f0_m2 : i32\n"
      << "          %f0_di = spirv.IAdd %gid, %a11 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_is0, ^f0_32, ^f0_16\n"
      << "          ^f0_32:\n"
      << "            %f0_sp32 = spirv.AccessChain %b1_i32[%c0, %f0_si] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %f0_sv32 = spirv.Load \"StorageBuffer\" %f0_sp32 : i32\n";
  emit_n2n_f32("f0", "%f0_sv32", "%f0_ov32");
  out << "            %f0_dp32 = spirv.AccessChain %b0_i32[%c0, %f0_di] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f0_dp32, %f0_ov32 : i32\n"
      << "            spirv.Branch ^f0_d\n"
      << "          ^f0_16:\n"
      << "            %f0_sp16 = spirv.AccessChain %b1_i16[%c0, %f0_si] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            %f0_sr16 = spirv.Load \"StorageBuffer\" %f0_sp16 : i16\n"
      << "            %f0_su16 = spirv.UConvert %f0_sr16 : i16 to i32\n";
  emit_n2n_16("f0", "%f0_su16", "%f0_ov16");
  out << "            %f0_o16 = spirv.UConvert %f0_ov16 : i32 to i16\n"
      << "            %f0_dp16 = spirv.AccessChain %b0_i16[%c0, %f0_di] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f0_dp16, %f0_o16 : i16\n"
      << "            spirv.Branch ^f0_d\n"
      << "          ^f0_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm20_end\n"
      << "        ^fm20_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^fm_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^ret\n"
      << "    ^ret:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0, @arg0_i32, @arg0_v2i, @arg0_v4i, @arg1, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #205: metaflux_general_bool_reduce_lds
//   8 params = 2 SSBO (arg0 W, arg1 R) + 6 PushConstant (24 B),
//   64 B LDS (`@shRed[16 x i32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b214_bool_reduce_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformBallot, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupLocalInvocationId__ built_in(\"SubgroupLocalInvocationId\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shRed : !spirv.ptr<!spirv.array<16 x i32>, Workgroup>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 8U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Scalar element nonzero test at %b1[el_idx] respecting eb_code & float_nz -> %v_nz (i32 0/1)
  auto emit_scalar_elem_nz = [&](const std::string& tag, const std::string& el_idx,
                                 const std::string& out_nz) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %eb_is0, ^se0_" << tag << ", ^sen0_" << tag
        << "\n"
        << "            ^se0_" << tag << ":\n"
        << "              %sep0_" << tag << " = spirv.AccessChain %b1_i8[%c0, " << el_idx
        << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %sev0_" << tag << " = spirv.Load \"StorageBuffer\" %sep0_" << tag
        << " : i8\n"
        << "              %seu0_" << tag << " = spirv.UConvert %sev0_" << tag << " : i8 to i32\n"
        << "              spirv.Store \"Function\" %v_nz, %seu0_" << tag << " : i32\n"
        << "              spirv.Branch ^sed_" << tag << "\n"
        << "            ^sen0_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb_is1, ^se1_" << tag << ", ^sen1_" << tag
        << "\n"
        << "              ^se1_" << tag << ":\n"
        << "                %sep1_" << tag << " = spirv.AccessChain %b1_i16[%c0, " << el_idx
        << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %sev1_" << tag << " = spirv.Load \"StorageBuffer\" %sep1_" << tag
        << " : i16\n"
        << "                %seu1_" << tag << " = spirv.UConvert %sev1_" << tag << " : i16 to i32\n"
        << "                %sem1_" << tag << " = spirv.BitwiseAnd %seu1_" << tag
        << ", %fmask_16 : i32\n"
        << "                spirv.Store \"Function\" %v_nz, %sem1_" << tag << " : i32\n"
        << "                spirv.Branch ^se1d_" << tag << "\n"
        << "              ^sen1_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb_is2, ^se2_" << tag << ", ^se3_" << tag
        << "\n"
        << "                ^se2_" << tag << ":\n"
        << "                  %sep2_" << tag << " = spirv.AccessChain %b1_i32[%c0, " << el_idx
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %sev2_" << tag << " = spirv.Load \"StorageBuffer\" %sep2_" << tag
        << " : i32\n"
        << "                  %sem2_" << tag << " = spirv.BitwiseAnd %sev2_" << tag
        << ", %fmask_32 : i32\n"
        << "                  spirv.Store \"Function\" %v_nz, %sem2_" << tag << " : i32\n"
        << "                  spirv.Branch ^se2d_" << tag << "\n"
        << "                ^se3_" << tag << ":\n"
        << "                  %sep3_" << tag << " = spirv.AccessChain %b1_v2i[%c0, " << el_idx
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %sev3_" << tag << " = spirv.Load \"StorageBuffer\" %sep3_" << tag
        << " : vector<2xi32>\n"
        << "                  %sel3_" << tag << " = spirv.CompositeExtract %sev3_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "                  %seh3_" << tag << " = spirv.CompositeExtract %sev3_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "                  %seo3_" << tag << " = spirv.BitwiseOr %sel3_" << tag << ", %seh3_"
        << tag << " : i32\n"
        << "                  spirv.Store \"Function\" %v_nz, %seo3_" << tag << " : i32\n"
        << "                  spirv.Branch ^se2d_" << tag << "\n"
        << "                ^se2d_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^se1d_" << tag << "\n"
        << "              ^se1d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sed_" << tag << "\n"
        << "            ^sed_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %snzv_" << tag << " = spirv.Load \"Function\" %v_nz : i32\n"
        << "            " << out_nz << " = spirv.INotEqual %snzv_" << tag << ", %c0 : i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_nz = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_7fffffff = spirv.Constant 2147483647 : i32\n"
      << "    %c_7fff7fff = spirv.Constant 2147450879 : i32\n"
      << "    %c_80008000 = spirv.Constant -2147450880 : i32\n"
      << "    %c_7f7f = spirv.Constant 2139062143 : i32\n"
      << "    %c_8080 = spirv.Constant -2139062144 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c1_i8 = spirv.Constant 1 : i8\n"
      << "    %shr = spirv.mlir.addressof @shRed : !spirv.ptr<!spirv.array<16 x i32>, Workgroup>\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0 : " << b211::kSbI8 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1 : " << b211::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b211::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 8U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %plid = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lidv = spirv.Load \"Input\" %plid : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lidv[0 : i32] : vector<3xi32>\n"
      << "    %pwid = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %widv = spirv.Load \"Input\" %pwid : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %widv[0 : i32] : vector<3xi32>\n"
      << "    %pgid = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gidv = spirv.Load \"Input\" %pgid : vector<3xi32>\n"
      << "    %gid = spirv.CompositeExtract %gidv[0 : i32] : vector<3xi32>\n"
      << "    %psgs = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %sg_sz = spirv.Load \"Input\" %psgs : i32\n"
      << "    %plne = spirv.mlir.addressof @__builtin_var_SubgroupLocalInvocationId__ : !spirv.ptr<i32, Input>\n"
      << "    %lane = spirv.Load \"Input\" %plne : i32\n"
      << "    %is_sg64 = spirv.UGreaterThanEqual %sg_sz, %c64 : i32\n"
      << "    %w_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %warp_id = spirv.ShiftRightLogical %tid, %w_sh : i32, i32\n"
      << "    %num_warps = spirv.Select %is_sg64, %c2, %c4 : i1, i32\n"
      // Decode flags (%a4)
      << "    %any_b = spirv.BitwiseAnd %a4, %c1 : i32\n"
      << "    %is_any = spirv.INotEqual %any_b, %c0 : i32\n"
      << "    %eb_s = spirv.ShiftRightLogical %a4, %c1 : i32, i32\n"
      << "    %eb_c = spirv.BitwiseAnd %eb_s, %c3 : i32\n"
      << "    %eb_is0 = spirv.IEqual %eb_c, %c0 : i32\n"
      << "    %eb_is1 = spirv.IEqual %eb_c, %c1 : i32\n"
      << "    %eb_is2 = spirv.IEqual %eb_c, %c2 : i32\n"
      << "    %sm_s = spirv.ShiftRightLogical %a4, %c3 : i32, i32\n"
      << "    %sub_mode = spirv.BitwiseAnd %sm_s, %c3 : i32\n"
      << "    %is_sm2 = spirv.IEqual %sub_mode, %c2 : i32\n"
      << "    %is_sm1 = spirv.IEqual %sub_mode, %c1 : i32\n"
      << "    %fnz_b = spirv.BitwiseAnd %a4, %c32 : i32\n"
      << "    %float_nz = spirv.INotEqual %fnz_b, %c0 : i32\n"
      << "    %v16_b = spirv.BitwiseAnd %a4, %c64 : i32\n"
      << "    %vec16_ok = spirv.INotEqual %v16_b, %c0 : i32\n"
      << "    %fmask_16 = spirv.Select %float_nz, %c_7fff, %c_m1 : i1, i32\n"
      << "    %fmask_16x2 = spirv.Select %float_nz, %c_7fff7fff, %c_m1 : i1, i32\n"
      << "    %fmask_32 = spirv.Select %float_nz, %c_7fffffff, %c_m1 : i1, i32\n"
      << "    %fm_v0 = spirv.Select %eb_is1, %fmask_16x2, %c_m1 : i1, i32\n"
      << "    %fmask_w = spirv.Select %eb_is2, %fmask_32, %fm_v0 : i1, i32\n"
      << "    %rs_z = spirv.IEqual %a5, %c0 : i32\n"
      << "    %rstride = spirv.Select %rs_z, %a3, %a5 : i1, i32\n"
      << "    %init_acc = spirv.Select %is_any, %c0, %c1 : i1, i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_sm2, ^sm2, ^wg_mode\n"
      // ===================================================================
      // sub_mode 2: small_rows_1thr (1 thread per row, grid_x = ceil(rows/128))
      // ===================================================================
      << "    ^sm2:\n"
      << "      %s2_ok = spirv.ULessThan %gid, %a2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %s2_ok, ^s2_go, ^s2_ret\n"
      << "      ^s2_go:\n"
      << "        %s2_rm = spirv.IMul %gid, %rstride : i32\n"
      << "        %s2_base = spirv.IAdd %a6, %s2_rm : i32\n"
      << "        spirv.Store \"Function\" %v_acc, %init_acc : i32\n"
      << "        spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^s2_lh\n"
      << "        ^s2_lh:\n"
      << "          %s2_j = spirv.Load \"Function\" %v_i : i32\n"
      << "          %s2_jc = spirv.ULessThan %s2_j, %a3 : i32\n"
      << "          spirv.BranchConditional %s2_jc, ^s2_lb, ^s2_lm\n"
      << "        ^s2_lb:\n"
      << "          %s2_el = spirv.IAdd %s2_base, %s2_j : i32\n";
  emit_scalar_elem_nz("s2", "%s2_el", "%s2_nz");
  out << "          %s2_nzi = spirv.Select %s2_nz, %c1, %c0 : i1, i32\n"
      << "          %s2_a0 = spirv.Load \"Function\" %v_acc : i32\n"
      << "          %s2_or = spirv.BitwiseOr %s2_a0, %s2_nzi : i32\n"
      << "          %s2_an = spirv.BitwiseAnd %s2_a0, %s2_nzi : i32\n"
      << "          %s2_na = spirv.Select %is_any, %s2_or, %s2_an : i1, i32\n"
      << "          spirv.Store \"Function\" %v_acc, %s2_na : i32\n"
      << "          %s2_jn = spirv.IAdd %s2_j, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %s2_jn : i32\n"
      << "          spirv.Branch ^s2_lh\n"
      << "        ^s2_lm:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %s2_fa = spirv.Load \"Function\" %v_acc : i32\n"
      << "        %s2_fb = spirv.INotEqual %s2_fa, %c0 : i32\n"
      << "        %s2_ov = spirv.Select %s2_fb, %c1_i8, %c0_i8 : i1, i8\n"
      << "        %s2_dp = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "        spirv.Store \"StorageBuffer\" %s2_dp, %s2_ov : i8\n"
      << "        spirv.Branch ^s2_ret\n"
      << "      ^s2_ret:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // ===================================================================
      // sub_mode 0 (row_wg) & sub_mode 1 (multi_wg_tile): 16B v4i SWAR + Ballot + LDS!
      // ===================================================================
      << "    ^wg_mode:\n"
      << "      %wm_t0 = spirv.IMul %wid, %a3 : i32\n"
      << "      %wm_r0 = spirv.IMul %wid, %rstride : i32\n"
      << "      %wm_w0 = spirv.IEqual %wid, %c0 : i32\n"
      << "      %wm_t_in = spirv.ULessThan %wm_t0, %a2 : i32\n"
      << "      %wm_s1_ok = spirv.LogicalOr %wm_w0, %wm_t_in : i1\n"
      << "      %wm_s0_ok = spirv.ULessThan %wid, %a2 : i32\n"
      << "      %wm_ok = spirv.Select %is_sm1, %wm_s1_ok, %wm_s0_ok : i1, i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %wm_ok, ^wm_go, ^wm_ret\n"
      << "      ^wm_go:\n"
      << "        %wm_rel = spirv.Select %is_sm1, %wm_t0, %wm_r0 : i1, i32\n"
      << "        %wm_start = spirv.IAdd %a6, %wm_rel : i32\n"
      << "        %wm_rem0 = spirv.ISub %a2, %wm_t0 : i32\n"
      << "        %wm_rem = spirv.Select %wm_t_in, %wm_rem0, %c0 : i1, i32\n"
      << "        %wm_rl = spirv.ULessThan %wm_rem, %a3 : i32\n"
      << "        %wm_len1 = spirv.Select %wm_rl, %wm_rem, %a3 : i1, i32\n"
      << "        %wm_len = spirv.Select %is_sm1, %wm_len1, %a3 : i1, i32\n"
      << "        %vsh = spirv.ISub %c4, %eb_c : i32\n"
      << "        %epv = spirv.ShiftLeftLogical %c1, %vsh : i32, i32\n"
      << "        %epvm1 = spirv.ISub %epv, %c1 : i32\n"
      << "        %sal_b = spirv.BitwiseAnd %wm_start, %epvm1 : i32\n"
      << "        %sal_ok = spirv.IEqual %sal_b, %c0 : i32\n"
      << "        %use_v16 = spirv.LogicalAnd %vec16_ok, %sal_ok : i1\n"
      << "        %nv16_0 = spirv.ShiftRightLogical %wm_len, %vsh : i32, i32\n"
      << "        %nv16 = spirv.Select %use_v16, %nv16_0, %c0 : i1, i32\n"
      << "        %tail_st = spirv.ShiftLeftLogical %nv16, %vsh : i32, i32\n"
      << "        spirv.Store \"Function\" %v_acc, %init_acc : i32\n"
      << "        %has_v16 = spirv.UGreaterThan %nv16, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %has_v16, ^v16_go, ^v16_end\n"
      << "        ^v16_go:\n"
      << "          %vbase = spirv.ShiftRightLogical %wm_start, %vsh : i32, i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_any, ^v16_any, ^v16_all\n"
      // 16B v4i ANY loop: 4x bitwise OR per 16B!
      << "          ^v16_any:\n"
      << "            spirv.Store \"Function\" %v_o0, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_o1, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_o2, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_o3, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^va_h\n"
      << "            ^va_h:\n"
      << "              %va_i = spirv.Load \"Function\" %v_i : i32\n"
      << "              %va_c = spirv.ULessThan %va_i, %nv16 : i32\n"
      << "              spirv.BranchConditional %va_c, ^va_b, ^va_m\n"
      << "            ^va_b:\n"
      << "              %va_ix = spirv.IAdd %vbase, %va_i : i32\n"
      << "              %va_p = spirv.AccessChain %b1_v4i[%c0, %va_ix] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %va_v = spirv.Load \"StorageBuffer\" %va_p : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %va_w" << ks << " = spirv.CompositeExtract %va_v[" << k
        << " : i32] : vector<4xi32>\n"
        << "              %va_m" << ks << " = spirv.BitwiseAnd %va_w" << ks << ", %fmask_w : i32\n"
        << "              %va_p" << ks << " = spirv.Load \"Function\" %v_o" << ks << " : i32\n"
        << "              %va_n" << ks << " = spirv.BitwiseOr %va_p" << ks << ", %va_m" << ks
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_o" << ks << ", %va_n" << ks << " : i32\n";
  }
  out << "              %va_in = spirv.IAdd %va_i, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %va_in : i32\n"
      << "              spirv.Branch ^va_h\n"
      << "            ^va_m:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %va_f0 = spirv.Load \"Function\" %v_o0 : i32\n"
      << "            %va_f1 = spirv.Load \"Function\" %v_o1 : i32\n"
      << "            %va_f2 = spirv.Load \"Function\" %v_o2 : i32\n"
      << "            %va_f3 = spirv.Load \"Function\" %v_o3 : i32\n"
      << "            %va_u0 = spirv.BitwiseOr %va_f0, %va_f1 : i32\n"
      << "            %va_u1 = spirv.BitwiseOr %va_f2, %va_f3 : i32\n"
      << "            %va_u = spirv.BitwiseOr %va_u0, %va_u1 : i32\n"
      << "            %va_hit = spirv.INotEqual %va_u, %c0 : i32\n"
      << "            %va_ai = spirv.Select %va_hit, %c1, %c0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %va_ai : i32\n"
      << "            spirv.Branch ^v16_ad\n"
      // 16B v4i ALL loop: SWAR 16x1B / 8x2B / 4x4B / 2x8B!
      << "          ^v16_all:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_is0, ^vl_0, ^vl_n0\n"
      << "            ^vl_0:\n"
      << "              spirv.Store \"Function\" %v_o0, %c_8080 : i32\n"
      << "              spirv.Store \"Function\" %v_o1, %c_8080 : i32\n"
      << "              spirv.Store \"Function\" %v_o2, %c_8080 : i32\n"
      << "              spirv.Store \"Function\" %v_o3, %c_8080 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^vl0_h\n"
      << "              ^vl0_h:\n"
      << "                %vl0_i = spirv.Load \"Function\" %v_i : i32\n"
      << "                %vl0_c = spirv.ULessThan %vl0_i, %nv16 : i32\n"
      << "                spirv.BranchConditional %vl0_c, ^vl0_b, ^vl0_m\n"
      << "              ^vl0_b:\n"
      << "                %vl0_ix = spirv.IAdd %vbase, %vl0_i : i32\n"
      << "                %vl0_p = spirv.AccessChain %b1_v4i[%c0, %vl0_ix] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %vl0_v = spirv.Load \"StorageBuffer\" %vl0_p : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %vl0_w" << ks << " = spirv.CompositeExtract %vl0_v[" << k
        << " : i32] : vector<4xi32>\n"
        << "                %vl0_a" << ks << " = spirv.BitwiseAnd %vl0_w" << ks << ", %c_7f7f : i32\n"
        << "                %vl0_s" << ks << " = spirv.IAdd %vl0_a" << ks << ", %c_7f7f : i32\n"
        << "                %vl0_r" << ks << " = spirv.BitwiseOr %vl0_s" << ks << ", %vl0_w" << ks
        << " : i32\n"
        << "                %vl0_p" << ks << " = spirv.Load \"Function\" %v_o" << ks << " : i32\n"
        << "                %vl0_n" << ks << " = spirv.BitwiseAnd %vl0_p" << ks << ", %vl0_r" << ks
        << " : i32\n"
        << "                spirv.Store \"Function\" %v_o" << ks << ", %vl0_n" << ks << " : i32\n";
  }
  out << "                %vl0_in = spirv.IAdd %vl0_i, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_i, %vl0_in : i32\n"
      << "                spirv.Branch ^vl0_h\n"
      << "              ^vl0_m:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %vl0_f0 = spirv.Load \"Function\" %v_o0 : i32\n"
      << "              %vl0_f1 = spirv.Load \"Function\" %v_o1 : i32\n"
      << "              %vl0_f2 = spirv.Load \"Function\" %v_o2 : i32\n"
      << "              %vl0_f3 = spirv.Load \"Function\" %v_o3 : i32\n"
      << "              %vl0_u0 = spirv.BitwiseAnd %vl0_f0, %vl0_f1 : i32\n"
      << "              %vl0_u1 = spirv.BitwiseAnd %vl0_f2, %vl0_f3 : i32\n"
      << "              %vl0_u = spirv.BitwiseAnd %vl0_u0, %vl0_u1 : i32\n"
      << "              %vl0_ok = spirv.IEqual %vl0_u, %c_8080 : i32\n"
      << "              %vl0_ai = spirv.Select %vl0_ok, %c1, %c0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_acc, %vl0_ai : i32\n"
      << "              spirv.Branch ^vl_d\n"
      << "            ^vl_n0:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb_is1, ^vl_1, ^vl_23\n"
      << "              ^vl_1:\n"
      << "                spirv.Store \"Function\" %v_o0, %c_80008000 : i32\n"
      << "                spirv.Store \"Function\" %v_o1, %c_80008000 : i32\n"
      << "                spirv.Store \"Function\" %v_o2, %c_80008000 : i32\n"
      << "                spirv.Store \"Function\" %v_o3, %c_80008000 : i32\n"
      << "                spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^vl1_h\n"
      << "                ^vl1_h:\n"
      << "                  %vl1_i = spirv.Load \"Function\" %v_i : i32\n"
      << "                  %vl1_c = spirv.ULessThan %vl1_i, %nv16 : i32\n"
      << "                  spirv.BranchConditional %vl1_c, ^vl1_b, ^vl1_m\n"
      << "                ^vl1_b:\n"
      << "                  %vl1_ix = spirv.IAdd %vbase, %vl1_i : i32\n"
      << "                  %vl1_p = spirv.AccessChain %b1_v4i[%c0, %vl1_ix] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vl1_v = spirv.Load \"StorageBuffer\" %vl1_p : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                  %vl1_w" << ks << " = spirv.CompositeExtract %vl1_v[" << k
        << " : i32] : vector<4xi32>\n"
        << "                  %vl1_m" << ks << " = spirv.BitwiseAnd %vl1_w" << ks
        << ", %fmask_16x2 : i32\n"
        << "                  %vl1_a" << ks << " = spirv.BitwiseAnd %vl1_m" << ks
        << ", %c_7fff7fff : i32\n"
        << "                  %vl1_s" << ks << " = spirv.IAdd %vl1_a" << ks
        << ", %c_7fff7fff : i32\n"
        << "                  %vl1_r" << ks << " = spirv.BitwiseOr %vl1_s" << ks << ", %vl1_m" << ks
        << " : i32\n"
        << "                  %vl1_p" << ks << " = spirv.Load \"Function\" %v_o" << ks << " : i32\n"
        << "                  %vl1_n" << ks << " = spirv.BitwiseAnd %vl1_p" << ks << ", %vl1_r" << ks
        << " : i32\n"
        << "                  spirv.Store \"Function\" %v_o" << ks << ", %vl1_n" << ks << " : i32\n";
  }
  out << "                  %vl1_in = spirv.IAdd %vl1_i, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_i, %vl1_in : i32\n"
      << "                  spirv.Branch ^vl1_h\n"
      << "                ^vl1_m:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %vl1_f0 = spirv.Load \"Function\" %v_o0 : i32\n"
      << "                %vl1_f1 = spirv.Load \"Function\" %v_o1 : i32\n"
      << "                %vl1_f2 = spirv.Load \"Function\" %v_o2 : i32\n"
      << "                %vl1_f3 = spirv.Load \"Function\" %v_o3 : i32\n"
      << "                %vl1_u0 = spirv.BitwiseAnd %vl1_f0, %vl1_f1 : i32\n"
      << "                %vl1_u1 = spirv.BitwiseAnd %vl1_f2, %vl1_f3 : i32\n"
      << "                %vl1_u = spirv.BitwiseAnd %vl1_u0, %vl1_u1 : i32\n"
      << "                %vl1_ok = spirv.IEqual %vl1_u, %c_80008000 : i32\n"
      << "                %vl1_ai = spirv.Select %vl1_ok, %c1, %c0 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_acc, %vl1_ai : i32\n"
      << "                spirv.Branch ^vl1_d\n"
      << "              ^vl_23:\n"
      << "                spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^vl2_h\n"
      << "                ^vl2_h:\n"
      << "                  %vl2_i = spirv.Load \"Function\" %v_i : i32\n"
      << "                  %vl2_c = spirv.ULessThan %vl2_i, %nv16 : i32\n"
      << "                  spirv.BranchConditional %vl2_c, ^vl2_b, ^vl2_m\n"
      << "                ^vl2_b:\n"
      << "                  %vl2_ix = spirv.IAdd %vbase, %vl2_i : i32\n"
      << "                  %vl2_p = spirv.AccessChain %b1_v4i[%c0, %vl2_ix] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %vl2_v = spirv.Load \"StorageBuffer\" %vl2_p : vector<4xi32>\n"
      << "                  %vl2_w0 = spirv.CompositeExtract %vl2_v[0 : i32] : vector<4xi32>\n"
      << "                  %vl2_w1 = spirv.CompositeExtract %vl2_v[1 : i32] : vector<4xi32>\n"
      << "                  %vl2_w2 = spirv.CompositeExtract %vl2_v[2 : i32] : vector<4xi32>\n"
      << "                  %vl2_w3 = spirv.CompositeExtract %vl2_v[3 : i32] : vector<4xi32>\n"
      << "                  %vl2_m0 = spirv.BitwiseAnd %vl2_w0, %fmask_w : i32\n"
      << "                  %vl2_m1 = spirv.BitwiseAnd %vl2_w1, %fmask_w : i32\n"
      << "                  %vl2_m2 = spirv.BitwiseAnd %vl2_w2, %fmask_w : i32\n"
      << "                  %vl2_m3 = spirv.BitwiseAnd %vl2_w3, %fmask_w : i32\n"
      << "                  %vl2_q0 = spirv.BitwiseOr %vl2_w0, %vl2_w1 : i32\n"
      << "                  %vl2_q1 = spirv.BitwiseOr %vl2_w2, %vl2_w3 : i32\n"
      << "                  %vl2_n0 = spirv.INotEqual %vl2_m0, %c0 : i32\n"
      << "                  %vl2_n1 = spirv.INotEqual %vl2_m1, %c0 : i32\n"
      << "                  %vl2_n2 = spirv.INotEqual %vl2_m2, %c0 : i32\n"
      << "                  %vl2_n3 = spirv.INotEqual %vl2_m3, %c0 : i32\n"
      << "                  %vl2_a0 = spirv.LogicalAnd %vl2_n0, %vl2_n1 : i1\n"
      << "                  %vl2_a1 = spirv.LogicalAnd %vl2_n2, %vl2_n3 : i1\n"
      << "                  %vl2_ok4 = spirv.LogicalAnd %vl2_a0, %vl2_a1 : i1\n"
      << "                  %vl2_qn0 = spirv.INotEqual %vl2_q0, %c0 : i32\n"
      << "                  %vl2_qn1 = spirv.INotEqual %vl2_q1, %c0 : i32\n"
      << "                  %vl2_ok8 = spirv.LogicalAnd %vl2_qn0, %vl2_qn1 : i1\n"
      << "                  %vl2_ok = spirv.Select %eb_is2, %vl2_ok4, %vl2_ok8 : i1, i1\n"
      << "                  %vl2_oki = spirv.Select %vl2_ok, %c1, %c0 : i1, i32\n"
      << "                  %vl2_pa = spirv.Load \"Function\" %v_acc : i32\n"
      << "                  %vl2_na = spirv.BitwiseAnd %vl2_pa, %vl2_oki : i32\n"
      << "                  spirv.Store \"Function\" %v_acc, %vl2_na : i32\n"
      << "                  %vl2_in = spirv.IAdd %vl2_i, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_i, %vl2_in : i32\n"
      << "                  spirv.Branch ^vl2_h\n"
      << "                ^vl2_m:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^vl1_d\n"
      << "              ^vl1_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vl_d\n"
      << "            ^vl_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v16_ad\n"
      << "          ^v16_ad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v16_end\n"
      << "        ^v16_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Scalar tail loop (handles unaligned rows & remainder after 16B v4i loop)
      << "        %t_i0 = spirv.IAdd %tail_st, %tid : i32\n"
      << "        spirv.Store \"Function\" %v_i, %t_i0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_h:\n"
      << "          %tl_i = spirv.Load \"Function\" %v_i : i32\n"
      << "          %tl_c = spirv.ULessThan %tl_i, %wm_len : i32\n"
      << "          spirv.BranchConditional %tl_c, ^tl_b, ^tl_m\n"
      << "        ^tl_b:\n"
      << "          %tl_el = spirv.IAdd %wm_start, %tl_i : i32\n";
  emit_scalar_elem_nz("tl", "%tl_el", "%tl_nz");
  out << "          %tl_nzi = spirv.Select %tl_nz, %c1, %c0 : i1, i32\n"
      << "          %tl_a0 = spirv.Load \"Function\" %v_acc : i32\n"
      << "          %tl_or = spirv.BitwiseOr %tl_a0, %tl_nzi : i32\n"
      << "          %tl_an = spirv.BitwiseAnd %tl_a0, %tl_nzi : i32\n"
      << "          %tl_na = spirv.Select %is_any, %tl_or, %tl_an : i1, i32\n"
      << "          spirv.Store \"Function\" %v_acc, %tl_na : i32\n"
      << "          %tl_in = spirv.IAdd %tl_i, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %tl_in : i32\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_m:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Wave32 + Wave64 Ballot + LDS reduction (1 single barrier!)
      << "        %fa = spirv.Load \"Function\" %v_acc : i32\n"
      << "        %fa_nz = spirv.INotEqual %fa, %c0 : i32\n"
      << "        %fa_z = spirv.IEqual %fa, %c0 : i32\n"
      << "        %bpred = spirv.Select %is_any, %fa_nz, %fa_z : i1, i1\n"
      << "        %bv = spirv.GroupNonUniformBallot <Subgroup> %bpred : vector<4xi32>\n"
      << "        %bv0 = spirv.CompositeExtract %bv[0 : i32] : vector<4xi32>\n"
      << "        %bv1r = spirv.CompositeExtract %bv[1 : i32] : vector<4xi32>\n"
      << "        %bv1 = spirv.Select %is_sg64, %bv1r, %c0 : i1, i32\n"
      << "        %bvor = spirv.BitwiseOr %bv0, %bv1 : i32\n"
      << "        %bhit = spirv.INotEqual %bvor, %c0 : i32\n"
      << "        %wres_any = spirv.Select %bhit, %c1, %c0 : i1, i32\n"
      << "        %wres_all = spirv.Select %bhit, %c0, %c1 : i1, i32\n"
      << "        %wres = spirv.Select %is_any, %wres_any, %wres_all : i1, i32\n"
      << "        %l0 = spirv.IEqual %lane, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %l0, ^wl, ^wle\n"
      << "        ^wl:\n"
      << "          %wlp = spirv.AccessChain %shr[%warp_id] : !spirv.ptr<!spirv.array<16 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "          spirv.Store \"Workgroup\" %wlp, %wres : i32\n"
      << "          spirv.Branch ^wle\n"
      << "        ^wle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        %t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %t0, ^fwr, ^fwre\n"
      << "        ^fwr:\n"
      << "          spirv.Store \"Function\" %v_acc, %init_acc : i32\n"
      << "          spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^fw_h\n"
      << "          ^fw_h:\n"
      << "            %fw_k = spirv.Load \"Function\" %v_i : i32\n"
      << "            %fw_c = spirv.ULessThan %fw_k, %num_warps : i32\n"
      << "            spirv.BranchConditional %fw_c, ^fw_b, ^fw_m\n"
      << "          ^fw_b:\n"
      << "            %fw_p = spirv.AccessChain %shr[%fw_k] : !spirv.ptr<!spirv.array<16 x i32>, Workgroup>, i32 -> "
      << b211::kPWgI32 << "\n"
      << "            %fw_v = spirv.Load \"Workgroup\" %fw_p : i32\n"
      << "            %fw_a0 = spirv.Load \"Function\" %v_acc : i32\n"
      << "            %fw_or = spirv.BitwiseOr %fw_a0, %fw_v : i32\n"
      << "            %fw_an = spirv.BitwiseAnd %fw_a0, %fw_v : i32\n"
      << "            %fw_na = spirv.Select %is_any, %fw_or, %fw_an : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %fw_na : i32\n"
      << "            %fw_kn = spirv.IAdd %fw_k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %fw_kn : i32\n"
      << "            spirv.Branch ^fw_h\n"
      << "          ^fw_m:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fw_f = spirv.Load \"Function\" %v_acc : i32\n"
      << "          %fw_fb = spirv.INotEqual %fw_f, %c0 : i32\n"
      << "          %fw_ov = spirv.Select %fw_fb, %c1_i8, %c0_i8 : i1, i8\n"
      << "          %fw_dp = spirv.AccessChain %b0_i8[%c0, %wid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %fw_dp, %fw_ov : i8\n"
      << "          spirv.Branch ^fwre\n"
      << "        ^fwre:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^wm_ret\n"
      << "      ^wm_ret:\n"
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
      << "@__builtin_var_GlobalInvocationId__, @__builtin_var_SubgroupSize__, "
      << "@__builtin_var_SubgroupLocalInvocationId__, @shRed, "
      << "@arg0, @arg1, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #206: metaflux_general_unary_pred
//   10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b214_unary_pred_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b211::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b211::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b211::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << b211::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b211::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Pure-integer IEEE float predicate (pred_op 0..4) -> i32 (0 or 1)
  auto emit_pred_int = [&](const std::string& tag, const std::string& u_ssa,
                           const std::string& abs_m, const std::string& pinf_m,
                           const std::string& ninf_m, const std::string& out_01) {
    out << "            %pr_ab_" << tag << " = spirv.BitwiseAnd " << u_ssa << ", " << abs_m
        << " : i32\n"
        << "            %pr_ni_" << tag << " = spirv.IEqual " << u_ssa << ", " << ninf_m
        << " : i32\n"
        << "            %pr_pi_" << tag << " = spirv.IEqual " << u_ssa << ", " << pinf_m
        << " : i32\n"
        << "            %pr_in_" << tag << " = spirv.IEqual %pr_ab_" << tag << ", " << pinf_m
        << " : i32\n"
        << "            %pr_na_" << tag << " = spirv.UGreaterThan %pr_ab_" << tag << ", " << pinf_m
        << " : i32\n"
        << "            %pr_fi_" << tag << " = spirv.ULessThan %pr_ab_" << tag << ", " << pinf_m
        << " : i32\n"
        << "            %pr_r3_" << tag << " = spirv.Select %po_is3, %pr_na_" << tag << ", %pr_fi_"
        << tag << " : i1, i1\n"
        << "            %pr_r2_" << tag << " = spirv.Select %po_is2, %pr_in_" << tag << ", %pr_r3_"
        << tag << " : i1, i1\n"
        << "            %pr_r1_" << tag << " = spirv.Select %po_is1, %pr_pi_" << tag << ", %pr_r2_"
        << tag << " : i1, i1\n"
        << "            %pr_ok_" << tag << " = spirv.Select %po_is0, %pr_ni_" << tag << ", %pr_r1_"
        << tag << " : i1, i1\n"
        << "            " << out_01 << " = spirv.Select %pr_ok_" << tag << ", %c1, %c0 : i1, i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c_0101 = spirv.Constant 16843009 : i32\n"
      << "    %c_7f7f = spirv.Constant 2139062143 : i32\n"
      << "    %c_8080 = spirv.Constant -2139062144 : i32\n"
      << "    %c_7c00 = spirv.Constant 31744 : i32\n"
      << "    %c_fc00 = spirv.Constant 64512 : i32\n"
      << "    %c_7f80 = spirv.Constant 32640 : i32\n"
      << "    %c_ff80 = spirv.Constant 65408 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7f800000 = spirv.Constant 2139095040 : i32\n"
      << "    %c_ff800000 = spirv.Constant -8388608 : i32\n"
      << "    %c_7fffffff = spirv.Constant 2147483647 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c1_i8 = spirv.Constant 1 : i8\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0 : " << b211::kSbI8 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b211::kSbI32Arr << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b211::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1 : " << b211::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b211::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b211::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b211::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b211::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %pgid = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gidv = spirv.Load \"Input\" %pgid : vector<3xi32>\n"
      << "    %gid = spirv.CompositeExtract %gidv[0 : i32] : vector<3xi32>\n"
      << "    %in_b = spirv.ULessThan %gid, %a2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_b, ^go, ^ret\n"
      << "    ^go:\n"
      << "      %dt = spirv.BitwiseAnd %a3, %c3 : i32\n"
      << "      %dt_is0 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_is1 = spirv.IEqual %dt, %c1 : i32\n"
      << "      %po_s = spirv.ShiftRightLogical %a3, %c2 : i32, i32\n"
      << "      %po = spirv.BitwiseAnd %po_s, %c7 : i32\n"
      << "      %po_is0 = spirv.IEqual %po, %c0 : i32\n"
      << "      %po_is1 = spirv.IEqual %po, %c1 : i32\n"
      << "      %po_is2 = spirv.IEqual %po, %c2 : i32\n"
      << "      %po_is3 = spirv.IEqual %po, %c3 : i32\n"
      << "      %po_is5 = spirv.IEqual %po, %c5 : i32\n"
      << "      %po_is6 = spirv.IEqual %po, %c6 : i32\n"
      << "      %fm_s = spirv.ShiftRightLogical %a3, %c5 : i32, i32\n"
      << "      %fm = spirv.BitwiseAnd %fm_s, %c3 : i32\n"
      << "      %fm_is1 = spirv.IEqual %fm, %c1 : i32\n"
      << "      %fm_is2 = spirv.IEqual %fm, %c2 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %a3, %c7 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %dm_is1 = spirv.IEqual %dm, %c1 : i32\n"
      << "      %dm_is2 = spirv.IEqual %dm, %c2 : i32\n"
      << "      %pinf16_m = spirv.Select %dt_is1, %c_7f80, %c_7c00 : i1, i32\n"
      << "      %ninf16_m = spirv.Select %dt_is1, %c_ff80, %c_fc00 : i1, i32\n"
      << "      %fv8 = spirv.BitwiseAnd %a4, %c255 : i32\n"
      << "      %fv32 = spirv.IMul %fv8, %c_0101 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fm_is2, ^fm2, ^n_fm2\n"
      // fast_mode 2: 16B v4i logical_not & fill_u8!
      << "      ^fm2:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %po_is6, ^f2_fill, ^f2_not\n"
      << "        ^f2_fill:\n"
      << "          %f2_fv = spirv.CompositeConstruct %fv32, %fv32, %fv32, %fv32 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %f2_fp = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %f2_fp, %f2_fv : vector<4xi32>\n"
      << "          spirv.Branch ^f2_d\n"
      << "        ^f2_not:\n"
      << "          %f2_sp = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %f2_sv = spirv.Load \"StorageBuffer\" %f2_sp : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "          %f2_w" << ks << " = spirv.CompositeExtract %f2_sv[" << k
        << " : i32] : vector<4xi32>\n";
    b214::emit_swar_u8x4_nz01(out, "f2_" + ks, "%f2_w" + ks, "%f2_z" + ks);
    out << "          %f2_o" << ks << " = spirv.BitwiseXor %f2_z" << ks << ", %c_0101 : i32\n";
  }
  out << "          %f2_ov = spirv.CompositeConstruct %f2_o0, %f2_o1, %f2_o2, %f2_o3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %f2_dp = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %f2_dp, %f2_ov : vector<4xi32>\n"
      << "          spirv.Branch ^f2_d\n"
      << "        ^f2_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^n_fm2:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fm_is1, ^fm1, ^fm0\n"
      // fast_mode 1: pack4 -> 4 bool outputs packed in 1 aligned u32 store!
      << "        ^fm1:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %po_is6, ^f1_fill, ^f1_nf\n"
      << "          ^f1_fill:\n"
      << "            %f1_fp = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f1_fp, %fv32 : i32\n"
      << "            spirv.Branch ^f1_d\n"
      << "          ^f1_nf:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %po_is5, ^f1_not, ^f1_fp2\n"
      << "            ^f1_not:\n"
      << "              %f1_np = spirv.AccessChain %b1_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %f1_nv = spirv.Load \"StorageBuffer\" %f1_np : i32\n";
  b214::emit_swar_u8x4_nz01(out, "f1n", "%f1_nv", "%f1_nz");
  out << "              %f1_no = spirv.BitwiseXor %f1_nz, %c_0101 : i32\n"
      << "              %f1_nd = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %f1_nd, %f1_no : i32\n"
      << "              spirv.Branch ^f1_nd2\n"
      << "            ^f1_fp2:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_is0, ^f1_32, ^f1_16\n"
      << "              ^f1_32:\n"
      << "                %f1_p32 = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %f1_v32 = spirv.Load \"StorageBuffer\" %f1_p32 : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %f1_3w" << ks << " = spirv.CompositeExtract %f1_v32[" << k
        << " : i32] : vector<4xi32>\n";
    emit_pred_int("f13_" + ks, "%f1_3w" + ks, "%c_7fffffff", "%c_7f800000", "%c_ff800000",
                  "%f1_3b" + ks);
  }
  out << "                %f1_3s1 = spirv.ShiftLeftLogical %f1_3b1, %c8 : i32, i32\n"
      << "                %f1_3s2 = spirv.ShiftLeftLogical %f1_3b2, %c16 : i32, i32\n"
      << "                %f1_3s3 = spirv.ShiftLeftLogical %f1_3b3, %c24 : i32, i32\n"
      << "                %f1_3o0 = spirv.BitwiseOr %f1_3b0, %f1_3s1 : i32\n"
      << "                %f1_3o1 = spirv.BitwiseOr %f1_3s2, %f1_3s3 : i32\n"
      << "                %f1_3pk = spirv.BitwiseOr %f1_3o0, %f1_3o1 : i32\n"
      << "                %f1_3dp = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %f1_3dp, %f1_3pk : i32\n"
      << "                spirv.Branch ^f1_fpd\n"
      << "              ^f1_16:\n"
      << "                %f1_p16 = spirv.AccessChain %b1_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %f1_v16 = spirv.Load \"StorageBuffer\" %f1_p16 : vector<2xi32>\n"
      << "                %f1_hw0 = spirv.CompositeExtract %f1_v16[0 : i32] : vector<2xi32>\n"
      << "                %f1_hw1 = spirv.CompositeExtract %f1_v16[1 : i32] : vector<2xi32>\n"
      << "                %f1_h0 = spirv.BitwiseAnd %f1_hw0, %c_ffff : i32\n"
      << "                %f1_h1 = spirv.ShiftRightLogical %f1_hw0, %c16 : i32, i32\n"
      << "                %f1_h2 = spirv.BitwiseAnd %f1_hw1, %c_ffff : i32\n"
      << "                %f1_h3 = spirv.ShiftRightLogical %f1_hw1, %c16 : i32, i32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    emit_pred_int("f1h_" + ks, "%f1_h" + ks, "%c_7fff", "%pinf16_m", "%ninf16_m", "%f1_hb" + ks);
  }
  out << "                %f1_hs1 = spirv.ShiftLeftLogical %f1_hb1, %c8 : i32, i32\n"
      << "                %f1_hs2 = spirv.ShiftLeftLogical %f1_hb2, %c16 : i32, i32\n"
      << "                %f1_hs3 = spirv.ShiftLeftLogical %f1_hb3, %c24 : i32, i32\n"
      << "                %f1_ho0 = spirv.BitwiseOr %f1_hb0, %f1_hs1 : i32\n"
      << "                %f1_ho1 = spirv.BitwiseOr %f1_hs2, %f1_hs3 : i32\n"
      << "                %f1_hpk = spirv.BitwiseOr %f1_ho0, %f1_ho1 : i32\n"
      << "                %f1_hdp = spirv.AccessChain %b0_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %f1_hdp, %f1_hpk : i32\n"
      << "                spirv.Branch ^f1_fpd\n"
      << "              ^f1_fpd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^f1_nd2\n"
      << "            ^f1_nd2:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f1_d\n"
      << "          ^f1_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm10_end\n"
      // fast_mode 0: general 1D-3D strided scalar
      << "        ^fm0:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %po_is6, ^f0_fill, ^f0_nf\n"
      << "          ^f0_fill:\n"
      << "            %f0_fb = spirv.UConvert %fv8 : i32 to i8\n"
      << "            %f0_fd = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %f0_fd, %f0_fb : i8\n"
      << "            spirv.Branch ^f0_d\n"
      << "          ^f0_nf:\n";
  b214::emit_decomp_1d3d(out, "f0", "%gid", "%a5", "%f0_k0", "%f0_k1", "%f0_k2");
  out << "            %f0_m0 = spirv.IMul %f0_k0, %a6 : i32\n"
      << "            %f0_m1 = spirv.IMul %f0_k1, %a7 : i32\n"
      << "            %f0_m2 = spirv.IMul %f0_k2, %a8 : i32\n"
      << "            %f0_s01 = spirv.IAdd %f0_m0, %f0_m1 : i32\n"
      << "            %f0_si = spirv.IAdd %f0_s01, %f0_m2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %po_is5, ^f0_not, ^f0_fp2\n"
      << "            ^f0_not:\n"
      << "              %f0_np = spirv.AccessChain %b1_i8[%c0, %f0_si] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %f0_nv = spirv.Load \"StorageBuffer\" %f0_np : i8\n"
      << "              %f0_nz = spirv.IEqual %f0_nv, %c0_i8 : i8\n"
      << "              %f0_no = spirv.Select %f0_nz, %c1_i8, %c0_i8 : i1, i8\n"
      << "              %f0_nd = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %f0_nd, %f0_no : i8\n"
      << "              spirv.Branch ^f0_nd2\n"
      << "            ^f0_fp2:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_is0, ^f0_32, ^f0_16\n"
      << "              ^f0_32:\n"
      << "                %f0_p32 = spirv.AccessChain %b1_i32[%c0, %f0_si] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %f0_v32 = spirv.Load \"StorageBuffer\" %f0_p32 : i32\n";
  emit_pred_int("f03", "%f0_v32", "%c_7fffffff", "%c_7f800000", "%c_ff800000", "%f0_3b");
  out << "                %f0_3o = spirv.UConvert %f0_3b : i32 to i8\n"
      << "                %f0_3d = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %f0_3d, %f0_3o : i8\n"
      << "                spirv.Branch ^f0_fpd\n"
      << "              ^f0_16:\n"
      << "                %f0_p16 = spirv.AccessChain %b1_i16[%c0, %f0_si] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %f0_r16 = spirv.Load \"StorageBuffer\" %f0_p16 : i16\n"
      << "                %f0_u16 = spirv.UConvert %f0_r16 : i16 to i32\n";
  emit_pred_int("f0h", "%f0_u16", "%c_7fff", "%pinf16_m", "%ninf16_m", "%f0_hb");
  out << "                %f0_ho = spirv.UConvert %f0_hb : i32 to i8\n"
      << "                %f0_hd = spirv.AccessChain %b0_i8[%c0, %gid] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %f0_hd, %f0_ho : i8\n"
      << "                spirv.Branch ^f0_fpd\n"
      << "              ^f0_fpd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^f0_nd2\n"
      << "            ^f0_nd2:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f0_d\n"
      << "          ^f0_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm10_end\n"
      << "        ^fm10_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fm_end\n"
      << "      ^fm_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^ret\n"
      << "    ^ret:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0, @arg0_i32, @arg0_v4i, @arg1, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel #207: metaflux_general_cast_u8_num
//   10 params = 2 SSBO (arg0 W, arg1 R) + 8 PushConstant (32 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b214_cast_u8_num_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, Float16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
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
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Decode raw u8 byte (in 0..255) -> exact signed i32 in [-128..255] according to is_bool_src & is_signed_byte
  auto emit_decode_byte = [&](const std::string& tag, const std::string& u8_i32,
                              const std::string& out_i32) {
    out << "            %db_nz_" << tag << " = spirv.INotEqual " << u8_i32 << ", %c0 : i32\n"
        << "            %db_bo_" << tag << " = spirv.Select %db_nz_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "            %db_sh_" << tag << " = spirv.ShiftLeftLogical " << u8_i32
        << ", %c24 : i32, i32\n"
        << "            %db_sx_" << tag << " = spirv.ShiftRightArithmetic %db_sh_" << tag
        << ", %c24 : i32, i32\n"
        << "            %db_nu_" << tag << " = spirv.Select %is_sbyte, %db_sx_" << tag << ", "
        << u8_i32 << " : i1, i32\n"
        << "            " << out_i32 << " = spirv.Select %is_bsrc, %db_bo_" << tag << ", %db_nu_"
        << tag << " : i1, i32\n";
  };

  // Convert signed i32 in [-128..255] -> 16-bit target (f16 / bf16 / i16) bits in u32 (0..65535)
  auto emit_i32_to_16bits = [&](const std::string& tag, const std::string& s_i32,
                                const std::string& out_u16) {
    out << "            %c16_f_" << tag << " = spirv.ConvertSToF " << s_i32 << " : i32 to f32\n"
        << "            %c16_h_" << tag << " = spirv.FConvert %c16_f_" << tag << " : f32 to f16\n"
        << "            %c16_hi_" << tag << " = spirv.Bitcast %c16_h_" << tag << " : f16 to i16\n"
        << "            %c16_hu_" << tag << " = spirv.UConvert %c16_hi_" << tag << " : i16 to i32\n"
        << "            %c16_fb_" << tag << " = spirv.Bitcast %c16_f_" << tag << " : f32 to i32\n"
        << "            %c16_bu_" << tag << " = spirv.ShiftRightLogical %c16_fb_" << tag
        << ", %c16 : i32, i32\n"
        << "            %c16_iu_" << tag << " = spirv.BitwiseAnd " << s_i32 << ", %c_ffff : i32\n"
        << "            %c16_v0_" << tag << " = spirv.Select %ndt_is1, %c16_hu_" << tag
        << ", %c16_bu_" << tag << " : i1, i32\n"
        << "            " << out_u16 << " = spirv.Select %ndt_is5, %c16_iu_" << tag << ", %c16_v0_"
        << tag << " : i1, i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nz = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fffffff = spirv.Constant 2147483647 : i32\n"
      << "    %c_7f7f = spirv.Constant 2139062143 : i32\n"
      << "    %c_8080 = spirv.Constant -2139062144 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %c1_i8 = spirv.Constant 1 : i8\n";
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
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "    %p_a" << i << " = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32 << "\n"
        << "    %q_a" << i << " = spirv.AccessChain %p_a" << i << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %q_a" << i << " : i32\n";
  }
  out << "    %pgid = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gidv = spirv.Load \"Input\" %pgid : vector<3xi32>\n"
      << "    %gid = spirv.CompositeExtract %gidv[0 : i32] : vector<3xi32>\n"
      << "    %in_b = spirv.ULessThan %gid, %a2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_b, ^go, ^ret\n"
      << "    ^go:\n"
      << "      %dir_b = spirv.BitwiseAnd %a3, %c1 : i32\n"
      << "      %is_to_bool = spirv.INotEqual %dir_b, %c0 : i32\n"
      << "      %ndt_s = spirv.ShiftRightLogical %a3, %c1 : i32, i32\n"
      << "      %ndt = spirv.BitwiseAnd %ndt_s, %c7 : i32\n"
      << "      %ndt_is0 = spirv.IEqual %ndt, %c0 : i32\n"
      << "      %ndt_is1 = spirv.IEqual %ndt, %c1 : i32\n"
      << "      %ndt_is2 = spirv.IEqual %ndt, %c2 : i32\n"
      << "      %ndt_is3 = spirv.IEqual %ndt, %c3 : i32\n"
      << "      %ndt_is4 = spirv.IEqual %ndt, %c4 : i32\n"
      << "      %ndt_is5 = spirv.IEqual %ndt, %c5 : i32\n"
      << "      %ndt_is6 = spirv.IEqual %ndt, %c6 : i32\n"
      << "      %ndt_is32 = spirv.LogicalOr %ndt_is0, %ndt_is3 : i1\n"
      << "      %ndt_16a = spirv.LogicalOr %ndt_is1, %ndt_is2 : i1\n"
      << "      %ndt_is16 = spirv.LogicalOr %ndt_16a, %ndt_is5 : i1\n"
      << "      %m32_nz = spirv.Select %ndt_is0, %c_7fffffff, %c_m1 : i1, i32\n"
      << "      %m16_nz = spirv.Select %ndt_16a, %c_7fff, %c_ffff : i1, i32\n"
      << "      %bs_b = spirv.BitwiseAnd %a3, %c16 : i32\n"
      << "      %is_bsrc = spirv.INotEqual %bs_b, %c0 : i32\n"
      << "      %sb_b = spirv.BitwiseAnd %a3, %c32 : i32\n"
      << "      %is_sbyte = spirv.INotEqual %sb_b, %c0 : i32\n"
      << "      %v4_b = spirv.BitwiseAnd %a3, %c64 : i32\n"
      << "      %vec4_ok = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %dm_s = spirv.ShiftRightLogical %a3, %c7 : i32, i32\n"
      << "      %dm = spirv.BitwiseAnd %dm_s, %c3 : i32\n"
      << "      %dm_is1 = spirv.IEqual %dm, %c1 : i32\n"
      << "      %dm_is2 = spirv.IEqual %dm, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_to_bool, ^to_bool, ^to_num\n"
      // ===================================================================
      // dir == 0: byte (bool / u8 / i8) -> numeric (mode 7 + u8/i8 casts!)
      // ===================================================================
      << "      ^to_num:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec4_ok, ^tn_v4, ^tn_sc\n"
      << "        ^tn_v4:\n"
      << "          %tn_sp = spirv.AccessChain %b1_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %tn_w = spirv.Load \"StorageBuffer\" %tn_sp : i32\n"
      << "          %tn_r0 = spirv.BitwiseAnd %tn_w, %c255 : i32\n"
      << "          %tn_s1 = spirv.ShiftRightLogical %tn_w, %c8 : i32, i32\n"
      << "          %tn_r1 = spirv.BitwiseAnd %tn_s1, %c255 : i32\n"
      << "          %tn_s2 = spirv.ShiftRightLogical %tn_w, %c16 : i32, i32\n"
      << "          %tn_r2 = spirv.BitwiseAnd %tn_s2, %c255 : i32\n"
      << "          %tn_r3 = spirv.ShiftRightLogical %tn_w, %c24 : i32, i32\n";
  for (int k = 0; k < 4; ++k) {
    emit_decode_byte("v4_" + std::to_string(k), "%tn_r" + std::to_string(k),
                     "%tn_i" + std::to_string(k));
  }
  out << "          %tn_do4 = spirv.ShiftRightLogical %a8, %c2 : i32, i32\n"
      << "          %tn_di4 = spirv.IAdd %gid, %tn_do4 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ndt_is32, ^tn4_32, ^tn4_n32\n"
      << "          ^tn4_32:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "            %tn4_f" << ks << " = spirv.ConvertSToF %tn_i" << ks << " : i32 to f32\n"
        << "            %tn4_fb" << ks << " = spirv.Bitcast %tn4_f" << ks << " : f32 to i32\n"
        << "            %tn4_o" << ks << " = spirv.Select %ndt_is0, %tn4_fb" << ks << ", %tn_i"
        << ks << " : i1, i32\n";
  }
  out << "            %tn4_v32 = spirv.CompositeConstruct %tn4_o0, %tn4_o1, %tn4_o2, %tn4_o3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %tn4_p32 = spirv.AccessChain %b0_v4i[%c0, %tn_di4] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %tn4_p32, %tn4_v32 : vector<4xi32>\n"
      << "            spirv.Branch ^tn4_d\n"
      << "          ^tn4_n32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ndt_is16, ^tn4_16, ^tn4_n16\n"
      << "            ^tn4_16:\n";
  for (int k = 0; k < 4; ++k) {
    emit_i32_to_16bits("v4_" + std::to_string(k), "%tn_i" + std::to_string(k),
                       "%tn4_h" + std::to_string(k));
  }
  out << "              %tn4_hs1 = spirv.ShiftLeftLogical %tn4_h1, %c16 : i32, i32\n"
      << "              %tn4_hs3 = spirv.ShiftLeftLogical %tn4_h3, %c16 : i32, i32\n"
      << "              %tn4_pk0 = spirv.BitwiseOr %tn4_h0, %tn4_hs1 : i32\n"
      << "              %tn4_pk1 = spirv.BitwiseOr %tn4_h2, %tn4_hs3 : i32\n"
      << "              %tn4_v16 = spirv.CompositeConstruct %tn4_pk0, %tn4_pk1 : (i32, i32) -> vector<2xi32>\n"
      << "              %tn4_p16 = spirv.AccessChain %b0_v2i[%c0, %tn_di4] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %tn4_p16, %tn4_v16 : vector<2xi32>\n"
      << "              spirv.Branch ^tn4_16d\n"
      << "            ^tn4_n16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ndt_is4, ^tn4_64, ^tn4_8\n"
      << "              ^tn4_64:\n"
      << "                %tn4_h64_0 = spirv.ShiftRightArithmetic %tn_i0, %c31 : i32, i32\n"
      << "                %tn4_h64_1 = spirv.ShiftRightArithmetic %tn_i1, %c31 : i32, i32\n"
      << "                %tn4_h64_2 = spirv.ShiftRightArithmetic %tn_i2, %c31 : i32, i32\n"
      << "                %tn4_h64_3 = spirv.ShiftRightArithmetic %tn_i3, %c31 : i32, i32\n"
      << "                %tn4_q0 = spirv.CompositeConstruct %tn_i0, %tn4_h64_0, %tn_i1, %tn4_h64_1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %tn4_q1 = spirv.CompositeConstruct %tn_i2, %tn4_h64_2, %tn_i3, %tn4_h64_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %tn4_qi0 = spirv.ShiftLeftLogical %tn_di4, %c1 : i32, i32\n"
      << "                %tn4_qi1 = spirv.IAdd %tn4_qi0, %c1 : i32\n"
      << "                %tn4_qp0 = spirv.AccessChain %b0_v4i[%c0, %tn4_qi0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %tn4_qp1 = spirv.AccessChain %b0_v4i[%c0, %tn4_qi1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tn4_qp0, %tn4_q0 : vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %tn4_qp1, %tn4_q1 : vector<4xi32>\n"
      << "                spirv.Branch ^tn4_64d\n"
      << "              ^tn4_8:\n"
      << "                %tn4_b0 = spirv.BitwiseAnd %tn_i0, %c255 : i32\n"
      << "                %tn4_b1 = spirv.BitwiseAnd %tn_i1, %c255 : i32\n"
      << "                %tn4_b2 = spirv.BitwiseAnd %tn_i2, %c255 : i32\n"
      << "                %tn4_b3 = spirv.BitwiseAnd %tn_i3, %c255 : i32\n"
      << "                %tn4_bs1 = spirv.ShiftLeftLogical %tn4_b1, %c8 : i32, i32\n"
      << "                %tn4_bs2 = spirv.ShiftLeftLogical %tn4_b2, %c16 : i32, i32\n"
      << "                %tn4_bs3 = spirv.ShiftLeftLogical %tn4_b3, %c24 : i32, i32\n"
      << "                %tn4_bo0 = spirv.BitwiseOr %tn4_b0, %tn4_bs1 : i32\n"
      << "                %tn4_bo1 = spirv.BitwiseOr %tn4_bs2, %tn4_bs3 : i32\n"
      << "                %tn4_bpk = spirv.BitwiseOr %tn4_bo0, %tn4_bo1 : i32\n"
      << "                %tn4_bp = spirv.AccessChain %b0_i32[%c0, %tn_di4] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tn4_bp, %tn4_bpk : i32\n"
      << "                spirv.Branch ^tn4_64d\n"
      << "              ^tn4_64d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tn4_16d\n"
      << "            ^tn4_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tn4_d\n"
      << "          ^tn4_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tn_end\n"
      // Scalar 1D-3D byte_to_num
      << "        ^tn_sc:\n";
  b214::emit_decomp_1d3d(out, "tns", "%gid", "%a4", "%tns_k0", "%tns_k1", "%tns_k2");
  out << "          %tns_m0 = spirv.IMul %tns_k0, %a5 : i32\n"
      << "          %tns_m1 = spirv.IMul %tns_k1, %a6 : i32\n"
      << "          %tns_m2 = spirv.IMul %tns_k2, %a7 : i32\n"
      << "          %tns_s01 = spirv.IAdd %tns_m0, %tns_m1 : i32\n"
      << "          %tns_si = spirv.IAdd %tns_s01, %tns_m2 : i32\n"
      << "          %tns_di = spirv.IAdd %gid, %a8 : i32\n"
      << "          %tns_sp = spirv.AccessChain %b1_i8[%c0, %tns_si] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "          %tns_sv = spirv.Load \"StorageBuffer\" %tns_sp : i8\n"
      << "          %tns_su = spirv.UConvert %tns_sv : i8 to i32\n";
  emit_decode_byte("sc", "%tns_su", "%tns_i");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ndt_is32, ^tns_32, ^tns_n32\n"
      << "          ^tns_32:\n"
      << "            %tns_f = spirv.ConvertSToF %tns_i : i32 to f32\n"
      << "            %tns_fb = spirv.Bitcast %tns_f : f32 to i32\n"
      << "            %tns_o32 = spirv.Select %ndt_is0, %tns_fb, %tns_i : i1, i32\n"
      << "            %tns_p32 = spirv.AccessChain %b0_i32[%c0, %tns_di] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %tns_p32, %tns_o32 : i32\n"
      << "            spirv.Branch ^tns_d\n"
      << "          ^tns_n32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ndt_is16, ^tns_16, ^tns_n16\n"
      << "            ^tns_16:\n";
  emit_i32_to_16bits("sc", "%tns_i", "%tns_u16");
  out << "              %tns_o16 = spirv.UConvert %tns_u16 : i32 to i16\n"
      << "              %tns_p16 = spirv.AccessChain %b0_i16[%c0, %tns_di] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %tns_p16, %tns_o16 : i16\n"
      << "              spirv.Branch ^tns_16d\n"
      << "            ^tns_n16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ndt_is4, ^tns_64, ^tns_8\n"
      << "              ^tns_64:\n"
      << "                %tns_hi = spirv.ShiftRightArithmetic %tns_i, %c31 : i32, i32\n"
      << "                %tns_v2 = spirv.CompositeConstruct %tns_i, %tns_hi : (i32, i32) -> vector<2xi32>\n"
      << "                %tns_p64 = spirv.AccessChain %b0_v2i[%c0, %tns_di] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tns_p64, %tns_v2 : vector<2xi32>\n"
      << "                spirv.Branch ^tns_64d\n"
      << "              ^tns_8:\n"
      << "                %tns_o8 = spirv.UConvert %tns_i : i32 to i8\n"
      << "                %tns_p8 = spirv.AccessChain %b0_i8[%c0, %tns_di] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tns_p8, %tns_o8 : i8\n"
      << "                spirv.Branch ^tns_64d\n"
      << "              ^tns_64d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tns_16d\n"
      << "            ^tns_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tns_d\n"
      << "          ^tns_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tn_end\n"
      << "        ^tn_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dir_end\n"
      // ===================================================================
      // dir == 1: numeric -> bool (exact -0.0 -> false, NaN -> true!)
      // ===================================================================
      << "      ^to_bool:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec4_ok, ^tb_v4, ^tb_sc\n"
      << "        ^tb_v4:\n"
      << "          %tb_do4 = spirv.ShiftRightLogical %a8, %c2 : i32, i32\n"
      << "          %tb_di4 = spirv.IAdd %gid, %tb_do4 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ndt_is32, ^tb4_32, ^tb4_n32\n"
      << "          ^tb4_32:\n"
      << "            %tb4_p32 = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %tb4_v32 = spirv.Load \"StorageBuffer\" %tb4_p32 : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "            %tb4_3w" << ks << " = spirv.CompositeExtract %tb4_v32[" << k
        << " : i32] : vector<4xi32>\n"
        << "            %tb4_3m" << ks << " = spirv.BitwiseAnd %tb4_3w" << ks << ", %m32_nz : i32\n"
        << "            %tb4_3n" << ks << " = spirv.INotEqual %tb4_3m" << ks << ", %c0 : i32\n"
        << "            %tb4_3b" << ks << " = spirv.Select %tb4_3n" << ks << ", %c1, %c0 : i1, i32\n";
  }
  out << "            %tb4_3s1 = spirv.ShiftLeftLogical %tb4_3b1, %c8 : i32, i32\n"
      << "            %tb4_3s2 = spirv.ShiftLeftLogical %tb4_3b2, %c16 : i32, i32\n"
      << "            %tb4_3s3 = spirv.ShiftLeftLogical %tb4_3b3, %c24 : i32, i32\n"
      << "            %tb4_3o0 = spirv.BitwiseOr %tb4_3b0, %tb4_3s1 : i32\n"
      << "            %tb4_3o1 = spirv.BitwiseOr %tb4_3s2, %tb4_3s3 : i32\n"
      << "            %tb4_3pk = spirv.BitwiseOr %tb4_3o0, %tb4_3o1 : i32\n"
      << "            %tb4_3dp = spirv.AccessChain %b0_i32[%c0, %tb_di4] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %tb4_3dp, %tb4_3pk : i32\n"
      << "            spirv.Branch ^tb4_d\n"
      << "          ^tb4_n32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ndt_is16, ^tb4_16, ^tb4_n16\n"
      << "            ^tb4_16:\n"
      << "              %tb4_p16 = spirv.AccessChain %b1_v2i[%c0, %gid] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %tb4_v16 = spirv.Load \"StorageBuffer\" %tb4_p16 : vector<2xi32>\n"
      << "              %tb4_hw0 = spirv.CompositeExtract %tb4_v16[0 : i32] : vector<2xi32>\n"
      << "              %tb4_hw1 = spirv.CompositeExtract %tb4_v16[1 : i32] : vector<2xi32>\n"
      << "              %tb4_h0 = spirv.BitwiseAnd %tb4_hw0, %m16_nz : i32\n"
      << "              %tb4_hs1 = spirv.ShiftRightLogical %tb4_hw0, %c16 : i32, i32\n"
      << "              %tb4_h1 = spirv.BitwiseAnd %tb4_hs1, %m16_nz : i32\n"
      << "              %tb4_h2 = spirv.BitwiseAnd %tb4_hw1, %m16_nz : i32\n"
      << "              %tb4_hs3 = spirv.ShiftRightLogical %tb4_hw1, %c16 : i32, i32\n"
      << "              %tb4_h3 = spirv.BitwiseAnd %tb4_hs3, %m16_nz : i32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %tb4_hn" << ks << " = spirv.INotEqual %tb4_h" << ks << ", %c0 : i32\n"
        << "              %tb4_hb" << ks << " = spirv.Select %tb4_hn" << ks << ", %c1, %c0 : i1, i32\n";
  }
  out << "              %tb4_1s1 = spirv.ShiftLeftLogical %tb4_hb1, %c8 : i32, i32\n"
      << "              %tb4_1s2 = spirv.ShiftLeftLogical %tb4_hb2, %c16 : i32, i32\n"
      << "              %tb4_1s3 = spirv.ShiftLeftLogical %tb4_hb3, %c24 : i32, i32\n"
      << "              %tb4_1o0 = spirv.BitwiseOr %tb4_hb0, %tb4_1s1 : i32\n"
      << "              %tb4_1o1 = spirv.BitwiseOr %tb4_1s2, %tb4_1s3 : i32\n"
      << "              %tb4_1pk = spirv.BitwiseOr %tb4_1o0, %tb4_1o1 : i32\n"
      << "              %tb4_1dp = spirv.AccessChain %b0_i32[%c0, %tb_di4] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %tb4_1dp, %tb4_1pk : i32\n"
      << "              spirv.Branch ^tb4_16d\n"
      << "            ^tb4_n16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ndt_is4, ^tb4_64, ^tb4_8\n"
      << "              ^tb4_64:\n"
      << "                %tb4_qi0 = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
      << "                %tb4_qi1 = spirv.IAdd %tb4_qi0, %c1 : i32\n"
      << "                %tb4_qp0 = spirv.AccessChain %b1_v4i[%c0, %tb4_qi0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %tb4_qp1 = spirv.AccessChain %b1_v4i[%c0, %tb4_qi1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %tb4_qv0 = spirv.Load \"StorageBuffer\" %tb4_qp0 : vector<4xi32>\n"
      << "                %tb4_qv1 = spirv.Load \"StorageBuffer\" %tb4_qp1 : vector<4xi32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string vn = (k < 2) ? "%tb4_qv0" : "%tb4_qv1";
    const int idx0 = (k & 1) * 2;
    out << "                %tb4_qa" << ks << " = spirv.CompositeExtract " << vn << "[" << idx0
        << " : i32] : vector<4xi32>\n"
        << "                %tb4_qb" << ks << " = spirv.CompositeExtract " << vn << "[" << (idx0 + 1)
        << " : i32] : vector<4xi32>\n"
        << "                %tb4_qo" << ks << " = spirv.BitwiseOr %tb4_qa" << ks << ", %tb4_qb" << ks
        << " : i32\n"
        << "                %tb4_qn" << ks << " = spirv.INotEqual %tb4_qo" << ks << ", %c0 : i32\n"
        << "                %tb4_qz" << ks << " = spirv.Select %tb4_qn" << ks
        << ", %c1, %c0 : i1, i32\n";
  }
  out << "                %tb4_qs1 = spirv.ShiftLeftLogical %tb4_qz1, %c8 : i32, i32\n"
      << "                %tb4_qs2 = spirv.ShiftLeftLogical %tb4_qz2, %c16 : i32, i32\n"
      << "                %tb4_qs3 = spirv.ShiftLeftLogical %tb4_qz3, %c24 : i32, i32\n"
      << "                %tb4_qu0 = spirv.BitwiseOr %tb4_qz0, %tb4_qs1 : i32\n"
      << "                %tb4_qu1 = spirv.BitwiseOr %tb4_qs2, %tb4_qs3 : i32\n"
      << "                %tb4_qpk = spirv.BitwiseOr %tb4_qu0, %tb4_qu1 : i32\n"
      << "                %tb4_qdp = spirv.AccessChain %b0_i32[%c0, %tb_di4] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tb4_qdp, %tb4_qpk : i32\n"
      << "                spirv.Branch ^tb4_64d\n"
      << "              ^tb4_8:\n"
      << "                %tb4_8sp = spirv.AccessChain %b1_i32[%c0, %gid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %tb4_8sv = spirv.Load \"StorageBuffer\" %tb4_8sp : i32\n";
  b214::emit_swar_u8x4_nz01(out, "tb4_8", "%tb4_8sv", "%tb4_8pk");
  out << "                %tb4_8dp = spirv.AccessChain %b0_i32[%c0, %tb_di4] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %tb4_8dp, %tb4_8pk : i32\n"
      << "                spirv.Branch ^tb4_64d\n"
      << "              ^tb4_64d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tb4_16d\n"
      << "            ^tb4_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tb4_d\n"
      << "          ^tb4_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tb_end\n"
      // Scalar 1D-3D num_to_bool
      << "        ^tb_sc:\n";
  b214::emit_decomp_1d3d(out, "tbs", "%gid", "%a4", "%tbs_k0", "%tbs_k1", "%tbs_k2");
  out << "          %tbs_m0 = spirv.IMul %tbs_k0, %a5 : i32\n"
      << "          %tbs_m1 = spirv.IMul %tbs_k1, %a6 : i32\n"
      << "          %tbs_m2 = spirv.IMul %tbs_k2, %a7 : i32\n"
      << "          %tbs_s01 = spirv.IAdd %tbs_m0, %tbs_m1 : i32\n"
      << "          %tbs_si = spirv.IAdd %tbs_s01, %tbs_m2 : i32\n"
      << "          %tbs_di = spirv.IAdd %gid, %a8 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ndt_is32, ^tbs_32, ^tbs_n32\n"
      << "          ^tbs_32:\n"
      << "            %tbs_p32 = spirv.AccessChain %b1_i32[%c0, %tbs_si] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %tbs_v32 = spirv.Load \"StorageBuffer\" %tbs_p32 : i32\n"
      << "            %tbs_m32 = spirv.BitwiseAnd %tbs_v32, %m32_nz : i32\n"
      << "            spirv.Store \"Function\" %v_nz, %tbs_m32 : i32\n"
      << "            spirv.Branch ^tbs_d\n"
      << "          ^tbs_n32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ndt_is16, ^tbs_16, ^tbs_n16\n"
      << "            ^tbs_16:\n"
      << "              %tbs_p16 = spirv.AccessChain %b1_i16[%c0, %tbs_si] : " << b211::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %tbs_r16 = spirv.Load \"StorageBuffer\" %tbs_p16 : i16\n"
      << "              %tbs_u16 = spirv.UConvert %tbs_r16 : i16 to i32\n"
      << "              %tbs_m16 = spirv.BitwiseAnd %tbs_u16, %m16_nz : i32\n"
      << "              spirv.Store \"Function\" %v_nz, %tbs_m16 : i32\n"
      << "              spirv.Branch ^tbs_16d\n"
      << "            ^tbs_n16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ndt_is4, ^tbs_64, ^tbs_8\n"
      << "              ^tbs_64:\n"
      << "                %tbs_p64 = spirv.AccessChain %b1_v2i[%c0, %tbs_si] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %tbs_v64 = spirv.Load \"StorageBuffer\" %tbs_p64 : vector<2xi32>\n"
      << "                %tbs_l64 = spirv.CompositeExtract %tbs_v64[0 : i32] : vector<2xi32>\n"
      << "                %tbs_h64 = spirv.CompositeExtract %tbs_v64[1 : i32] : vector<2xi32>\n"
      << "                %tbs_o64 = spirv.BitwiseOr %tbs_l64, %tbs_h64 : i32\n"
      << "                spirv.Store \"Function\" %v_nz, %tbs_o64 : i32\n"
      << "                spirv.Branch ^tbs_64d\n"
      << "              ^tbs_8:\n"
      << "                %tbs_p8 = spirv.AccessChain %b1_i8[%c0, %tbs_si] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                %tbs_r8 = spirv.Load \"StorageBuffer\" %tbs_p8 : i8\n"
      << "                %tbs_u8 = spirv.UConvert %tbs_r8 : i8 to i32\n"
      << "                spirv.Store \"Function\" %v_nz, %tbs_u8 : i32\n"
      << "                spirv.Branch ^tbs_64d\n"
      << "              ^tbs_64d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tbs_16d\n"
      << "            ^tbs_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tbs_d\n"
      << "          ^tbs_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %tbs_zv = spirv.Load \"Function\" %v_nz : i32\n"
      << "          %tbs_nz = spirv.INotEqual %tbs_zv, %c0 : i32\n"
      << "          %tbs_ov = spirv.Select %tbs_nz, %c1_i8, %c0_i8 : i1, i8\n"
      << "          %tbs_dp = spirv.AccessChain %b0_i8[%c0, %tbs_di] : " << b211::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %tbs_dp, %tbs_ov : i8\n"
      << "          spirv.Branch ^tb_end\n"
      << "        ^tb_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dir_end\n"
      << "      ^dir_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^ret\n"
      << "    ^ret:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4i, "
      << "@arg1, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
