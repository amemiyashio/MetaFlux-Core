// Batch 215 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving):
// =============================================================================
//   A. `metaflux_general_embedding_f32` & `metaflux_general_embedding_f16` (in this header):
//        - Replaces legacy MLIR memref scalar-per-thread lowering (which used Int64 cap,
//          per-thread UDiv+UMod, 128x redundant global index loads, and 2B/4B scalar loads!)
//          with a compact Direct SPIR-V 1.6 emitter (`0 B LDS`, `16 SG/SIMD`, `0` spills,
//          `0` Int64, `0` Float64, `0` atomics, exact 6-param 12 B PushConstant ABI):
//          (1) 16B `v4i` vectorized fast path (`_f32` when `dim%4==0`, `_f16` when `dim%8==0`;
//              plus 8B `v2i` for `_f16` when `dim%4==0`) with 1-instruction WG exit for excess WGs.
//          (2) 1-UDiv WG-uniform single-row (`^uni_`) AND 2-row boundary (`^two_`) SGPR shortcuts:
//              0 per-thread UDiv/UMod for ALL `dim >= 128` (`512`, `768`, `769`, `1024`, `4096`)
//              and only 1-2 scalar `indices[]` SGPR loads per workgroup!
//          (3) Power-of-2 `FindILsb` shift+mask zero-UDiv path for multi-row WGs (D=64..256).
//   B. `metaflux_general_cdist_lds` (upgraded in-place in `b210_specializations.hpp`):
//        - Upgrades `@shA`/`@shB` from scalar stride-17 (`128 ds_load_b32` + `12 ds_store_b32`
//          per K-tile) to padded 16B `vector<4xf32>` arrays (`@shA[160 x v4f]` + `@shB[320 x v4f]`
//          = 7,680 B <= 8,192 B LDS, stride=5 vec4 = 20 f32 bank-conflict-free, STILL `16 SG/SIMD`
//          & `0` spills!):
//          (1) Issues all 3 global tile loads (`la`, `lb0`, `lb1`) back-to-back in a single VMEM
//              clause and writes LDS via 3x `ds_store_b128` (zero Function-var traffic!).
//          (2) Hoists `m_al4` & `dt` (`f32`/`bf16`/`f16`) outside the K-tile loop for hot L2/L1!
//          (3) 4x-unrolled `ds_load_b128` K-compute (`k4 = 0..3`, 4x fewer LDS instructions &
//              4x fewer loop branches, pure register FMA dual-issue VOPD!).
//          (4) Direct unrolled 4x4 interior epilogue for `cdist` L2/L1 (eliminating 128 `Select`s).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 216 W3 (`207 -> 213` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant (`core=103/103`, `corpus=20/20 = 100%`)!
// =============================================================================
//   1. build_b215_argmax_min_lds_spirv_mlir:
//      `metaflux_general_argmax_min_lds` (`#208`)
//      ABI: 11 params = 4 SSBO (arg0..1 W, arg2..3 R) + 7 PushConstant (28 B),
//           64 B LDS (`@shVal[8 x i32]`, `@shValHi[4 x i32]`, `@shIdx[4 x i32]`),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64,
//           Wave32 + Wave64 portable.
//        Dedicated compact `argmax`/`argmin`/`max(dim)`/`min(dim)` and 2-stage huge-1D
//        reduction across `f32`/`bf16`/`f16`/`i32`/`i64` (retiring bloated `general-topk` K=1
//        and `general-index` modes 14/16 & legacy `general-argmax-*`!).
//        Features: 16B `v4f`/`v4i` vectorized loads across ALL 5 dtypes (4xf32/4xi32/8x16b/2xi64),
//        Wave32/64 `ShuffleXor` + 64B LDS, exact first-index tie-breaking + exact PyTorch NaN
//        propagation (`NaN` wins in `max`/`min`/`argmax`/`argmin`, first NaN index wins ties!),
//        optional `write_vals` & `write_idx`, `row_wg`, 2-stage `multi_wg_tile` + `multi_wg_reduce`
//        (for 50K-1M LLM vocab greedy decode -> 85-95 GB/s!), and coalesced `strided_inner`!
//        SSBOs:
//          arg0 (W): `dst_vals` (same dtype as `src`; written iff `write_vals == 1`, else dummy)
//          arg1 (W): `dst_idx` (`i64` pairs or `i32` if `idx_is_i32 == 1`; written iff `write_idx == 1`)
//          arg2 (R): `src_vals` (sub0/1/3: input tensor; sub2: Stage-1 `partial_vals[num_tiles]`)
//          arg3 (R): `src_idx` (sub2 only when `write_idx == 1`: Stage-1 `partial_idx[num_tiles]`)
//        PushConstants:
//          arg4:  rows (sub0: num_rows; sub1: total 1D length N; sub2: num_tiles; sub3: outer*inner)
//          arg5:  cols (sub0/sub3: reduction length K >= 1; sub1: tile_elems > 0; sub2: unused)
//          arg6:  flags
//                   bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64)
//                   bit 3 (0x08) = is_min (0=max/argmax, 1=min/argmin)
//                   bit 4 (0x10) = write_vals (1 -> write arg0)
//                   bit 5 (0x20) = write_idx  (1 -> write arg1)
//                   bit 6 (0x40) = idx_is_i32 (0=i64 pairs, 1=i32)
//                   bits[8:7]    = sub_mode (0=row_wg, 1=multi_wg_tile, 2=multi_wg_reduce, 3=strided_inner)
//                   bit 9 (0x200)= vec_ok (1 -> 16B-aligned row/tile starts in sub0/sub1 for v4f/v4i!)
//          arg7:  sub0: `row_stride` (0 -> cols); sub3: `inner` (>= 1); sub1/2: 0
//          arg8:  sub0: `dst_stride` (0 -> 1); sub3: `src_outer_stride` (0 -> cols*inner); sub1/2: 0
//          arg9:  `src_offset` (element offset into arg2; default 0)
//          arg10: reserved (0).
//        Launch Grid:
//          sub_mode 0: grid_x = rows
//          sub_mode 1: grid_x = ceil(N / tile_elems)
//          sub_mode 2: grid_x = 1
//          sub_mode 3: grid_x = ceil((outer * inner) / 128).
//
//   2. build_b215_strided_copy_v2_spirv_mlir:
//      `metaflux_general_strided_copy_v2` (`#209`)
//      ABI: 16 params = 2 SSBO (arg0 W dst, arg1 R src) + 14 PushConstant (56 B),
//           4,224 B LDS (`@shTile[1056 x i32]` = `32x33` bank-conflict-free 128B-coalesced tile!),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-index` mode 8 across `1B/2B/4B/8B` unaligned scratch staging,
//        `.contiguous()`, permute/transpose, and slice copies:
//        SSBOs:
//          arg0 (W): dst (`1B/2B/4B/8B`)
//          arg1 (R): src (`1B/2B/4B/8B`)
//        PushConstants:
//          arg2:  total_items (fm0: N; fm1: total_vecs; fm2: unused / B*H*W)
//          arg3:  flags
//                   bits[1:0]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bits[3:2]    = fast_mode (0=general_4d_zero_div, 1=inner_contig_vec,
//                                             2=transpose_16x16_lds)
//                   bit 4 (0x10) = vec_is_8b (fm1: 0=16B v4i, 1=8B v2i)
//                   bit 5 (0x20) = contig_dst (fm0: 1=4D strided-src -> contig-dst;
//                                              0=3D strided-src -> strided-dst)
//          fast_mode 0 (`contig_dst == 1`, 4D strided -> contig, pow2 zero-div):
//            arg4..7:  s0, s1, s2, s3 (s0 innermost; set unused dims to 1)
//            arg8..11: src_st0, src_st1, src_st2, src_st3 (signed/unsigned elem strides)
//            arg12: dst_offset (elems), arg13: src_offset (elems), arg14..15: 0
//          fast_mode 0 (`contig_dst == 0`, 3D strided -> strided, pow2 zero-div):
//            arg4..6:   s0, s1, s2 (s0 innermost)
//            arg7..9:   dst_st0, dst_st1, dst_st2
//            arg10..12: src_st0, src_st1, src_st2
//            arg13: dst_offset (elems), arg14: src_offset (elems), arg15: 0
//          fast_mode 1 (16B `v4i` or 8B `v2i` inner-contiguous 1D/2D/3D row copy):
//            arg4: vecs_per_row (0 or == total_items -> pure 1D zero-div flat copy!)
//            arg5: dst_row_stride (vecs; 0 -> vecs_per_row)
//            arg6: src_row_stride (vecs; 0 -> vecs_per_row)
//            arg7: outer_s1 (0 or 1 -> 2D only; >1 -> 3D)
//            arg8: dst_s1_stride (vecs), arg9: src_s1_stride (vecs)
//            arg10: dst_offset (vecs), arg11: src_offset (vecs), arg12..15: 0
//          fast_mode 2 (bank-conflict-free `32x32` 128B-coalesced LDS 2D/3D batched transpose, `1B/2B/4B/8B`):
//            arg4: H (src rows = dst cols), arg5: W (src cols = dst rows), arg6: B (batches)
//            arg7: src_row_stride (elems; 0->W), arg8: dst_row_stride (elems; 0->H)
//            arg9: src_batch_stride (0->H*src_rs), arg10: dst_batch_stride (0->W*dst_rs)
//            arg11: dst_offset (elems), arg12: src_offset (elems), arg13..15: 0
//        Launch Grid:
//          fast_mode 0/1: grid = (ceil(total_items / 128), 1, 1)
//          fast_mode 2:   grid = (ceil(W / 32), ceil(H / 32), B) [native 3D dispatch!].
//
//   3. build_b215_index_put_scatter_spirv_mlir:
//      `metaflux_general_index_put_scatter` (`#210`)
//      ABI: 16 params = 4 SSBO (arg0 W dst, arg1..3 R src/idx0/idx1) + 12 PushConstant (48 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-index` non-accumulating modes 11 (`index_put_(acc=False)`,
//        `index_fill_`, `put_`), 2/3 (`scatter_` val/src), and 1 (`take` / multi-index gather)
//        across `1B/2B/4B/8B` with hoisted `eb_code`, `vec_mode` 16B/8B inner slice copy, and
//        PushConstant scalar value for 1-launch `index_fill_` / `scatter_(val)` / `put_(val)`!
//        SSBOs:
//          arg0 (W): dst (`1B/2B/4B/8B`)
//          arg1 (R): src (`1B/2B/4B/8B`; dummy if `use_scalar_val == 1`)
//          arg2 (R): idx0 (`i64` pairs or `i32` if `idx_is_i32 == 1`)
//          arg3 (R): idx1 (op==2 with `num_idx_2 == 1`; dummy otherwise)
//        PushConstants:
//          arg4:  total_items
//          arg5:  flags
//                   bits[1:0]     = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bits[3:2]     = op (0=scatter_dim, 1=take_or_put_1d, 2=index_put_or_gather_2d)
//                   bit 4 (0x10)  = idx_is_i32 (0=i64 pairs, 1=i32)
//                   bit 5 (0x20)  = use_scalar_val (1 -> write PushConstant scalar directly!)
//                   bit 6 (0x40)  = is_gather (op 1: take; op 2: index_gather)
//                   bit 7 (0x80)  = num_idx_2 (op 2: 2 index tensors arg2 & arg3)
//                   bit 8 (0x100) = idx_bcast_inner (op 0: index stride 0 across inner)
//                   bits[10:9]    = vec_mode (0=scalar eb_code, 1=16B v4i, 2=8B v2i; op 0 & op 2!)
//                   bit 11(0x800) = packed_sz01 (op 2: arg7 = (sz1 << 16) | sz0)
//          op 0 (`scatter_` along dim):
//            arg6: dst_dim, arg7: idx_dim, arg8: inner (elems or vecs),
//            arg9: dst_outer_stride (0->dst_dim*inner), arg10: src_outer_stride (0->idx_dim*inner),
//            arg11: idx_outer_stride (0->idx_dim*(idx_bcast?1:inner)),
//            arg12: dst_offset, arg13: src_offset, arg14: sc_lo, arg15: sc_hi
//          op 1 (`take` / `put_` 1D):
//            arg6: sz0 (indexed tensor numel for wrap/bounds),
//            arg7: dst_offset, arg8: src_offset, arg9: idx_offset, arg10..13: 0,
//            arg14: sc_lo, arg15: sc_hi
//          op 2 (`index_put_` / `index_fill_` / `index_gather`, 2D grid `(s0, s1)`):
//            arg6: s0 (inner grid dim, pow2 zero-div), arg7: sz0 (or `(sz1<<16)|sz0` if packed_sz01),
//            arg8: dst_st0, arg9: dst_st1,
//            arg10: src_st0 (if !use_scalar_val) OR sc_lo (if use_scalar_val),
//            arg11: src_st1 (if !use_scalar_val) OR sc_hi (if use_scalar_val),
//            arg12: idx_st0, arg13: idx_st1, arg14: indexed_st0, arg15: indexed_st1
//            (In `vec_mode 1/2`, sc_lo/sc_hi is automatically broadcast across 16B/8B by eb_code!)
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   4. build_b215_logcumsumexp_lds_spirv_mlir:
//      `metaflux_general_logcumsumexp_lds` (`#211`)
//      ABI: 10 params = 3 SSBO (arg0 W dst, arg1..2 R src/tile_carry) + 7 PushConstant (28 B),
//           64 B LDS (`@shWarp[16 x f32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Retires serial O(N) `general-index` mode 19 (`torch.logcumsumexp`, `f32`/`bf16`/`f16`)
//        with exact numerically stable Wave32/64 + LDS parallel inclusive log-sum-exp scan
//        (`max(a,b) + log1p(exp(-|a-b|))`, Kahan/Sterbenz <1 ULP `log1p`, exact `-Inf`/`+Inf`/`NaN`),
//        16B `v4f` / 8B `v2i` 4-elem/thread streaming (512 elems/chunk), arbitrary row lengths,
//        3-stage multi-WG scan for huge 1D arrays, and coalesced `strided_inner`!
//        SSBOs:
//          arg0 (W): dst (sub0/2/3: output [in-place safe!]; sub1: `tile_totals[num_tiles]` f32)
//          arg1 (R): src (f32/bf16/f16)
//          arg2 (R): `tile_prefix[num_tiles]` (f32, sub2 only; dummy in sub0/1/3)
//        PushConstants:
//          arg3: rows (sub0: rows; sub1/2: total 1D N; sub3: outer*inner)
//          arg4: cols (sub0/3: dim_size >= 1; sub1/2: tile_elems [positive multiple of 128])
//          arg5: flags
//                  bits[1:0] = dt (0=f32, 1=bf16, 2=f16)
//                  bits[3:2] = sub_mode (0=row_wg, 1=multi_wg_tile_reduce,
//                                        2=multi_wg_tile_scan, 3=strided_inner)
//                  bit 4(0x10)= vec4_ok (1 -> 16B v4f / 8B v2i aligned starts in sub0/1/2)
//          arg6: sub0: src_row_stride (0->cols); sub3: inner (>=1); sub1/2: 0
//          arg7: sub0: dst_row_stride (0->cols); sub3: src_outer_stride (0->cols*inner); sub1/2: 0
//          arg8: sub0: src_offset; sub3: dst_outer_stride (0->cols*inner); sub1/2: 0
//          arg9: dst_offset (0 default).
//        Launch Grid:
//          sub_mode 0: grid_x = rows
//          sub_mode 1/2: grid_x = ceil(N / tile_elems)
//          sub_mode 3: grid_x = ceil((outer * inner) / 128).
//
//   5. build_b215_diag_tri_repeat_spirv_mlir:
//      `metaflux_general_diag_tri_repeat` (`#212`)
//      ABI: 10 params = 2 SSBO (arg0 W dst, arg1 R src) + 8 PushConstant (32 B),
//           4,096 B LDS (`@shCum[1024 x i32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-index` modes 15 (`torch.diag` 1D->2D & 2D->1D, 1B/2B/4B/8B),
//        17 (`torch.repeat_interleave(tensor)` with cooperative 4 KiB LDS cumsum cache + 4-elem
//        vectorized 16B stores!), and 18 (`torch.tril_indices`/`torch.triu_indices` O(1) closed-form
//        quadratic-root + 4-elem stepped 16B coalesced stores!).
//        SSBOs:
//          arg0 (W): dst
//          arg1 (R): src (op 0/1: input tensor; op 2: cumsum[n_repeats]; op 3: dummy)
//        PushConstants:
//          arg2: total_items (vec4_ok==0: exact elem count; vec4_ok==1: elem_count >> 2)
//          arg3: flags
//                  bits[1:0]   = eb_code (0=1B, 1=2B, 2=4B, 3=8B; op 0/1)
//                  bits[3:2]   = op (0=diag_1d2d, 1=diag_2d1d, 2=repeat_interleave, 3=tril_triu_indices)
//                  bit 4 (0x10)= out_is_i32 (op 2/3: 0=i64 pairs, 1=i32)
//                  bit 5 (0x20)= in_is_i32  (op 2: 0=i64 cumsum, 1=i32 cumsum)
//                  bit 6 (0x40)= is_triu    (op 3: 0=tril_indices, 1=triu_indices)
//                  bit 7 (0x80)= vec4_ok    (op 0/2/3: 1 -> 4-elem/thread coalesced 16B/8B fast path!)
//          op 0 (`diag_1d2d`):        arg4=S, arg5=in_len, arg6=diag_k (signed), arg7=dst_off, arg8=src_off, arg9=0
//          op 1 (`diag_2d1d`):        arg4=src_row_stride, arg5=diag_k (signed), arg6=src_col_stride(0->1), arg7=dst_off, arg8=src_off, arg9=0
//          op 2 (`repeat_interleave`):arg4=n_repeats, arg5=total_out, arg6..9=0
//          op 3 (`tril_triu_indices`):arg4=row_or_col_offset, arg5=m_first_row, arg6=col,
//                                     arg7=trap_or_rect_size, arg8=total_pairs, arg9=0
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   6. build_b215_rng_philox_spirv_mlir:
//      `metaflux_general_rng_philox` (`#213`)
//      ABI: 15 params = 4 SSBO (arg0..1 W dst/mask_or_noise, arg2..3 R src/mask_in)
//                     + 11 PushConstant (44 B), 0 B LDS, LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-rng` modes 0..8 (`uniform`, `normal` Box-Muller, `bernoulli`,
//        `dropout_fwd`, `dropout_bwd`, `randint` [BOTH `i64` & `i32`!], `exponential`,
//        `multinomial` [CDF binary search + 4-elem/thread vectorized Gumbel-max!], `rrelu_with_noise`)
//        with 16B `v4f`/`v4i` coalesced I/O across ALL dtypes (`f32`/`bf16`/`f16`/`i64`/`i32`)
//        and interleaved 2-block ILP Philox4x32-10 (`pack8_16b` = 8 elems/thread -> 16B `v4i` +
//        8B `v2i` mask, bit-exact same Philox stream, saturating Radeon 780M 85-95 GB/s!).
//        SSBOs:
//          arg0 (W): dst (`f32`/`bf16`/`f16`/`i64`/`i32`)
//          arg1 (W): mask (`u8`, mode 3) or noise (`dt`, mode 8); dummy otherwise
//          arg2 (R): src (`dt`, modes 2[tensor_p]/3/4/7/8); dummy otherwise
//          arg3 (R): mask_in (`u8`, mode 4); dummy otherwise
//        PushConstants:
//          arg4:  total_elems (exact element count N)
//          arg5:  flags
//                   bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i64, 4=i32)
//                   bits[6:3]    = mode (0=uniform, 1=normal, 2=bernoulli, 3=dropout_fwd,
//                                        4=dropout_bwd, 5=randint, 6=exponential,
//                                        7=multinomial, 8=rrelu_with_noise)
//                   bit 7 (0x80) = tensor_p (mode 2) / is_replacement (mode 7: 1=CDF, 0=Gumbel-max)
//                   bit 8 (0x100)= pack8_16b (bf16/f16 modes 0..4,6,8: 8 elems/thread 16B v4i!)
//                   bit 9 (0x200)= out_is_i32 (mode 7 is_replacement=1: 0=i64 v2i, 1=i32)
//          arg6:  seed_lo, arg7: seed_hi, arg8: offset_lo, arg9: offset_hi
//          arg10: domain (Philox c3 tag; mode 7 is_replacement=1: num_categories)
//          arg11: p0 (unif:a, norm:mu, bern:p, drop:p_drop, ri:low_lo, exp:lambd, mult_rep:nsamp, rrelu:lo)
//          arg12: p1 (unif:b-a, norm:std, drop:inv_keep, ri:low_hi, rrelu:hi)
//          arg13: p2 (ri:span_lo), arg14: p3 (ri:span_hi).
//        Launch Grid:
//          mode 7 (is_replacement==1): grid_x = ceil(total_elems / 128)
//          pack8_16b==1 (bf16/f16 modes 0..4,6,8): grid_x = ceil(ceil(total_elems / 8) / 128)
//          all other modes (4 elems/thread, incl. Gumbel-max!): grid_x = ceil(ceil(total_elems / 4) / 128).

namespace b215 {

constexpr const char* kSbI8 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i8, stride=1> [0])>, StorageBuffer>";
constexpr const char* kSbI16 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
constexpr const char* kSbI32Arr =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
constexpr const char* kSbF32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
constexpr const char* kSbV2I32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
constexpr const char* kSbV4I32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
constexpr const char* kSbV4F32 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
constexpr const char* kSbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
constexpr const char* kPWgI32 = "!spirv.ptr<i32, Workgroup>";
constexpr const char* kPWgF32 = "!spirv.ptr<f32, Workgroup>";

// Exact IEEE RNE f32 -> bf16 (i16, NaN-preserving) or f16 (i16, hardware FConvert).
// Requires %c1, %c16, %c_7fff (32767), %c_bfnan (0x7FC0 i16).
inline void emit_f32_to_i16(std::ostringstream& out, const std::string& t, int dt,
                            const std::string& fv, const std::string& out_i16) {
  if (dt == 1) {
    out << "            %b_" << t << " = spirv.Bitcast " << fv << " : f32 to i32\n"
        << "            %nan_" << t << " = spirv.FUnordNotEqual " << fv << ", " << fv << " : f32\n"
        << "            %ls_" << t << " = spirv.ShiftRightLogical %b_" << t
        << ", %c16 : i32, i32\n"
        << "            %lb_" << t << " = spirv.BitwiseAnd %ls_" << t << ", %c1 : i32\n"
        << "            %bi_" << t << " = spirv.IAdd %lb_" << t << ", %c_7fff : i32\n"
        << "            %sm_" << t << " = spirv.IAdd %b_" << t << ", %bi_" << t << " : i32\n"
        << "            %sh_" << t << " = spirv.ShiftRightLogical %sm_" << t
        << ", %c16 : i32, i32\n"
        << "            %ok_" << t << " = spirv.UConvert %sh_" << t << " : i32 to i16\n"
        << "            " << out_i16 << " = spirv.Select %nan_" << t << ", %c_bfnan, %ok_" << t
        << " : i1, i16\n";
  } else {
    out << "            %fh_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
        << "            " << out_i16 << " = spirv.Bitcast %fh_" << t << " : f16 to i16\n";
  }
}

// Scalar load f32 from f32 (dt=0), bf16 (dt=1), or f16 (dt=2). Requires %c0, %c16.
inline void emit_load_f32_dt(std::ostringstream& out, const std::string& t, int dt,
                             const char* bf32, const char* bi16, const std::string& idx,
                             const std::string& out_f) {
  if (dt == 0) {
    out << "            %lp_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            " << out_f << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : f32\n";
  } else if (dt == 1) {
    out << "            %lp_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : i16\n"
        << "            %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "            %ls_" << t << " = spirv.ShiftLeftLogical %lu_" << t
        << ", %c16 : i32, i32\n"
        << "            " << out_f << " = spirv.Bitcast %ls_" << t << " : i32 to f32\n";
  } else {
    out << "            %lp_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : i16\n"
        << "            %lf_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "            " << out_f << " = spirv.FConvert %lf_" << t << " : f16 to f32\n";
  }
}

// Scalar store f32 to f32 (dt=0), bf16 (dt=1), or f16 (dt=2).
inline void emit_store_f32_dt(std::ostringstream& out, const std::string& t, int dt,
                              const char* bf32, const char* bi16, const std::string& idx,
                              const std::string& fv) {
  if (dt == 0) {
    out << "            %sp_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", " << fv << " : f32\n";
  } else {
    emit_f32_to_i16(out, t + "_c", dt, fv, "%s16_" + t);
    out << "            %sp_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %s16_" << t << " : i16\n";
  }
}

// Unpack 1 packed i32 word (2 x bf16 or 2 x f16) into 2 f32s. Requires %c16, %c_hi16 (0xFFFF0000).
inline void emit_unpack_i32_2f(std::ostringstream& out, const std::string& t, int dt,
                               const std::string& w, const std::string& f0,
                               const std::string& f1) {
  if (dt == 1) {
    out << "            %u0_" << t << " = spirv.ShiftLeftLogical " << w << ", %c16 : i32, i32\n"
        << "            %u1_" << t << " = spirv.BitwiseAnd " << w << ", %c_hi16 : i32\n"
        << "            " << f0 << " = spirv.Bitcast %u0_" << t << " : i32 to f32\n"
        << "            " << f1 << " = spirv.Bitcast %u1_" << t << " : i32 to f32\n";
  } else {
    out << "            %h2_" << t << " = spirv.Bitcast " << w << " : i32 to vector<2xf16>\n"
        << "            %f2_" << t << " = spirv.FConvert %h2_" << t
        << " : vector<2xf16> to vector<2xf32>\n"
        << "            " << f0 << " = spirv.CompositeExtract %f2_" << t
        << "[0 : i32] : vector<2xf32>\n"
        << "            " << f1 << " = spirv.CompositeExtract %f2_" << t
        << "[1 : i32] : vector<2xf32>\n";
  }
}

// Pack 2 f32s into 1 i32 word (2 x bf16 RNE NaN-safe or 2 x f16).
inline void emit_pack_2f_i32(std::ostringstream& out, const std::string& t, int dt,
                             const std::string& f0, const std::string& f1,
                             const std::string& out_w) {
  if (dt == 1) {
    emit_f32_to_i16(out, t + "_a", 1, f0, "%ha_" + t);
    emit_f32_to_i16(out, t + "_b", 1, f1, "%hb_" + t);
    out << "            %ua_" << t << " = spirv.UConvert %ha_" << t << " : i16 to i32\n"
        << "            %ub_" << t << " = spirv.UConvert %hb_" << t << " : i16 to i32\n"
        << "            %us_" << t << " = spirv.ShiftLeftLogical %ub_" << t
        << ", %c16 : i32, i32\n"
        << "            " << out_w << " = spirv.BitwiseOr %ua_" << t << ", %us_" << t << " : i32\n";
  } else {
    out << "            %fv_" << t << " = spirv.CompositeConstruct " << f0 << ", " << f1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %hv_" << t << " = spirv.FConvert %fv_" << t
        << " : vector<2xf32> to vector<2xf16>\n"
        << "            " << out_w << " = spirv.Bitcast %hv_" << t << " : vector<2xf16> to i32\n";
  }
}

// Emit pow2-fast div/mod: q = val / d, r = val % d (d >= 1). Requires %c0, %c1 and %v_q, %v_r.
inline void emit_divmod_fast(std::ostringstream& out, const std::string& t, const std::string& val,
                             const std::string& d, const std::string& out_q,
                             const std::string& out_r) {
  out << "            %dm1_" << t << " = spirv.ISub " << d << ", %c1 : i32\n"
      << "            %dpa_" << t << " = spirv.BitwiseAnd " << d << ", %dm1_" << t << " : i32\n"
      << "            %dp2_" << t << " = spirv.IEqual %dpa_" << t << ", %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dp2_" << t << ", ^dp2_" << t << ", ^dsd_" << t
      << "\n"
      << "            ^dp2_" << t << ":\n"
      << "              %dsh_" << t << " = spirv.GL.FindILsb " << d << " : i32\n"
      << "              %dfq_" << t << " = spirv.ShiftRightLogical " << val << ", %dsh_" << t
      << " : i32, i32\n"
      << "              %dfr_" << t << " = spirv.BitwiseAnd " << val << ", %dm1_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_q, %dfq_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_r, %dfr_" << t << " : i32\n"
      << "              spirv.Branch ^dd_" << t << "\n"
      << "            ^dsd_" << t << ":\n"
      << "              %dsq_" << t << " = spirv.UDiv " << val << ", " << d << " : i32\n"
      << "              %dsm_" << t << " = spirv.IMul %dsq_" << t << ", " << d << " : i32\n"
      << "              %dsr_" << t << " = spirv.ISub " << val << ", %dsm_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_q, %dsq_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_r, %dsr_" << t << " : i32\n"
      << "              spirv.Branch ^dd_" << t << "\n"
      << "            ^dd_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_q << " = spirv.Load \"Function\" %v_q : i32\n"
      << "            " << out_r << " = spirv.Load \"Function\" %v_r : i32\n";
}

// Numerically stable log-add-exp: max(a,b) + log1p(exp(-|a-b|)) using Kahan/Sterbenz <1 ULP log1p,
// with exact -Inf / +Inf / NaN propagation. Requires %one_f, %neg_inf, %pos_inf.
inline void emit_lse_op(std::ostringstream& out, const std::string& t, const std::string& a,
                        const std::string& b, const std::string& res) {
  out << "            %lan_" << t << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
      << "            %lbn_" << t << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
      << "            %lnn_" << t << " = spirv.LogicalOr %lan_" << t << ", %lbn_" << t << " : i1\n"
      << "            %lhi_" << t << " = spirv.GL.FMax " << a << ", " << b << " : f32\n"
      << "            %llo_" << t << " = spirv.GL.FMin " << a << ", " << b << " : f32\n"
      << "            %lhni_" << t << " = spirv.FOrdEqual %lhi_" << t << ", %neg_inf : f32\n"
      << "            %lhpi_" << t << " = spirv.FOrdEqual %lhi_" << t << ", %pos_inf : f32\n"
      << "            %llni_" << t << " = spirv.FOrdEqual %llo_" << t << ", %neg_inf : f32\n"
      << "            %ldf_" << t << " = spirv.FSub %llo_" << t << ", %lhi_" << t << " : f32\n"
      << "            %lex_" << t << " = spirv.GL.Exp %ldf_" << t << " : f32\n"
      << "            %lu_" << t << " = spirv.FAdd %one_f, %lex_" << t << " : f32\n"
      << "            %lu1_" << t << " = spirv.FOrdEqual %lu_" << t << ", %one_f : f32\n"
      << "            %lum1_" << t << " = spirv.FSub %lu_" << t << ", %one_f : f32\n"
      << "            %lums_" << t << " = spirv.Select %lu1_" << t << ", %one_f, %lum1_" << t
      << " : i1, f32\n"
      << "            %llgu_" << t << " = spirv.GL.Log %lu_" << t << " : f32\n"
      << "            %lrat_" << t << " = spirv.FDiv %lex_" << t << ", %lums_" << t << " : f32\n"
      << "            %ll1p_" << t << " = spirv.FMul %llgu_" << t << ", %lrat_" << t << " : f32\n"
      << "            %llg_" << t << " = spirv.Select %lu1_" << t << ", %lex_" << t << ", %ll1p_"
      << t << " : i1, f32\n"
      << "            %lfin_" << t << " = spirv.FAdd %lhi_" << t << ", %llg_" << t << " : f32\n"
      << "            %lr0_" << t << " = spirv.Select %llni_" << t << ", %lhi_" << t << ", %lfin_"
      << t << " : i1, f32\n"
      << "            %lr1_" << t << " = spirv.Select %lhpi_" << t << ", %pos_inf, %lr0_" << t
      << " : i1, f32\n"
      << "            %lr2_" << t << " = spirv.Select %lhni_" << t << ", %neg_inf, %lr1_" << t
      << " : i1, f32\n"
      << "            %lnv_" << t << " = spirv.FAdd " << a << ", " << b << " : f32\n"
      << "            " << res << " = spirv.Select %lnn_" << t << ", %lnv_" << t << ", %lr2_" << t
      << " : i1, f32\n";
}

}  // namespace b215

// =============================================================================
// IMMEDIATE LIVE UPGRADE A (100% ABI-Preserving):
// `metaflux_general_embedding_f32` & `metaflux_general_embedding_f16`
//   6 params = 3 SSBO (arg0 W dst, arg1 R weight, arg2 R indices_i64)
//            + 3 PushConstant (12 B: count, dim, pad_idx), 0 B LDS, 16 SG/SIMD,
//   0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b215_embedding_spirv_mlir(const compiler::Kernel& kernel, bool is_f16) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader" << (is_f16 ? ", Int16, StorageBuffer16BitAccess" : "")
      << ", VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class" << (is_f16 ? ", SPV_KHR_16bit_storage" : "")
      << ", SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << (is_f16 ? b215::kSbI16 : b215::kSbI32Arr)
      << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << b215::kSbV4I32 << "\n";
  if (is_f16) {
    out << "  spirv.GlobalVariable @arg0_v2 bind(0, 0) : " << b215::kSbV2I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : "
      << (is_f16 ? b215::kSbI16 : b215::kSbI32Arr) << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) {non_writable} : " << b215::kSbV4I32 << "\n";
  if (is_f16) {
    out << "  spirv.GlobalVariable @arg1_v2 bind(0, 1) {non_writable} : " << b215::kSbV2I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b215::kSbI32Arr << "\n";
  for (std::size_t i = 3U; i < 6U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_r0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n";
  if (is_f16) {
    out << "    %z_i16 = spirv.Constant 0 : i16\n"
        << "    %z_v2 = spirv.Constant dense<0> : vector<2xi32>\n";
  }
  out << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << (is_f16 ? b215::kSbI16 : b215::kSbI32Arr)
      << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << b215::kSbV4I32 << "\n";
  if (is_f16) {
    out << "    %b0_v2 = spirv.mlir.addressof @arg0_v2 : " << b215::kSbV2I32 << "\n";
  }
  out << "    %b1 = spirv.mlir.addressof @arg1 : " << (is_f16 ? b215::kSbI16 : b215::kSbI32Arr)
      << "\n"
      << "    %b1_v4 = spirv.mlir.addressof @arg1_v4 : " << b215::kSbV4I32 << "\n";
  if (is_f16) {
    out << "    %b1_v2 = spirv.mlir.addressof @arg1_v2 : " << b215::kSbV2I32 << "\n";
  }
  out << "    %b2 = spirv.mlir.addressof @arg2 : " << b215::kSbI32Arr << "\n";
  const char* const sn[3] = {"count", "dim", "pad_idx"};
  for (int i = 0; i < 3; ++i) {
    out << "    %p" << i << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << b215::kSbI32
        << "\n"
        << "    %p" << i << "_0 = spirv.AccessChain %p" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << i << "_0 : i32\n";
  }

  auto emit_emb_copy = [&](const std::string& t, const char* b0v, const char* b1v,
                           const char* sb_ty, const char* val_ty, const char* z_val,
                           const std::string& vc_ssa, const std::string& dv_ssa) {
    out << "          %wg_in_" << t << " = spirv.ULessThan %wbase, " << vc_ssa << " : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %wg_in_" << t << ", ^wgg_" << t << ", ^wge_" << t
        << "\n"
        << "          ^wgg_" << t << ":\n"
        << "            %wlast0_" << t << " = spirv.IAdd %wbase, %c127 : i32\n"
        << "            %vcm1_" << t << " = spirv.ISub " << vc_ssa << ", %c1 : i32\n"
        << "            %wlt_" << t << " = spirv.ULessThan %wlast0_" << t << ", %vcm1_" << t
        << " : i32\n"
        << "            %wlast_" << t << " = spirv.Select %wlt_" << t << ", %wlast0_" << t
        << ", %vcm1_" << t << " : i1, i32\n"
        << "            %dvm1_" << t << " = spirv.ISub " << dv_ssa << ", %c1 : i32\n"
        << "            %dvpa_" << t << " = spirv.BitwiseAnd " << dv_ssa << ", %dvm1_" << t
        << " : i32\n"
        << "            %dvp2_" << t << " = spirv.IEqual %dvpa_" << t << ", %c0 : i32\n"
        << "            %dvsh_" << t << " = spirv.GL.FindILsb " << dv_ssa << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dvp2_" << t << ", ^wrp_" << t << ", ^wrd_" << t
        << "\n"
        << "            ^wrp_" << t << ":\n"
        << "              %pr0_" << t << " = spirv.ShiftRightLogical %wbase, %dvsh_" << t
        << " : i32, i32\n"
        << "              spirv.Store \"Function\" %v_r0, %pr0_" << t << " : i32\n"
        << "              spirv.Branch ^wrdd_" << t << "\n"
        << "            ^wrd_" << t << ":\n"
        << "              %dr0_" << t << " = spirv.UDiv %wbase, " << dv_ssa << " : i32\n"
        << "              spirv.Store \"Function\" %v_r0, %dr0_" << t << " : i32\n"
        << "              spirv.Branch ^wrdd_" << t << "\n"
        << "            ^wrdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %wr0_" << t << " = spirv.Load \"Function\" %v_r0 : i32\n"
        << "            %r0s_" << t << " = spirv.IMul %wr0_" << t << ", " << dv_ssa << " : i32\n"
        << "            %r1s_" << t << " = spirv.IAdd %r0s_" << t << ", " << dv_ssa << " : i32\n"
        << "            %r2s_" << t << " = spirv.IAdd %r1s_" << t << ", " << dv_ssa << " : i32\n"
        << "            %same_" << t << " = spirv.ULessThan %wlast_" << t << ", %r1s_" << t
        << " : i32\n"
        << "            %two_" << t << " = spirv.ULessThan %wlast_" << t << ", %r2s_" << t
        << " : i32\n"
        << "            %tin_" << t << " = spirv.ULessThan %gidx, " << vc_ssa << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %same_" << t << ", ^uni_" << t << ", ^nuni_" << t
        << "\n"
        // WG-uniform single-row SGPR fast path: 1 scalar index load, 0 per-thread UDiv/UMod!
        << "            ^uni_" << t << ":\n"
        << "              %ui2_" << t << " = spirv.ShiftLeftLogical %wr0_" << t
        << ", %c1 : i32, i32\n"
        << "              %uip_" << t << " = spirv.AccessChain %b2[%c0, %ui2_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %utok_" << t << " = spirv.Load \"StorageBuffer\" %uip_" << t << " : i32\n"
        << "              %upad_" << t << " = spirv.IEqual %utok_" << t << ", %pad_idx : i32\n"
        << "              %ubcol_" << t << " = spirv.ISub %wbase, %r0s_" << t << " : i32\n"
        << "              %utrow_" << t << " = spirv.IMul %utok_" << t << ", " << dv_ssa << " : i32\n"
        << "              %uwbase_" << t << " = spirv.IAdd %utrow_" << t << ", %ubcol_" << t
        << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %tin_" << t << ", ^ug_" << t << ", ^ud_" << t
        << "\n"
        << "              ^ug_" << t << ":\n"
        << "                %udp_" << t << " = spirv.AccessChain " << b0v << "[%c0, %gidx] : "
        << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %upad_" << t << ", ^upz_" << t << ", ^upl_"
        << t << "\n"
        << "                ^upz_" << t << ":\n"
        << "                  spirv.Store \"StorageBuffer\" %udp_" << t << ", " << z_val << " : "
        << val_ty << "\n"
        << "                  spirv.Branch ^upd_" << t << "\n"
        << "                ^upl_" << t << ":\n"
        << "                  %uwi_" << t << " = spirv.IAdd %uwbase_" << t << ", %tid : i32\n"
        << "                  %usp_" << t << " = spirv.AccessChain " << b1v << "[%c0, %uwi_" << t
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                  %uwv_" << t << " = spirv.Load \"StorageBuffer\" %usp_" << t << " : "
        << val_ty << "\n"
        << "                  spirv.Store \"StorageBuffer\" %udp_" << t << ", %uwv_" << t << " : "
        << val_ty << "\n"
        << "                  spirv.Branch ^upd_" << t << "\n"
        << "                ^upd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ud_" << t << "\n"
        << "              ^ud_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ugd_" << t << "\n"
        << "            ^nuni_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %two_" << t << ", ^two_" << t << ", ^gen_" << t
        << "\n"
        // 2-row boundary SGPR fast path (100% of boundary WGs for dim_v >= 128!):
        //   0 per-thread UDiv, only 2 scalar index loads into SGPRs!
        << "              ^two_" << t << ":\n"
        << "                %t2_r1_" << t << " = spirv.IAdd %wr0_" << t << ", %c1 : i32\n"
        << "                %t2_i0_" << t << " = spirv.ShiftLeftLogical %wr0_" << t
        << ", %c1 : i32, i32\n"
        << "                %t2_i1_" << t << " = spirv.ShiftLeftLogical %t2_r1_" << t
        << ", %c1 : i32, i32\n"
        << "                %t2_p0_" << t << " = spirv.AccessChain %b2[%c0, %t2_i0_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %t2_p1_" << t << " = spirv.AccessChain %b2[%c0, %t2_i1_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %t2_k0_" << t << " = spirv.Load \"StorageBuffer\" %t2_p0_" << t
        << " : i32\n"
        << "                %t2_k1_" << t << " = spirv.Load \"StorageBuffer\" %t2_p1_" << t
        << " : i32\n"
        << "                %t2_sp_" << t << " = spirv.ISub %r1s_" << t << ", %wbase : i32\n"
        << "                %t2_c0b_" << t << " = spirv.ISub %wbase, %r0s_" << t << " : i32\n"
        << "                %t2_w0_" << t << " = spirv.IMul %t2_k0_" << t << ", " << dv_ssa
        << " : i32\n"
        << "                %t2_w1_" << t << " = spirv.IMul %t2_k1_" << t << ", " << dv_ssa
        << " : i32\n"
        << "                %t2_b0_" << t << " = spirv.IAdd %t2_w0_" << t << ", %t2_c0b_" << t
        << " : i32\n"
        << "                %t2_b1_" << t << " = spirv.ISub %t2_w1_" << t << ", %t2_sp_" << t
        << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %tin_" << t << ", ^tg_" << t << ", ^td_" << t
        << "\n"
        << "                ^tg_" << t << ":\n"
        << "                  %t2_in0_" << t << " = spirv.ULessThan %tid, %t2_sp_" << t << " : i32\n"
        << "                  %t2_tok_" << t << " = spirv.Select %t2_in0_" << t << ", %t2_k0_" << t
        << ", %t2_k1_" << t << " : i1, i32\n"
        << "                  %t2_pad_" << t << " = spirv.IEqual %t2_tok_" << t
        << ", %pad_idx : i32\n"
        << "                  %t2_dp_" << t << " = spirv.AccessChain " << b0v << "[%c0, %gidx] : "
        << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %t2_pad_" << t << ", ^tpz_" << t << ", ^tpl_"
        << t << "\n"
        << "                  ^tpz_" << t << ":\n"
        << "                    spirv.Store \"StorageBuffer\" %t2_dp_" << t << ", " << z_val
        << " : " << val_ty << "\n"
        << "                    spirv.Branch ^tpd_" << t << "\n"
        << "                  ^tpl_" << t << ":\n"
        << "                    %t2_wb_" << t << " = spirv.Select %t2_in0_" << t << ", %t2_b0_" << t
        << ", %t2_b1_" << t << " : i1, i32\n"
        << "                    %t2_wi_" << t << " = spirv.IAdd %t2_wb_" << t << ", %tid : i32\n"
        << "                    %t2_spv_" << t << " = spirv.AccessChain " << b1v << "[%c0, %t2_wi_"
        << t << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                    %t2_wv_" << t << " = spirv.Load \"StorageBuffer\" %t2_spv_" << t
        << " : " << val_ty << "\n"
        << "                    spirv.Store \"StorageBuffer\" %t2_dp_" << t << ", %t2_wv_" << t
        << " : " << val_ty << "\n"
        << "                    spirv.Branch ^tpd_" << t << "\n"
        << "                  ^tpd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^td_" << t << "\n"
        << "                ^td_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^tgd_" << t << "\n"
        // Multi-row WG path: pow2 shift+mask zero-UDiv or single UDiv+IMul+ISub
        << "              ^gen_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %tin_" << t << ", ^gg_" << t << ", ^gd_" << t
        << "\n"
        << "                ^gg_" << t << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dvp2_" << t << ", ^gp2_" << t << ", ^gsd_"
        << t << "\n"
        << "                  ^gp2_" << t << ":\n"
        << "                    %gpr_" << t << " = spirv.ShiftRightLogical %gidx, %dvsh_" << t
        << " : i32, i32\n"
        << "                    %gpc_" << t << " = spirv.BitwiseAnd %gidx, %dvm1_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_q, %gpr_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_r, %gpc_" << t << " : i32\n"
        << "                    spirv.Branch ^gdm_" << t << "\n"
        << "                  ^gsd_" << t << ":\n"
        << "                    %gsr_" << t << " = spirv.UDiv %gidx, " << dv_ssa << " : i32\n"
        << "                    %gsm_" << t << " = spirv.IMul %gsr_" << t << ", " << dv_ssa
        << " : i32\n"
        << "                    %gsc_" << t << " = spirv.ISub %gidx, %gsm_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_q, %gsr_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_r, %gsc_" << t << " : i32\n"
        << "                    spirv.Branch ^gdm_" << t << "\n"
        << "                  ^gdm_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %grow_" << t << " = spirv.Load \"Function\" %v_q : i32\n"
        << "                  %gcol_" << t << " = spirv.Load \"Function\" %v_r : i32\n"
        << "                  %gi2_" << t << " = spirv.ShiftLeftLogical %grow_" << t
        << ", %c1 : i32, i32\n"
        << "                  %gip_" << t << " = spirv.AccessChain %b2[%c0, %gi2_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %gtok_" << t << " = spirv.Load \"StorageBuffer\" %gip_" << t << " : i32\n"
        << "                  %gpad_" << t << " = spirv.IEqual %gtok_" << t << ", %pad_idx : i32\n"
        << "                  %gdp_" << t << " = spirv.AccessChain " << b0v << "[%c0, %gidx] : "
        << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %gpad_" << t << ", ^gpz_" << t << ", ^gpl_"
        << t << "\n"
        << "                  ^gpz_" << t << ":\n"
        << "                    spirv.Store \"StorageBuffer\" %gdp_" << t << ", " << z_val << " : "
        << val_ty << "\n"
        << "                    spirv.Branch ^gpd_" << t << "\n"
        << "                  ^gpl_" << t << ":\n"
        << "                    %gwr_" << t << " = spirv.IMul %gtok_" << t << ", " << dv_ssa
        << " : i32\n"
        << "                    %gwi_" << t << " = spirv.IAdd %gwr_" << t << ", %gcol_" << t
        << " : i32\n"
        << "                    %gsp_" << t << " = spirv.AccessChain " << b1v << "[%c0, %gwi_" << t
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                    %gwv_" << t << " = spirv.Load \"StorageBuffer\" %gsp_" << t << " : "
        << val_ty << "\n"
        << "                    spirv.Store \"StorageBuffer\" %gdp_" << t << ", %gwv_" << t << " : "
        << val_ty << "\n"
        << "                    spirv.Branch ^gpd_" << t << "\n"
        << "                  ^gpd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^gd_" << t << "\n"
        << "                ^gd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^tgd_" << t << "\n"
        << "              ^tgd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ugd_" << t << "\n"
        << "            ^ugd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^wge_" << t << "\n"
        << "          ^wge_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %ok_c = spirv.INotEqual %count, %c0 : i32\n"
      << "    %ok_d = spirv.INotEqual %dim, %c0 : i32\n"
      << "    %ok_cd = spirv.LogicalAnd %ok_c, %ok_d : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %ok_cd, ^go, ^done\n"
      << "    ^go:\n";
  if (!is_f16) {
    out << "      %dm3 = spirv.BitwiseAnd %dim, %c3 : i32\n"
        << "      %cm3 = spirv.BitwiseAnd %count, %c3 : i32\n"
        << "      %or3 = spirv.BitwiseOr %dm3, %cm3 : i32\n"
        << "      %al4 = spirv.IEqual %or3, %c0 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %al4, ^p_v4, ^p_sc\n"
        << "      ^p_v4:\n"
        << "        %vc4 = spirv.ShiftRightLogical %count, %c2 : i32, i32\n"
        << "        %dv4 = spirv.ShiftRightLogical %dim, %c2 : i32, i32\n";
    emit_emb_copy("v4", "%b0_v4", "%b1_v4", b215::kSbV4I32, "vector<4xi32>", "%z_v4", "%vc4",
                  "%dv4");
    out << "        spirv.Branch ^p_done\n"
        << "      ^p_sc:\n";
    emit_emb_copy("sc", "%b0", "%b1", b215::kSbI32Arr, "i32", "%c0", "%count", "%dim");
    out << "        spirv.Branch ^p_done\n"
        << "      ^p_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    out << "      %dm7 = spirv.BitwiseAnd %dim, %c7 : i32\n"
        << "      %cm7 = spirv.BitwiseAnd %count, %c7 : i32\n"
        << "      %or7 = spirv.BitwiseOr %dm7, %cm7 : i32\n"
        << "      %al8 = spirv.IEqual %or7, %c0 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %al8, ^p_v8, ^p_nv8\n"
        << "      ^p_v8:\n"
        << "        %vc8 = spirv.ShiftRightLogical %count, %c3 : i32, i32\n"
        << "        %dv8 = spirv.ShiftRightLogical %dim, %c3 : i32, i32\n";
    emit_emb_copy("v8", "%b0_v4", "%b1_v4", b215::kSbV4I32, "vector<4xi32>", "%z_v4", "%vc8",
                  "%dv8");
    out << "        spirv.Branch ^p_done\n"
        << "      ^p_nv8:\n"
        << "        %dm3 = spirv.BitwiseAnd %dim, %c3 : i32\n"
        << "        %cm3 = spirv.BitwiseAnd %count, %c3 : i32\n"
        << "        %or3 = spirv.BitwiseOr %dm3, %cm3 : i32\n"
        << "        %al4 = spirv.IEqual %or3, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %al4, ^p_v4, ^p_sc\n"
        << "        ^p_v4:\n"
        << "          %vc4 = spirv.ShiftRightLogical %count, %c2 : i32, i32\n"
        << "          %dv4 = spirv.ShiftRightLogical %dim, %c2 : i32, i32\n";
    emit_emb_copy("v4", "%b0_v2", "%b1_v2", b215::kSbV2I32, "vector<2xi32>", "%z_v2", "%vc4",
                  "%dv4");
    out << "          spirv.Branch ^p_n8d\n"
        << "        ^p_sc:\n";
    emit_emb_copy("sc", "%b0", "%b1", b215::kSbI16, "i16", "%z_i16", "%count", "%dim");
    out << "          spirv.Branch ^p_n8d\n"
        << "        ^p_n8d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^p_done\n"
        << "      ^p_done:\n"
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
      << "@arg0, @arg0_v4, " << (is_f16 ? "@arg0_v2, " : "") << "@arg1, @arg1_v4, "
      << (is_f16 ? "@arg1_v2, " : "") << "@arg2, @arg3, @arg4, @arg5\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #208: `metaflux_general_argmax_min_lds`
//   11 params = 4 SSBO (arg0..1 W, arg2..3 R) + 7 PushConstant (28 B),
//   64 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, Wave32 + Wave64.
// =============================================================================
std::string build_b215_argmax_min_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wg8 = "!spirv.ptr<!spirv.array<8 x i32>, Workgroup>";
  const char* const wg4 = "!spirv.ptr<!spirv.array<4 x i32>, Workgroup>";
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
      << "  spirv.GlobalVariable @shVal : " << wg8 << "\n"
      << "  spirv.GlobalVariable @shValHi : " << wg4 << "\n"
      << "  spirv.GlobalVariable @shIdx : " << wg4 << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b215::kSbI32Arr << "\n";
  for (std::size_t i = 4U; i < 11U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_blo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bhi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_oi = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_inv = spirv.Constant -1 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %shVal = spirv.mlir.addressof @shVal : " << wg8 << "\n"
      << "    %shValHi = spirv.mlir.addressof @shValHi : " << wg4 << "\n"
      << "    %shIdx = spirv.mlir.addressof @shIdx : " << wg4 << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b215::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b215::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b215::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b215::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b215::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b215::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << b215::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b215::kSbV4I32 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3 : " << b215::kSbI32Arr << "\n";
  const char* const sn[7] = {"rows", "cols", "flags", "p_in_rs", "p_sos_ds", "src_off", "resv"};
  for (int i = 0; i < 7; ++i) {
    out << "    %ps" << i << " = spirv.mlir.addressof @arg" << (4 + i) << " : " << b215::kSbI32
        << "\n"
        << "    %ps" << i << "_0 = spirv.AccessChain %ps" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %ps" << i << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %dt_flt = spirv.ULessThan %dt, %c3 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %m_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %m_b = spirv.BitwiseAnd %m_sh, %c1 : i32\n"
      << "    %is_min = spirv.INotEqual %m_b, %c0 : i32\n"
      << "    %wv_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %wv_b = spirv.BitwiseAnd %wv_sh, %c1 : i32\n"
      << "    %w_vals = spirv.INotEqual %wv_b, %c0 : i32\n"
      << "    %wi_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %wi_b = spirv.BitwiseAnd %wi_sh, %c1 : i32\n"
      << "    %w_idx = spirv.INotEqual %wi_b, %c0 : i32\n"
      << "    %i32_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %sub_mode = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %vk_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %vk_b = spirv.BitwiseAnd %vk_sh, %c1 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vk_b, %c0 : i32\n";

  // Helper: exact PyTorch compare & update (%v_blo, %v_bhi, %v_bi).
  // mode_kind: 0=float (c_lo is f32 SSA!), 1=i32, 2=i64 (c_lo, c_hi are i32 SSA).
  auto emit_upd = [&](const std::string& t, int mk, const std::string& c_lo,
                      const std::string& c_hi, const std::string& c_idx, bool check_cvalid) {
    out << "            %bi_" << t << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "            %blo_" << t << " = spirv.Load \"Function\" %v_blo : i32\n"
        << "            %bemp_" << t << " = spirv.IEqual %bi_" << t << ", %c_inv : i32\n"
        << "            %ilt_" << t << " = spirv.ULessThan " << c_idx << ", %bi_" << t << " : i32\n";
    if (mk == 0) {
      out << "            %bf_" << t << " = spirv.Bitcast %blo_" << t << " : i32 to f32\n"
          << "            %cnan_" << t << " = spirv.FUnordNotEqual " << c_lo << ", " << c_lo
          << " : f32\n"
          << "            %bnan_" << t << " = spirv.FUnordNotEqual %bf_" << t << ", %bf_" << t
          << " : f32\n"
          << "            %nbn_" << t << " = spirv.LogicalNot %bnan_" << t << " : i1\n"
          << "            %nn2_" << t << " = spirv.LogicalAnd %cnan_" << t << ", %bnan_" << t
          << " : i1\n"
          << "            %feq_" << t << " = spirv.FOrdEqual " << c_lo << ", %bf_" << t << " : f32\n"
          << "            %teq_" << t << " = spirv.LogicalOr %feq_" << t << ", %nn2_" << t
          << " : i1\n"
          << "            %tie_" << t << " = spirv.LogicalAnd %teq_" << t << ", %ilt_" << t
          << " : i1\n"
          << "            %fgt_" << t << " = spirv.FOrdGreaterThan " << c_lo << ", %bf_" << t
          << " : f32\n"
          << "            %flt_" << t << " = spirv.FOrdLessThan " << c_lo << ", %bf_" << t
          << " : f32\n"
          << "            %fvw_" << t << " = spirv.Select %is_min, %flt_" << t << ", %fgt_" << t
          << " : i1, i1\n"
          << "            %nw_" << t << " = spirv.LogicalAnd %cnan_" << t << ", %nbn_" << t
          << " : i1\n"
          << "            %fw_" << t << " = spirv.LogicalAnd %nbn_" << t << ", %fvw_" << t
          << " : i1\n"
          << "            %b0_" << t << " = spirv.LogicalOr %nw_" << t << ", %tie_" << t << " : i1\n"
          << "            %bet_" << t << " = spirv.LogicalOr %b0_" << t << ", %fw_" << t << " : i1\n"
          << "            %cb_" << t << " = spirv.Bitcast " << c_lo << " : f32 to i32\n";
    } else if (mk == 1) {
      out << "            %igt_" << t << " = spirv.SGreaterThan " << c_lo << ", %blo_" << t
          << " : i32\n"
          << "            %ilts_" << t << " = spirv.SLessThan " << c_lo << ", %blo_" << t
          << " : i32\n"
          << "            %ieq_" << t << " = spirv.IEqual " << c_lo << ", %blo_" << t << " : i32\n"
          << "            %ivw_" << t << " = spirv.Select %is_min, %ilts_" << t << ", %igt_" << t
          << " : i1, i1\n"
          << "            %tie_" << t << " = spirv.LogicalAnd %ieq_" << t << ", %ilt_" << t
          << " : i1\n"
          << "            %bet_" << t << " = spirv.LogicalOr %ivw_" << t << ", %tie_" << t
          << " : i1\n";
    } else {
      out << "            %bhi_" << t << " = spirv.Load \"Function\" %v_bhi : i32\n"
          << "            %hgt_" << t << " = spirv.SGreaterThan " << c_hi << ", %bhi_" << t
          << " : i32\n"
          << "            %hlt_" << t << " = spirv.SLessThan " << c_hi << ", %bhi_" << t
          << " : i32\n"
          << "            %heq_" << t << " = spirv.IEqual " << c_hi << ", %bhi_" << t << " : i32\n"
          << "            %lgt_" << t << " = spirv.UGreaterThan " << c_lo << ", %blo_" << t
          << " : i32\n"
          << "            %llt_" << t << " = spirv.ULessThan " << c_lo << ", %blo_" << t
          << " : i32\n"
          << "            %leq_" << t << " = spirv.IEqual " << c_lo << ", %blo_" << t << " : i32\n"
          << "            %eg_" << t << " = spirv.LogicalAnd %heq_" << t << ", %lgt_" << t
          << " : i1\n"
          << "            %el_" << t << " = spirv.LogicalAnd %heq_" << t << ", %llt_" << t
          << " : i1\n"
          << "            %gt64_" << t << " = spirv.LogicalOr %hgt_" << t << ", %eg_" << t
          << " : i1\n"
          << "            %lt64_" << t << " = spirv.LogicalOr %hlt_" << t << ", %el_" << t
          << " : i1\n"
          << "            %eq64_" << t << " = spirv.LogicalAnd %heq_" << t << ", %leq_" << t
          << " : i1\n"
          << "            %vw64_" << t << " = spirv.Select %is_min, %lt64_" << t << ", %gt64_" << t
          << " : i1, i1\n"
          << "            %tie_" << t << " = spirv.LogicalAnd %eq64_" << t << ", %ilt_" << t
          << " : i1\n"
          << "            %bet_" << t << " = spirv.LogicalOr %vw64_" << t << ", %tie_" << t
          << " : i1\n";
    }
    const std::string c_store_lo = (mk == 0) ? ("%cb_" + t) : c_lo;
    out << "            %tk0_" << t << " = spirv.LogicalOr %bemp_" << t << ", %bet_" << t << " : i1\n";
    if (check_cvalid) {
      out << "            %cv_" << t << " = spirv.INotEqual " << c_idx << ", %c_inv : i32\n"
          << "            %tk_" << t << " = spirv.LogicalAnd %cv_" << t << ", %tk0_" << t
          << " : i1\n";
    } else {
      out << "            %tk_" << t << " = spirv.LogicalAnd %tk0_" << t << ", %tk0_" << t
          << " : i1\n";
    }
    out << "            %nlo_" << t << " = spirv.Select %tk_" << t << ", " << c_store_lo
        << ", %blo_" << t << " : i1, i32\n"
        << "            %ni_" << t << " = spirv.Select %tk_" << t << ", " << c_idx << ", %bi_" << t
        << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_blo, %nlo_" << t << " : i32\n"
        << "            spirv.Store \"Function\" %v_bi, %ni_" << t << " : i32\n";
    if (mk == 2) {
      out << "            %nhi_" << t << " = spirv.Select %tk_" << t << ", " << c_hi << ", %bhi_"
          << t << " : i1, i32\n"
          << "            spirv.Store \"Function\" %v_bhi, %nhi_" << t << " : i32\n";
    }
  };

  // Helper: write final (blo, bhi, bi) to arg0[out_slot] & arg1[out_slot].
  auto emit_write_out = [&](const std::string& t, const std::string& slot) {
    out << "            %wlo_" << t << " = spirv.Load \"Function\" %v_blo : i32\n"
        << "            %whi_" << t << " = spirv.Load \"Function\" %v_bhi : i32\n"
        << "            %wbi_" << t << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %w_vals, ^wv_" << t << ", ^wvd_" << t << "\n"
        << "            ^wv_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^wvf32_" << t << ", ^wvnf_" << t << "\n"
        << "              ^wvf32_" << t << ":\n"
        << "                %wp0_" << t << " = spirv.AccessChain %b0_i32[%c0, " << slot
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %wp0_" << t << ", %wlo_" << t << " : i32\n"
        << "                spirv.Branch ^wvd0_" << t << "\n"
        << "              ^wvnf_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_flt, ^wv16_" << t << ", ^wvi_" << t << "\n"
        << "                ^wv16_" << t << ":\n"
        << "                  %wf_" << t << " = spirv.Bitcast %wlo_" << t << " : i32 to f32\n";
    b215::emit_f32_to_i16(out, t + "_bf", 1, "%wf_" + t, "%wbf_" + t);
    b215::emit_f32_to_i16(out, t + "_fh", 2, "%wf_" + t, "%wfh_" + t);
    out << "                  %w16_" << t << " = spirv.Select %dt_bf, %wbf_" << t << ", %wfh_" << t
        << " : i1, i16\n"
        << "                  %wp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << slot
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %wp16_" << t << ", %w16_" << t
        << " : i16\n"
        << "                  spirv.Branch ^wvd1_" << t << "\n"
        << "                ^wvi_" << t << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dt_i32, ^wvi32_" << t << ", ^wvi64_" << t
        << "\n"
        << "                  ^wvi32_" << t << ":\n"
        << "                    %wpi32_" << t << " = spirv.AccessChain %b0_i32[%c0, " << slot
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %wpi32_" << t << ", %wlo_" << t
        << " : i32\n"
        << "                    spirv.Branch ^wvd2_" << t << "\n"
        << "                  ^wvi64_" << t << ":\n"
        << "                    %wv64_" << t << " = spirv.CompositeConstruct %wlo_" << t
        << ", %whi_" << t << " : (i32, i32) -> vector<2xi32>\n"
        << "                    %wpi64_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << slot
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %wpi64_" << t << ", %wv64_" << t
        << " : vector<2xi32>\n"
        << "                    spirv.Branch ^wvd2_" << t << "\n"
        << "                  ^wvd2_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^wvd1_" << t << "\n"
        << "                ^wvd1_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^wvd0_" << t << "\n"
        << "              ^wvd0_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^wvd_" << t << "\n"
        << "            ^wvd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %w_idx, ^wi_" << t << ", ^wid_" << t << "\n"
        << "            ^wi_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %idx_i32, ^wii32_" << t << ", ^wii64_" << t << "\n"
        << "              ^wii32_" << t << ":\n"
        << "                %wip32_" << t << " = spirv.AccessChain %b1_i32[%c0, " << slot
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %wip32_" << t << ", %wbi_" << t
        << " : i32\n"
        << "                spirv.Branch ^wiid_" << t << "\n"
        << "              ^wii64_" << t << ":\n"
        << "                %wiv64_" << t << " = spirv.CompositeConstruct %wbi_" << t
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                %wip64_" << t << " = spirv.AccessChain %b1_v2i[%c0, " << slot
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %wip64_" << t << ", %wiv64_" << t
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^wiid_" << t << "\n"
        << "              ^wiid_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^wid_" << t << "\n"
        << "            ^wid_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: WG-wide Wave32/64 ShuffleXor + 64B LDS combine, writing out_slot from tid == 0.
  auto emit_wg_reduce_and_store = [&](const std::string& t, const std::string& out_slot) {
    out << "          %is64_" << t << " = spirv.IEqual %sgsz, %c64 : i32\n"
        << "          %sgm_" << t << " = spirv.ISub %sgsz, %c1 : i32\n"
        << "          %ln_" << t << " = spirv.BitwiseAnd %tid, %sgm_" << t << " : i32\n"
        << "          %sgsh_" << t << " = spirv.Select %is64_" << t << ", %c6, %c5 : i1, i32\n"
        << "          %wp_" << t << " = spirv.ShiftRightLogical %tid, %sgsh_" << t << " : i32, i32\n"
        << "          %nwp_" << t << " = spirv.Select %is64_" << t << ", %c2, %c4 : i1, i32\n";
    auto emit_shxor_step = [&](const std::string& st, const char* mask_c) {
      out << "            %sl0_" << st << " = spirv.Load \"Function\" %v_blo : i32\n"
          << "            %sh0_" << st << " = spirv.Load \"Function\" %v_bhi : i32\n"
          << "            %si0_" << st << " = spirv.Load \"Function\" %v_bi : i32\n"
          << "            %xl_" << st << " = spirv.GroupNonUniformShuffleXor <Subgroup> %sl0_" << st
          << ", " << mask_c << " : i32, i32\n"
          << "            %xh_" << st << " = spirv.GroupNonUniformShuffleXor <Subgroup> %sh0_" << st
          << ", " << mask_c << " : i32, i32\n"
          << "            %xi_" << st << " = spirv.GroupNonUniformShuffleXor <Subgroup> %si0_" << st
          << ", " << mask_c << " : i32, i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dt_flt, ^xf_" << st << ", ^xnf_" << st << "\n"
          << "            ^xf_" << st << ":\n"
          << "              %xff_" << st << " = spirv.Bitcast %xl_" << st << " : i32 to f32\n";
      emit_upd(st + "_f", 0, "%xff_" + st, "%c0", "%xi_" + st, true);
      out << "              spirv.Branch ^xd_" << st << "\n"
          << "            ^xnf_" << st << ":\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dt_i32, ^xi3_" << st << ", ^xi6_" << st
          << "\n"
          << "              ^xi3_" << st << ":\n";
      emit_upd(st + "_i3", 1, "%xl_" + st, "%c0", "%xi_" + st, true);
      out << "                spirv.Branch ^xnd_" << st << "\n"
          << "              ^xi6_" << st << ":\n";
      emit_upd(st + "_i6", 2, "%xl_" + st, "%xh_" + st, "%xi_" + st, true);
      out << "                spirv.Branch ^xnd_" << st << "\n"
          << "              ^xnd_" << st << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^xd_" << st << "\n"
          << "            ^xd_" << st << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    for (int s = 0; s < 5; ++s) {
      emit_shxor_step(t + "_s" + std::to_string(s), masks[s]);
    }
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is64_" << t << ", ^w64_" << t << ", ^w64d_" << t
        << "\n"
        << "          ^w64_" << t << ":\n";
    emit_shxor_step(t + "_s5", "%c32");
    out << "            spirv.Branch ^w64d_" << t << "\n"
        << "          ^w64d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ln0_" << t << " = spirv.IEqual %ln_" << t << ", %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ln0_" << t << ", ^sw_" << t << ", ^swd_" << t
        << "\n"
        << "          ^sw_" << t << ":\n"
        << "            %wlo_" << t << " = spirv.Load \"Function\" %v_blo : i32\n"
        << "            %whi_" << t << " = spirv.Load \"Function\" %v_bhi : i32\n"
        << "            %wbi_" << t << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "            %pl_" << t << " = spirv.AccessChain %shVal[%wp_" << t << "] : " << wg8
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "            %ph_" << t << " = spirv.AccessChain %shValHi[%wp_" << t << "] : " << wg4
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "            %pi_" << t << " = spirv.AccessChain %shIdx[%wp_" << t << "] : " << wg4
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "            spirv.Store \"Workgroup\" %pl_" << t << ", %wlo_" << t << " : i32\n"
        << "            spirv.Store \"Workgroup\" %ph_" << t << ", %whi_" << t << " : i32\n"
        << "            spirv.Store \"Workgroup\" %pi_" << t << ", %wbi_" << t << " : i32\n"
        << "            spirv.Branch ^swd_" << t << "\n"
        << "          ^swd_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          %t0_" << t << " = spirv.IEqual %tid, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %t0_" << t << ", ^f0_" << t << ", ^f0d_" << t << "\n"
        << "          ^f0_" << t << ":\n"
        << "            spirv.Store \"Function\" %v_k, %c1 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^flh_" << t << "\n"
        << "            ^flh_" << t << ":\n"
        << "              %fw_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
        << "              %fc_" << t << " = spirv.ULessThan %fw_" << t << ", %nwp_" << t << " : i32\n"
        << "              spirv.BranchConditional %fc_" << t << ", ^flb_" << t << ", ^fle_" << t
        << "\n"
        << "            ^flb_" << t << ":\n"
        << "              %fpl_" << t << " = spirv.AccessChain %shVal[%fw_" << t << "] : " << wg8
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "              %fph_" << t << " = spirv.AccessChain %shValHi[%fw_" << t << "] : " << wg4
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "              %fpi_" << t << " = spirv.AccessChain %shIdx[%fw_" << t << "] : " << wg4
        << ", i32 -> " << b215::kPWgI32 << "\n"
        << "              %fvl_" << t << " = spirv.Load \"Workgroup\" %fpl_" << t << " : i32\n"
        << "              %fvh_" << t << " = spirv.Load \"Workgroup\" %fph_" << t << " : i32\n"
        << "              %fvi_" << t << " = spirv.Load \"Workgroup\" %fpi_" << t << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_flt, ^ff_" << t << ", ^fnf_" << t << "\n"
        << "              ^ff_" << t << ":\n"
        << "                %fvf_" << t << " = spirv.Bitcast %fvl_" << t << " : i32 to f32\n";
    emit_upd(t + "_wf", 0, "%fvf_" + t, "%c0", "%fvi_" + t, true);
    out << "                spirv.Branch ^ffd_" << t << "\n"
        << "              ^fnf_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_i32, ^fi3_" << t << ", ^fi6_" << t << "\n"
        << "                ^fi3_" << t << ":\n";
    emit_upd(t + "_wi3", 1, "%fvl_" + t, "%c0", "%fvi_" + t, true);
    out << "                  spirv.Branch ^find_" << t << "\n"
        << "                ^fi6_" << t << ":\n";
    emit_upd(t + "_wi6", 2, "%fvl_" + t, "%fvh_" + t, "%fvi_" + t, true);
    out << "                  spirv.Branch ^find_" << t << "\n"
        << "                ^find_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ffd_" << t << "\n"
        << "              ^ffd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %fwn_" << t << " = spirv.IAdd %fw_" << t << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %fwn_" << t << " : i32\n"
        << "              spirv.Branch ^flh_" << t << "\n"
        << "            ^fle_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    emit_write_out(t + "_wo", out_slot);
    out << "            spirv.Branch ^f0d_" << t << "\n"
        << "          ^f0d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %sm_lt2 = spirv.ULessThan %sub_mode, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %sm_lt2, ^sm01, ^sm23\n"
      // =======================================================================
      // sub_mode 0 (`row_wg`) & sub_mode 1 (`multi_wg_tile`): 16B vectorized!
      // =======================================================================
      << "    ^sm01:\n"
      << "      %is_sm1 = spirv.IEqual %sub_mode, %c1 : i32\n"
      << "      %rs_nz = spirv.INotEqual %p_in_rs, %c0 : i32\n"
      << "      %rstride = spirv.Select %rs_nz, %p_in_rs, %cols : i1, i32\n"
      << "      %ds_nz = spirv.INotEqual %p_sos_ds, %c0 : i32\n"
      << "      %dstride = spirv.Select %ds_nz, %p_sos_ds, %c1 : i1, i32\n"
      << "      %s0_off = spirv.IMul %wid, %rstride : i32\n"
      << "      %s1_off = spirv.IMul %wid, %cols : i32\n"
      << "      %seg_rel = spirv.Select %is_sm1, %s1_off, %s0_off : i1, i32\n"
      << "      %seg_start = spirv.IAdd %src_off, %seg_rel : i32\n"
      << "      %rem1 = spirv.ISub %rows, %s1_off : i32\n"
      << "      %c_lt_r = spirv.ULessThan %cols, %rem1 : i32\n"
      << "      %len1 = spirv.Select %c_lt_r, %cols, %rem1 : i1, i32\n"
      << "      %seg_len = spirv.Select %is_sm1, %len1, %cols : i1, i32\n"
      << "      %idx_bias = spirv.Select %is_sm1, %s1_off, %c0 : i1, i32\n"
      << "      %os0 = spirv.IMul %wid, %dstride : i32\n"
      << "      %out_slot = spirv.Select %is_sm1, %wid, %os0 : i1, i32\n"
      << "      %ok0 = spirv.ULessThan %wid, %rows : i32\n"
      << "      %ok1 = spirv.ULessThan %s1_off, %rows : i32\n"
      << "      %wg_ok0 = spirv.Select %is_sm1, %ok1, %ok0 : i1, i1\n"
      << "      %len_nz = spirv.UGreaterThan %seg_len, %c0 : i32\n"
      << "      %wg_ok = spirv.LogicalAnd %wg_ok0, %len_nz : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %wg_ok, ^s01_go, ^s01_done\n"
      << "      ^s01_go:\n"
      << "        spirv.Store \"Function\" %v_blo, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_bhi, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_bi, %c_inv : i32\n"
      // Dispatch by hoisted dt + vec_ok alignment check
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^s01_f32, ^s01_nf32\n"
      // --- f32 (4B; 16B v4f when vec_ok && (seg_start & 3) == 0) ---
      << "        ^s01_f32:\n"
      << "          %f32_al = spirv.BitwiseAnd %seg_start, %c3 : i32\n"
      << "          %f32_a0 = spirv.IEqual %f32_al, %c0 : i32\n"
      << "          %f32_vok = spirv.LogicalAnd %vec_ok, %f32_a0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %f32_vok, ^f32_v, ^f32_s\n"
      << "          ^f32_v:\n"
      << "            %f32_vc = spirv.ShiftRightLogical %seg_len, %c2 : i32, i32\n"
      << "            %f32_vb = spirv.ShiftRightLogical %seg_start, %c2 : i32, i32\n"
      << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^f32vh\n"
      << "            ^f32vh:\n"
      << "              %f32vi = spirv.Load \"Function\" %v_k : i32\n"
      << "              %f32vc = spirv.ULessThan %f32vi, %f32_vc : i32\n"
      << "              spirv.BranchConditional %f32vc, ^f32vb, ^f32ve\n"
      << "            ^f32vb:\n"
      << "              %f32vp = spirv.IAdd %f32_vb, %f32vi : i32\n"
      << "              %f32ap = spirv.AccessChain %b2_v4f[%c0, %f32vp] : " << b215::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %f32vv = spirv.Load \"StorageBuffer\" %f32ap : vector<4xf32>\n"
      << "              %f32b4 = spirv.ShiftLeftLogical %f32vi, %c2 : i32, i32\n"
      << "              %f32gi0 = spirv.IAdd %idx_bias, %f32b4 : i32\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "              %f32e_" << qs << " = spirv.CompositeExtract %f32vv[" << q
        << " : i32] : vector<4xf32>\n";
    if (q > 0) {
      out << "              %f32gi_" << qs << " = spirv.IAdd %f32gi0, %c" << q << " : i32\n";
    }
    emit_upd("f32v" + qs, 0, "%f32e_" + qs, "%c0", (q == 0 ? "%f32gi0" : ("%f32gi_" + qs)), false);
  }
  out << "              %f32vn = spirv.IAdd %f32vi, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %f32vn : i32\n"
      << "              spirv.Branch ^f32vh\n"
      << "            ^f32ve:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %f32_tb = spirv.ShiftLeftLogical %f32_vc, %c2 : i32, i32\n"
      << "            %f32_tk = spirv.IAdd %f32_tb, %tid : i32\n"
      << "            %f32_tok = spirv.ULessThan %f32_tk, %seg_len : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f32_tok, ^f32tg, ^f32td\n"
      << "            ^f32tg:\n"
      << "              %f32tp = spirv.IAdd %seg_start, %f32_tk : i32\n"
      << "              %f32tgi = spirv.IAdd %idx_bias, %f32_tk : i32\n";
  b215::emit_load_f32_dt(out, "f32t", 0, "%b2_f32", "%b2_i16", "%f32tp", "%f32tv");
  emit_upd("f32t", 0, "%f32tv", "%c0", "%f32tgi", false);
  out << "              spirv.Branch ^f32td\n"
      << "            ^f32td:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f32_d\n"
      << "          ^f32_s:\n"
      << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^f32sh\n"
      << "            ^f32sh:\n"
      << "              %f32sk = spirv.Load \"Function\" %v_k : i32\n"
      << "              %f32sc = spirv.ULessThan %f32sk, %seg_len : i32\n"
      << "              spirv.BranchConditional %f32sc, ^f32sb, ^f32se\n"
      << "            ^f32sb:\n"
      << "              %f32sp = spirv.IAdd %seg_start, %f32sk : i32\n"
      << "              %f32sgi = spirv.IAdd %idx_bias, %f32sk : i32\n";
  b215::emit_load_f32_dt(out, "f32s", 0, "%b2_f32", "%b2_i16", "%f32sp", "%f32sv");
  emit_upd("f32s", 0, "%f32sv", "%c0", "%f32sgi", false);
  out << "              %f32sn = spirv.IAdd %f32sk, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %f32sn : i32\n"
      << "              spirv.Branch ^f32sh\n"
      << "            ^f32se:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f32_d\n"
      << "          ^f32_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s01_dt_d\n"
      // --- bf16 / f16 (2B; 16B v4i = 8 elems/load!) / i32 / i64 ---
      << "        ^s01_nf32:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_flt, ^s01_16b, ^s01_int\n"
      << "          ^s01_16b:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^s01_bf, ^s01_f16\n";
  for (int hdt = 1; hdt <= 2; ++hdt) {
    const std::string ht = (hdt == 1) ? "bf" : "f16";
    out << "            ^s01_" << ht << ":\n"
        << "              %" << ht << "_al = spirv.BitwiseAnd %seg_start, %c7 : i32\n"
        << "              %" << ht << "_a0 = spirv.IEqual %" << ht << "_al, %c0 : i32\n"
        << "              %" << ht << "_vok = spirv.LogicalAnd %vec_ok, %" << ht << "_a0 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %" << ht << "_vok, ^" << ht << "_v, ^" << ht
        << "_s\n"
        << "              ^" << ht << "_v:\n"
        << "                %" << ht << "_vc = spirv.ShiftRightLogical %seg_len, %c3 : i32, i32\n"
        << "                %" << ht << "_vb = spirv.ShiftRightLogical %seg_start, %c3 : i32, i32\n"
        << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^" << ht << "vh\n"
        << "                ^" << ht << "vh:\n"
        << "                  %" << ht << "vi = spirv.Load \"Function\" %v_k : i32\n"
        << "                  %" << ht << "vc = spirv.ULessThan %" << ht << "vi, %" << ht
        << "_vc : i32\n"
        << "                  spirv.BranchConditional %" << ht << "vc, ^" << ht << "vb, ^" << ht
        << "ve\n"
        << "                ^" << ht << "vb:\n"
        << "                  %" << ht << "vp = spirv.IAdd %" << ht << "_vb, %" << ht
        << "vi : i32\n"
        << "                  %" << ht << "ap = spirv.AccessChain %b2_v4i[%c0, %" << ht << "vp] : "
        << b215::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %" << ht << "vv = spirv.Load \"StorageBuffer\" %" << ht
        << "ap : vector<4xi32>\n"
        << "                  %" << ht << "b8 = spirv.ShiftLeftLogical %" << ht
        << "vi, %c3 : i32, i32\n"
        << "                  %" << ht << "gi0 = spirv.IAdd %idx_bias, %" << ht << "b8 : i32\n";
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      out << "                  %" << ht << "w" << ws << " = spirv.CompositeExtract %" << ht
          << "vv[" << w << " : i32] : vector<4xi32>\n";
      b215::emit_unpack_i32_2f(out, ht + "u" + ws, hdt, "%" + ht + "w" + ws,
                               "%" + ht + "e" + std::to_string(w * 2),
                               "%" + ht + "e" + std::to_string(w * 2 + 1));
      for (int p = 0; p < 2; ++p) {
        const int idx_q = w * 2 + p;
        const std::string qs = std::to_string(idx_q);
        std::string gi_s = "%" + ht + "gi0";
        if (idx_q > 0) {
          out << "                  %" << ht << "gi" << qs << " = spirv.IAdd %" << ht
              << "gi0, %c" << idx_q << " : i32\n";
          gi_s = "%" + ht + "gi" + qs;
        }
        emit_upd(ht + "v" + qs, 0, "%" + ht + "e" + qs, "%c0", gi_s, false);
      }
    }
    out << "                  %" << ht << "vn = spirv.IAdd %" << ht << "vi, %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_k, %" << ht << "vn : i32\n"
        << "                  spirv.Branch ^" << ht << "vh\n"
        << "                ^" << ht << "ve:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %" << ht << "_tb = spirv.ShiftLeftLogical %" << ht
        << "_vc, %c3 : i32, i32\n"
        << "                %" << ht << "_tk = spirv.IAdd %" << ht << "_tb, %tid : i32\n"
        << "                %" << ht << "_tok = spirv.ULessThan %" << ht << "_tk, %seg_len : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %" << ht << "_tok, ^" << ht << "tg, ^" << ht
        << "td\n"
        << "                ^" << ht << "tg:\n"
        << "                  %" << ht << "tp = spirv.IAdd %seg_start, %" << ht << "_tk : i32\n"
        << "                  %" << ht << "tgi = spirv.IAdd %idx_bias, %" << ht << "_tk : i32\n";
    b215::emit_load_f32_dt(out, ht + "t", hdt, "%b2_f32", "%b2_i16", "%" + ht + "tp",
                           "%" + ht + "tv");
    emit_upd(ht + "t", 0, "%" + ht + "tv", "%c0", "%" + ht + "tgi", false);
    out << "                  spirv.Branch ^" << ht << "td\n"
        << "                ^" << ht << "td:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^" << ht << "_d\n"
        << "              ^" << ht << "_s:\n"
        << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^" << ht << "sh\n"
        << "                ^" << ht << "sh:\n"
        << "                  %" << ht << "sk = spirv.Load \"Function\" %v_k : i32\n"
        << "                  %" << ht << "sc = spirv.ULessThan %" << ht << "sk, %seg_len : i32\n"
        << "                  spirv.BranchConditional %" << ht << "sc, ^" << ht << "sb, ^" << ht
        << "se\n"
        << "                ^" << ht << "sb:\n"
        << "                  %" << ht << "sp = spirv.IAdd %seg_start, %" << ht << "sk : i32\n"
        << "                  %" << ht << "sgi = spirv.IAdd %idx_bias, %" << ht << "sk : i32\n";
    b215::emit_load_f32_dt(out, ht + "s", hdt, "%b2_f32", "%b2_i16", "%" + ht + "sp",
                           "%" + ht + "sv");
    emit_upd(ht + "s", 0, "%" + ht + "sv", "%c0", "%" + ht + "sgi", false);
    out << "                  %" << ht << "sn = spirv.IAdd %" << ht << "sk, %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_k, %" << ht << "sn : i32\n"
        << "                  spirv.Branch ^" << ht << "sh\n"
        << "                ^" << ht << "se:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^" << ht << "_d\n"
        << "              ^" << ht << "_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^s01_16bd\n";
  }
  out << "            ^s01_16bd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s01_nfd\n"
      // --- i32 (16B v4i) & i64 (16B v4i = 2xi64) ---
      << "          ^s01_int:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_i32, ^s01_i32, ^s01_i64\n"
      << "            ^s01_i32:\n"
      << "              %i32_al = spirv.BitwiseAnd %seg_start, %c3 : i32\n"
      << "              %i32_a0 = spirv.IEqual %i32_al, %c0 : i32\n"
      << "              %i32_vok = spirv.LogicalAnd %vec_ok, %i32_a0 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %i32_vok, ^i32_v, ^i32_s\n"
      << "              ^i32_v:\n"
      << "                %i32_vc = spirv.ShiftRightLogical %seg_len, %c2 : i32, i32\n"
      << "                %i32_vb = spirv.ShiftRightLogical %seg_start, %c2 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^i32vh\n"
      << "                ^i32vh:\n"
      << "                  %i32vi = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %i32vc = spirv.ULessThan %i32vi, %i32_vc : i32\n"
      << "                  spirv.BranchConditional %i32vc, ^i32vb, ^i32ve\n"
      << "                ^i32vb:\n"
      << "                  %i32vp = spirv.IAdd %i32_vb, %i32vi : i32\n"
      << "                  %i32ap = spirv.AccessChain %b2_v4i[%c0, %i32vp] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %i32vv = spirv.Load \"StorageBuffer\" %i32ap : vector<4xi32>\n"
      << "                  %i32b4 = spirv.ShiftLeftLogical %i32vi, %c2 : i32, i32\n"
      << "                  %i32gi0 = spirv.IAdd %idx_bias, %i32b4 : i32\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "                  %i32e_" << qs << " = spirv.CompositeExtract %i32vv[" << q
        << " : i32] : vector<4xi32>\n";
    if (q > 0) {
      out << "                  %i32gi_" << qs << " = spirv.IAdd %i32gi0, %c" << q << " : i32\n";
    }
    emit_upd("i32v" + qs, 1, "%i32e_" + qs, "%c0", (q == 0 ? "%i32gi0" : ("%i32gi_" + qs)), false);
  }
  out << "                  %i32vn = spirv.IAdd %i32vi, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %i32vn : i32\n"
      << "                  spirv.Branch ^i32vh\n"
      << "                ^i32ve:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %i32_tb = spirv.ShiftLeftLogical %i32_vc, %c2 : i32, i32\n"
      << "                %i32_tk = spirv.IAdd %i32_tb, %tid : i32\n"
      << "                %i32_tok = spirv.ULessThan %i32_tk, %seg_len : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %i32_tok, ^i32tg, ^i32td\n"
      << "                ^i32tg:\n"
      << "                  %i32tp = spirv.IAdd %seg_start, %i32_tk : i32\n"
      << "                  %i32tgi = spirv.IAdd %idx_bias, %i32_tk : i32\n"
      << "                  %i32tap = spirv.AccessChain %b2_i32[%c0, %i32tp] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %i32tv = spirv.Load \"StorageBuffer\" %i32tap : i32\n";
  emit_upd("i32t", 1, "%i32tv", "%c0", "%i32tgi", false);
  out << "                  spirv.Branch ^i32td\n"
      << "                ^i32td:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^i32_d\n"
      << "              ^i32_s:\n"
      << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^i32sh\n"
      << "                ^i32sh:\n"
      << "                  %i32sk = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %i32sc = spirv.ULessThan %i32sk, %seg_len : i32\n"
      << "                  spirv.BranchConditional %i32sc, ^i32sb, ^i32se\n"
      << "                ^i32sb:\n"
      << "                  %i32sp = spirv.IAdd %seg_start, %i32sk : i32\n"
      << "                  %i32sgi = spirv.IAdd %idx_bias, %i32sk : i32\n"
      << "                  %i32sap = spirv.AccessChain %b2_i32[%c0, %i32sp] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %i32sv = spirv.Load \"StorageBuffer\" %i32sap : i32\n";
  emit_upd("i32s", 1, "%i32sv", "%c0", "%i32sgi", false);
  out << "                  %i32sn = spirv.IAdd %i32sk, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %i32sn : i32\n"
      << "                  spirv.Branch ^i32sh\n"
      << "                ^i32se:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^i32_d\n"
      << "              ^i32_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s01_id\n"
      << "            ^s01_i64:\n"
      << "              %i64_al = spirv.BitwiseAnd %seg_start, %c1 : i32\n"
      << "              %i64_a0 = spirv.IEqual %i64_al, %c0 : i32\n"
      << "              %i64_vok = spirv.LogicalAnd %vec_ok, %i64_a0 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %i64_vok, ^i64_v, ^i64_s\n"
      << "              ^i64_v:\n"
      << "                %i64_vc = spirv.ShiftRightLogical %seg_len, %c1 : i32, i32\n"
      << "                %i64_vb = spirv.ShiftRightLogical %seg_start, %c1 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^i64vh\n"
      << "                ^i64vh:\n"
      << "                  %i64vi = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %i64vc = spirv.ULessThan %i64vi, %i64_vc : i32\n"
      << "                  spirv.BranchConditional %i64vc, ^i64vb, ^i64ve\n"
      << "                ^i64vb:\n"
      << "                  %i64vp = spirv.IAdd %i64_vb, %i64vi : i32\n"
      << "                  %i64ap = spirv.AccessChain %b2_v4i[%c0, %i64vp] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %i64vv = spirv.Load \"StorageBuffer\" %i64ap : vector<4xi32>\n"
      << "                  %i64b2 = spirv.ShiftLeftLogical %i64vi, %c1 : i32, i32\n"
      << "                  %i64gi0 = spirv.IAdd %idx_bias, %i64b2 : i32\n"
      << "                  %i64gi1 = spirv.IAdd %i64gi0, %c1 : i32\n"
      << "                  %i64l0 = spirv.CompositeExtract %i64vv[0 : i32] : vector<4xi32>\n"
      << "                  %i64h0 = spirv.CompositeExtract %i64vv[1 : i32] : vector<4xi32>\n"
      << "                  %i64l1 = spirv.CompositeExtract %i64vv[2 : i32] : vector<4xi32>\n"
      << "                  %i64h1 = spirv.CompositeExtract %i64vv[3 : i32] : vector<4xi32>\n";
  emit_upd("i64v0", 2, "%i64l0", "%i64h0", "%i64gi0", false);
  emit_upd("i64v1", 2, "%i64l1", "%i64h1", "%i64gi1", false);
  out << "                  %i64vn = spirv.IAdd %i64vi, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %i64vn : i32\n"
      << "                  spirv.Branch ^i64vh\n"
      << "                ^i64ve:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %i64_tb = spirv.ShiftLeftLogical %i64_vc, %c1 : i32, i32\n"
      << "                %i64_tk = spirv.IAdd %i64_tb, %tid : i32\n"
      << "                %i64_tok = spirv.ULessThan %i64_tk, %seg_len : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %i64_tok, ^i64tg, ^i64td\n"
      << "                ^i64tg:\n"
      << "                  %i64tp = spirv.IAdd %seg_start, %i64_tk : i32\n"
      << "                  %i64tgi = spirv.IAdd %idx_bias, %i64_tk : i32\n"
      << "                  %i64tap = spirv.AccessChain %b2_v2i[%c0, %i64tp] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %i64tv = spirv.Load \"StorageBuffer\" %i64tap : vector<2xi32>\n"
      << "                  %i64tl = spirv.CompositeExtract %i64tv[0 : i32] : vector<2xi32>\n"
      << "                  %i64th = spirv.CompositeExtract %i64tv[1 : i32] : vector<2xi32>\n";
  emit_upd("i64t", 2, "%i64tl", "%i64th", "%i64tgi", false);
  out << "                  spirv.Branch ^i64td\n"
      << "                ^i64td:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^i64_d\n"
      << "              ^i64_s:\n"
      << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^i64sh\n"
      << "                ^i64sh:\n"
      << "                  %i64sk = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %i64sc = spirv.ULessThan %i64sk, %seg_len : i32\n"
      << "                  spirv.BranchConditional %i64sc, ^i64sb, ^i64se\n"
      << "                ^i64sb:\n"
      << "                  %i64sp = spirv.IAdd %seg_start, %i64sk : i32\n"
      << "                  %i64sgi = spirv.IAdd %idx_bias, %i64sk : i32\n"
      << "                  %i64sap = spirv.AccessChain %b2_v2i[%c0, %i64sp] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %i64sv = spirv.Load \"StorageBuffer\" %i64sap : vector<2xi32>\n"
      << "                  %i64sl = spirv.CompositeExtract %i64sv[0 : i32] : vector<2xi32>\n"
      << "                  %i64shv = spirv.CompositeExtract %i64sv[1 : i32] : vector<2xi32>\n";
  emit_upd("i64s", 2, "%i64sl", "%i64shv", "%i64sgi", false);
  out << "                  %i64sn = spirv.IAdd %i64sk, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %i64sn : i32\n"
      << "                  spirv.Branch ^i64sh\n"
      << "                ^i64se:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^i64_d\n"
      << "              ^i64_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s01_id\n"
      << "            ^s01_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s01_nfd\n"
      << "          ^s01_nfd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s01_dt_d\n"
      << "        ^s01_dt_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  emit_wg_reduce_and_store("s01", "%out_slot");
  out << "        spirv.Branch ^s01_done\n"
      << "      ^s01_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // sub_mode 2 (`multi_wg_reduce`, grid_x=1) & sub_mode 3 (`strided_inner`)
      // =======================================================================
      << "    ^sm23:\n"
      << "      %is_sm2 = spirv.IEqual %sub_mode, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_sm2, ^sm2, ^sm3\n"
      << "      ^sm2:\n"
      << "        %s2_ok = spirv.UGreaterThan %rows, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s2_ok, ^s2_go, ^s2_done\n"
      << "        ^s2_go:\n"
      << "          spirv.Store \"Function\" %v_blo, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bhi, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bi, %c_inv : i32\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s2h\n"
      << "          ^s2h:\n"
      << "            %s2t = spirv.Load \"Function\" %v_k : i32\n"
      << "            %s2c = spirv.ULessThan %s2t, %rows : i32\n"
      << "            spirv.BranchConditional %s2c, ^s2b, ^s2e\n"
      << "          ^s2b:\n"
      << "            spirv.Store \"Function\" %v_oi, %s2t : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %w_idx, ^s2li, ^s2lid\n"
      << "            ^s2li:\n"
      << "              %s2i2 = spirv.ShiftLeftLogical %s2t, %c1 : i32, i32\n"
      << "              %s2ip0 = spirv.Select %idx_i32, %s2t, %s2i2 : i1, i32\n"
      << "              %s2ip = spirv.AccessChain %b3_i32[%c0, %s2ip0] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s2iv = spirv.Load \"StorageBuffer\" %s2ip : i32\n"
      << "              spirv.Store \"Function\" %v_oi, %s2iv : i32\n"
      << "              spirv.Branch ^s2lid\n"
      << "            ^s2lid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2oi = spirv.Load \"Function\" %v_oi : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^s2f32, ^s2nf\n"
      << "            ^s2f32:\n";
  b215::emit_load_f32_dt(out, "s2f", 0, "%b2_f32", "%b2_i16", "%s2t", "%s2fv");
  emit_upd("s2f", 0, "%s2fv", "%c0", "%s2oi", false);
  out << "              spirv.Branch ^s2td\n"
      << "            ^s2nf:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_flt, ^s216, ^s2int\n"
      << "              ^s216:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_bf, ^s2bf, ^s2f16\n"
      << "                ^s2bf:\n";
  b215::emit_load_f32_dt(out, "s2b", 1, "%b2_f32", "%b2_i16", "%s2t", "%s2bv");
  emit_upd("s2b", 0, "%s2bv", "%c0", "%s2oi", false);
  out << "                  spirv.Branch ^s216d\n"
      << "                ^s2f16:\n";
  b215::emit_load_f32_dt(out, "s2h", 2, "%b2_f32", "%b2_i16", "%s2t", "%s2hv");
  emit_upd("s2h", 0, "%s2hv", "%c0", "%s2oi", false);
  out << "                  spirv.Branch ^s216d\n"
      << "                ^s216d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2nfd\n"
      << "              ^s2int:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_i32, ^s2i3, ^s2i6\n"
      << "                ^s2i3:\n"
      << "                  %s2p3 = spirv.AccessChain %b2_i32[%c0, %s2t] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s2v3 = spirv.Load \"StorageBuffer\" %s2p3 : i32\n";
  emit_upd("s2i3", 1, "%s2v3", "%c0", "%s2oi", false);
  out << "                  spirv.Branch ^s2id\n"
      << "                ^s2i6:\n"
      << "                  %s2p6 = spirv.AccessChain %b2_v2i[%c0, %s2t] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %s2v6 = spirv.Load \"StorageBuffer\" %s2p6 : vector<2xi32>\n"
      << "                  %s2l6 = spirv.CompositeExtract %s2v6[0 : i32] : vector<2xi32>\n"
      << "                  %s2h6 = spirv.CompositeExtract %s2v6[1 : i32] : vector<2xi32>\n";
  emit_upd("s2i6", 2, "%s2l6", "%s2h6", "%s2oi", false);
  out << "                  spirv.Branch ^s2id\n"
      << "                ^s2id:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2nfd\n"
      << "              ^s2nfd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2td\n"
      << "            ^s2td:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2tn = spirv.IAdd %s2t, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %s2tn : i32\n"
      << "            spirv.Branch ^s2h\n"
      << "          ^s2e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_wg_reduce_and_store("s2", "%c0");
  out << "          spirv.Branch ^s2_done\n"
      << "        ^s2_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sm23_d\n"
      // --- sub_mode 3 (`strided_inner`: [outer, cols, inner], coalesced across inner!) ---
      << "      ^sm3:\n"
      << "        %s3_in_ok = spirv.ULessThan %gidx, %rows : i32\n"
      << "        %s3_c_ok = spirv.UGreaterThan %cols, %c0 : i32\n"
      << "        %s3_go = spirv.LogicalAnd %s3_in_ok, %s3_c_ok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s3_go, ^s3_run, ^s3_done\n"
      << "        ^s3_run:\n"
      << "          %s3_inz = spirv.IEqual %p_in_rs, %c0 : i32\n"
      << "          %s3_in = spirv.Select %s3_inz, %c1, %p_in_rs : i1, i32\n";
  b215::emit_divmod_fast(out, "s3", "%gidx", "%s3_in", "%s3_o", "%s3_i");
  out << "          %s3_defos = spirv.IMul %cols, %s3_in : i32\n"
      << "          %s3_osnz = spirv.INotEqual %p_sos_ds, %c0 : i32\n"
      << "          %s3_os = spirv.Select %s3_osnz, %p_sos_ds, %s3_defos : i1, i32\n"
      << "          %s3_ob0 = spirv.IMul %s3_o, %s3_os : i32\n"
      << "          %s3_ob1 = spirv.IAdd %src_off, %s3_ob0 : i32\n"
      << "          %s3_base = spirv.IAdd %s3_ob1, %s3_i : i32\n"
      << "          spirv.Store \"Function\" %v_blo, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bhi, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_bi, %c_inv : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^s3_f32, ^s3_nf\n";
  auto emit_s3_loop = [&](const std::string& st, int dt_code) {
    out << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^" << st << "h\n"
        << "            ^" << st << "h:\n"
        << "              %" << st << "k = spirv.Load \"Function\" %v_k : i32\n"
        << "              %" << st << "c = spirv.ULessThan %" << st << "k, %cols : i32\n"
        << "              spirv.BranchConditional %" << st << "c, ^" << st << "b, ^" << st << "e\n"
        << "            ^" << st << "b:\n"
        << "              %" << st << "ki = spirv.IMul %" << st << "k, %s3_in : i32\n"
        << "              %" << st << "p = spirv.IAdd %s3_base, %" << st << "ki : i32\n";
    if (dt_code <= 2) {
      b215::emit_load_f32_dt(out, st, dt_code, "%b2_f32", "%b2_i16", "%" + st + "p", "%" + st + "v");
      emit_upd(st, 0, "%" + st + "v", "%c0", "%" + st + "k", false);
    } else if (dt_code == 3) {
      out << "              %" << st << "ap = spirv.AccessChain %b2_i32[%c0, %" << st << "p] : "
          << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "              %" << st << "v = spirv.Load \"StorageBuffer\" %" << st << "ap : i32\n";
      emit_upd(st, 1, "%" + st + "v", "%c0", "%" + st + "k", false);
    } else {
      out << "              %" << st << "ap = spirv.AccessChain %b2_v2i[%c0, %" << st << "p] : "
          << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              %" << st << "v = spirv.Load \"StorageBuffer\" %" << st
          << "ap : vector<2xi32>\n"
          << "              %" << st << "l = spirv.CompositeExtract %" << st
          << "v[0 : i32] : vector<2xi32>\n"
          << "              %" << st << "h = spirv.CompositeExtract %" << st
          << "v[1 : i32] : vector<2xi32>\n";
      emit_upd(st, 2, "%" + st + "l", "%" + st + "h", "%" + st + "k", false);
    }
    out << "              %" << st << "kn = spirv.IAdd %" << st << "k, %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %" << st << "kn : i32\n"
        << "              spirv.Branch ^" << st << "h\n"
        << "            ^" << st << "e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "          ^s3_f32:\n";
  emit_s3_loop("s3f", 0);
  out << "            spirv.Branch ^s3_dtd\n"
      << "          ^s3_nf:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_flt, ^s3_16, ^s3_int\n"
      << "            ^s3_16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_bf, ^s3_bf, ^s3_f16\n"
      << "              ^s3_bf:\n";
  emit_s3_loop("s3b", 1);
  out << "                spirv.Branch ^s3_16d\n"
      << "              ^s3_f16:\n";
  emit_s3_loop("s3h", 2);
  out << "                spirv.Branch ^s3_16d\n"
      << "              ^s3_16d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s3_nfd\n"
      << "            ^s3_int:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_i32, ^s3_i3, ^s3_i6\n"
      << "              ^s3_i3:\n";
  emit_s3_loop("s3i3", 3);
  out << "                spirv.Branch ^s3_id\n"
      << "              ^s3_i6:\n";
  emit_s3_loop("s3i6", 4);
  out << "                spirv.Branch ^s3_id\n"
      << "              ^s3_id:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s3_nfd\n"
      << "            ^s3_nfd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_dtd\n"
      << "          ^s3_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_write_out("s3_wo", "%gidx");
  out << "          spirv.Branch ^s3_done\n"
      << "        ^s3_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sm23_d\n"
      << "      ^sm23_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shVal, @shValHi, @shIdx, "
      << "@arg0_f32, @arg0, @arg0_i32, @arg0_v2i, @arg1, @arg1_v2i, "
      << "@arg2_f32, @arg2, @arg2_i32, @arg2_v2i, @arg2_v4f, @arg2_v4i, @arg3";
  for (std::size_t i = 4U; i < 11U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #209: `metaflux_general_strided_copy_v2`
//   16 params = 2 SSBO (arg0 W dst, arg1 R src) + 14 PushConstant (56 B),
//   4,224 B LDS (`32x33` bank-conflict-free 128B-coalesced transpose tile!),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b215_strided_copy_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgTile = "!spirv.ptr<!spirv.array<1056 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shTile : " << wgTile << "\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2 bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2 bind(0, 1) {non_writable} : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) {non_writable} : " << b215::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rem = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_soff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_doff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_quad = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c17 = spirv.Constant 17 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c33 = spirv.Constant 33 : i32\n"
      << "    %c132 = spirv.Constant 132 : i32\n"
      << "    %c272 = spirv.Constant 272 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wgz = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wgx, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %shTile = spirv.mlir.addressof @shTile : " << wgTile << "\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b215::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b215::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b215::kSbI32Arr << "\n"
      << "    %b0_v2 = spirv.mlir.addressof @arg0_v2 : " << b215::kSbV2I32 << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << b215::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b215::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b215::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b215::kSbI32Arr << "\n"
      << "    %b1_v2 = spirv.mlir.addressof @arg1_v2 : " << b215::kSbV2I32 << "\n"
      << "    %b1_v4 = spirv.mlir.addressof @arg1_v4 : " << b215::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 16U; ++i) {
    out << "    %p" << i << " = spirv.mlir.addressof @arg" << i << " : " << b215::kSbI32 << "\n"
        << "    %p" << i << "_0 = spirv.AccessChain %p" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %p" << i << "_0 : i32\n";
  }

  out << "    %eb = spirv.BitwiseAnd %a3, %c3 : i32\n"
      << "    %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "    %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "    %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "    %fm_sh = spirv.ShiftRightLogical %a3, %c2 : i32, i32\n"
      << "    %fm = spirv.BitwiseAnd %fm_sh, %c3 : i32\n"
      << "    %is_fm2 = spirv.IEqual %fm, %c2 : i32\n"
      << "    %is_fm1 = spirv.IEqual %fm, %c1 : i32\n"
      << "    %v8_sh = spirv.ShiftRightLogical %a3, %c4 : i32, i32\n"
      << "    %v8_b = spirv.BitwiseAnd %v8_sh, %c1 : i32\n"
      << "    %vec8 = spirv.INotEqual %v8_b, %c0 : i32\n"
      << "    %cd_sh = spirv.ShiftRightLogical %a3, %c5 : i32, i32\n"
      << "    %cd_b = spirv.BitwiseAnd %cd_sh, %c1 : i32\n"
      << "    %contig_dst = spirv.INotEqual %cd_b, %c0 : i32\n";

  // Helper: single-element raw copy by eb_code (0=1B, 1=2B, 2=4B, 3=8B).
  auto emit_raw_copy_eb = [&](const std::string& t, const std::string& dp, const std::string& sp) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %eb2, ^cp4_" << t << ", ^cpn4_" << t << "\n"
        << "            ^cp4_" << t << ":\n"
        << "              %sp4_" << t << " = spirv.AccessChain %b1_i32[%c0, " << sp
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %dp4_" << t << " = spirv.AccessChain %b0_i32[%c0, " << dp
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %v4_" << t << " = spirv.Load \"StorageBuffer\" %sp4_" << t << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %dp4_" << t << ", %v4_" << t << " : i32\n"
        << "              spirv.Branch ^cpd_" << t << "\n"
        << "            ^cpn4_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb1, ^cp2_" << t << ", ^cp18_" << t << "\n"
        << "              ^cp2_" << t << ":\n"
        << "                %sp2_" << t << " = spirv.AccessChain %b1_i16[%c0, " << sp
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %dp2_" << t << " = spirv.AccessChain %b0_i16[%c0, " << dp
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %v2_" << t << " = spirv.Load \"StorageBuffer\" %sp2_" << t << " : i16\n"
        << "                spirv.Store \"StorageBuffer\" %dp2_" << t << ", %v2_" << t << " : i16\n"
        << "                spirv.Branch ^cp18d_" << t << "\n"
        << "              ^cp18_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb0, ^cp1_" << t << ", ^cp8_" << t << "\n"
        << "                ^cp1_" << t << ":\n"
        << "                  %sp1_" << t << " = spirv.AccessChain %b1_i8[%c0, " << sp
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %dp1_" << t << " = spirv.AccessChain %b0_i8[%c0, " << dp
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %v1_" << t << " = spirv.Load \"StorageBuffer\" %sp1_" << t << " : i8\n"
        << "                  spirv.Store \"StorageBuffer\" %dp1_" << t << ", %v1_" << t << " : i8\n"
        << "                  spirv.Branch ^cp18dd_" << t << "\n"
        << "                ^cp8_" << t << ":\n"
        << "                  %sp8_" << t << " = spirv.AccessChain %b1_v2[%c0, " << sp
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %dp8_" << t << " = spirv.AccessChain %b0_v2[%c0, " << dp
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %v8_" << t << " = spirv.Load \"StorageBuffer\" %sp8_" << t
        << " : vector<2xi32>\n"
        << "                  spirv.Store \"StorageBuffer\" %dp8_" << t << ", %v8_" << t
        << " : vector<2xi32>\n"
        << "                  spirv.Branch ^cp18dd_" << t << "\n"
        << "                ^cp18dd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^cp18d_" << t << "\n"
        << "              ^cp18d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^cpd_" << t << "\n"
        << "            ^cpd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_fm2, ^fm2_lds, ^fm01\n"
      // =======================================================================
      // fast_mode 2: Bank-conflict-free 32x32 128B-coalesced LDS 2D/3D transpose!
      //   grid = (ceil(W/32), ceil(H/32), B), 128 threads:
      //   1B/2B/4B: 32 cols x 4 rows x 8 (full Wave32 128B/64B cache lines + 8x MLP!)
      //   8B: 4 x 16x16 quadrants (16 x 8B = 128B full cache line!) reusing @shTile!
      // =======================================================================
      << "    ^fm2_lds:\n"
      << "      %t2_ok = spirv.ULessThan %wgz, %a6 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %t2_ok, ^t2_go, ^t2_done\n"
      << "      ^t2_go:\n"
      << "        %t2_srsz = spirv.IEqual %a7, %c0 : i32\n"
      << "        %t2_srs = spirv.Select %t2_srsz, %a5, %a7 : i1, i32\n"
      << "        %t2_drsz = spirv.IEqual %a8, %c0 : i32\n"
      << "        %t2_drs = spirv.Select %t2_drsz, %a4, %a8 : i1, i32\n"
      << "        %t2_sbsd = spirv.IMul %a4, %t2_srs : i32\n"
      << "        %t2_sbsz = spirv.IEqual %a9, %c0 : i32\n"
      << "        %t2_sbs = spirv.Select %t2_sbsz, %t2_sbsd, %a9 : i1, i32\n"
      << "        %t2_dbsd = spirv.IMul %a5, %t2_drs : i32\n"
      << "        %t2_dbsz = spirv.IEqual %a10, %c0 : i32\n"
      << "        %t2_dbs = spirv.Select %t2_dbsz, %t2_dbsd, %a10 : i1, i32\n"
      << "        %t2_bs0 = spirv.IMul %wgz, %t2_sbs : i32\n"
      << "        %t2_sbase = spirv.IAdd %a12, %t2_bs0 : i32\n"
      << "        %t2_bd0 = spirv.IMul %wgz, %t2_dbs : i32\n"
      << "        %t2_dbase = spirv.IAdd %a11, %t2_bd0 : i32\n"
      << "        %t2_tx = spirv.ShiftLeftLogical %wgx, %c5 : i32, i32\n"
      << "        %t2_ty = spirv.ShiftLeftLogical %wgy, %c5 : i32, i32\n"
      << "        %t2_xe = spirv.IAdd %t2_tx, %c32 : i32\n"
      << "        %t2_ye = spirv.IAdd %t2_ty, %c32 : i32\n"
      << "        %t2_xf = spirv.ULessThanEqual %t2_xe, %a5 : i32\n"
      << "        %t2_yf = spirv.ULessThanEqual %t2_ye, %a4 : i32\n"
      << "        %t2_full = spirv.LogicalAnd %t2_xf, %t2_yf : i1\n"
      << "        %tx32 = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "        %ty4 = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "        %t2_ic = spirv.IAdd %t2_tx, %tx32 : i32\n"
      << "        %t2_oc = spirv.IAdd %t2_ty, %tx32 : i32\n"
      << "        %t2_ic_ok = spirv.ULessThan %t2_ic, %a5 : i32\n"
      << "        %t2_oc_ok = spirv.ULessThan %t2_oc, %a4 : i32\n"
      << "        %t2_srs4 = spirv.ShiftLeftLogical %t2_srs, %c2 : i32, i32\n"
      << "        %t2_drs4 = spirv.ShiftLeftLogical %t2_drs, %c2 : i32, i32\n"
      << "        %t2_wsh0a = spirv.IMul %ty4, %c33 : i32\n"
      << "        %t2_wsh0 = spirv.IAdd %t2_wsh0a, %tx32 : i32\n"
      << "        %t2_rsh0a = spirv.IMul %tx32, %c33 : i32\n"
      << "        %t2_rsh0 = spirv.IAdd %t2_rsh0a, %ty4 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %eb2, ^t2_eb4, ^t2_ebn4\n";

  // Helper: 32x32 LDS transpose for 4B (ebc=2) or 2B (ebc=1) with unrolled 8-in-flight VMEM interior!
  auto emit_t2_32x32 = [&](const std::string& t, int ebc) {
    const char* sb_ty = (ebc == 2) ? b215::kSbI32Arr : ((ebc == 1) ? b215::kSbI16 : b215::kSbI8);
    const char* val_ty = (ebc == 2) ? "i32" : ((ebc == 1) ? "i16" : "i8");
    const char* b1v = (ebc == 2) ? "%b1_i32" : ((ebc == 1) ? "%b1_i16" : "%b1_i8");
    const char* b0v = (ebc == 2) ? "%b0_i32" : ((ebc == 1) ? "%b0_i16" : "%b0_i8");
    if (ebc == 2 || ebc == 1) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %t2_full, ^tf_" << t << ", ^tg_" << t << "\n"
          << "          ^tf_" << t << ":\n"
          << "            %sr0_" << t << " = spirv.IAdd %t2_ty, %ty4 : i32\n"
          << "            %sm0_" << t << " = spirv.IMul %sr0_" << t << ", %t2_srs : i32\n"
          << "            %sb0_" << t << " = spirv.IAdd %t2_sbase, %sm0_" << t << " : i32\n"
          << "            %si0_" << t << " = spirv.IAdd %sb0_" << t << ", %t2_ic : i32\n";
      for (int s = 0; s < 8; ++s) {
        if (s > 0) {
          out << "            %si" << s << "_" << t << " = spirv.IAdd %si" << (s - 1) << "_" << t
              << ", %t2_srs4 : i32\n";
        }
        out << "            %sp" << s << "_" << t << " = spirv.AccessChain " << b1v << "[%c0, %si"
            << s << "_" << t << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty
            << ", StorageBuffer>\n"
            << "            %sv" << s << "_" << t << " = spirv.Load \"StorageBuffer\" %sp" << s
            << "_" << t << " : " << val_ty << "\n";
      }
      for (int s = 0; s < 8; ++s) {
        const std::string wi = (s == 0) ? "%t2_wsh0" : ("%ws" + std::to_string(s) + "_" + t);
        if (s > 0) {
          const std::string prev =
              (s == 1) ? "%t2_wsh0" : ("%ws" + std::to_string(s - 1) + "_" + t);
          out << "            " << wi << " = spirv.IAdd " << prev << ", %c132 : i32\n";
        }
        std::string wval = "%sv" + std::to_string(s) + "_" + t;
        if (ebc == 1) {
          out << "            %su" << s << "_" << t << " = spirv.UConvert " << wval
              << " : i16 to i32\n";
          wval = "%su" + std::to_string(s) + "_" + t;
        }
        out << "            %wl" << s << "_" << t << " = spirv.AccessChain %shTile[" << wi
            << "] : " << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
            << "            spirv.Store \"Workgroup\" %wl" << s << "_" << t << ", " << wval
            << " : i32\n";
      }
      out << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "            %dr0_" << t << " = spirv.IAdd %t2_tx, %ty4 : i32\n"
          << "            %dm0_" << t << " = spirv.IMul %dr0_" << t << ", %t2_drs : i32\n"
          << "            %db0_" << t << " = spirv.IAdd %t2_dbase, %dm0_" << t << " : i32\n"
          << "            %di0_" << t << " = spirv.IAdd %db0_" << t << ", %t2_oc : i32\n";
      for (int s = 0; s < 8; ++s) {
        const std::string ri = (s == 0) ? "%t2_rsh0" : ("%rs" + std::to_string(s) + "_" + t);
        if (s > 0) {
          const std::string prev =
              (s == 1) ? "%t2_rsh0" : ("%rs" + std::to_string(s - 1) + "_" + t);
          out << "            " << ri << " = spirv.IAdd " << prev << ", %c4 : i32\n";
        }
        out << "            %rl" << s << "_" << t << " = spirv.AccessChain %shTile[" << ri
            << "] : " << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
            << "            %rv" << s << "_" << t << " = spirv.Load \"Workgroup\" %rl" << s << "_"
            << t << " : i32\n";
      }
      for (int s = 0; s < 8; ++s) {
        if (s > 0) {
          out << "            %di" << s << "_" << t << " = spirv.IAdd %di" << (s - 1) << "_" << t
              << ", %t2_drs4 : i32\n";
        }
        std::string oval = "%rv" + std::to_string(s) + "_" + t;
        if (ebc == 1) {
          out << "            %ro" << s << "_" << t << " = spirv.UConvert " << oval
              << " : i32 to i16\n";
          oval = "%ro" + std::to_string(s) + "_" + t;
        }
        out << "            %dp" << s << "_" << t << " = spirv.AccessChain " << b0v << "[%c0, %di"
            << s << "_" << t << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty
            << ", StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp" << s << "_" << t << ", " << oval
            << " : " << val_ty << "\n";
      }
      out << "            spirv.Branch ^tfd_" << t << "\n"
          << "          ^tg_" << t << ":\n";
    }
    out << "            spirv.Store \"Function\" %v_s, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^glh_" << t << "\n"
        << "            ^glh_" << t << ":\n"
        << "              %gls_" << t << " = spirv.Load \"Function\" %v_s : i32\n"
        << "              %glc_" << t << " = spirv.ULessThan %gls_" << t << ", %c8 : i32\n"
        << "              spirv.BranchConditional %glc_" << t << ", ^glb_" << t << ", ^gle_" << t
        << "\n"
        << "            ^glb_" << t << ":\n"
        << "              %gl4_" << t << " = spirv.ShiftLeftLogical %gls_" << t << ", %c2 : i32, i32\n"
        << "              %gly_" << t << " = spirv.IAdd %ty4, %gl4_" << t << " : i32\n"
        << "              %glr_" << t << " = spirv.IAdd %t2_ty, %gly_" << t << " : i32\n"
        << "              %glrk_" << t << " = spirv.ULessThan %glr_" << t << ", %a4 : i32\n"
        << "              %glok_" << t << " = spirv.LogicalAnd %t2_ic_ok, %glrk_" << t << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %glok_" << t << ", ^glg_" << t << ", ^gld_" << t
        << "\n"
        << "              ^glg_" << t << ":\n"
        << "                %glm_" << t << " = spirv.IMul %glr_" << t << ", %t2_srs : i32\n"
        << "                %glb_" << t << " = spirv.IAdd %t2_sbase, %glm_" << t << " : i32\n"
        << "                %gli_" << t << " = spirv.IAdd %glb_" << t << ", %t2_ic : i32\n"
        << "                %glp_" << t << " = spirv.AccessChain " << b1v << "[%c0, %gli_" << t
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                %glv_" << t << " = spirv.Load \"StorageBuffer\" %glp_" << t << " : "
        << val_ty << "\n";
    std::string gl_w = "%glv_" + t;
    if (ebc != 2) {
      out << "                %glu_" << t << " = spirv.UConvert %glv_" << t << " : " << val_ty
          << " to i32\n";
      gl_w = "%glu_" + t;
    }
    out << "                %glwa_" << t << " = spirv.IMul %gly_" << t << ", %c33 : i32\n"
        << "                %glwi_" << t << " = spirv.IAdd %glwa_" << t << ", %tx32 : i32\n"
        << "                %glwp_" << t << " = spirv.AccessChain %shTile[%glwi_" << t << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %glwp_" << t << ", " << gl_w << " : i32\n"
        << "                spirv.Branch ^gld_" << t << "\n"
        << "              ^gld_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %glsn_" << t << " = spirv.IAdd %gls_" << t << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_s, %glsn_" << t << " : i32\n"
        << "              spirv.Branch ^glh_" << t << "\n"
        << "            ^gle_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "            spirv.Store \"Function\" %v_s, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^gsh_" << t << "\n"
        << "            ^gsh_" << t << ":\n"
        << "              %gss_" << t << " = spirv.Load \"Function\" %v_s : i32\n"
        << "              %gsc_" << t << " = spirv.ULessThan %gss_" << t << ", %c8 : i32\n"
        << "              spirv.BranchConditional %gsc_" << t << ", ^gsb_" << t << ", ^gse_" << t
        << "\n"
        << "            ^gsb_" << t << ":\n"
        << "              %gs4_" << t << " = spirv.ShiftLeftLogical %gss_" << t << ", %c2 : i32, i32\n"
        << "              %gsy_" << t << " = spirv.IAdd %ty4, %gs4_" << t << " : i32\n"
        << "              %gsr_" << t << " = spirv.IAdd %t2_tx, %gsy_" << t << " : i32\n"
        << "              %gsrk_" << t << " = spirv.ULessThan %gsr_" << t << ", %a5 : i32\n"
        << "              %gsok_" << t << " = spirv.LogicalAnd %t2_oc_ok, %gsrk_" << t << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %gsok_" << t << ", ^gsg_" << t << ", ^gsd_" << t
        << "\n"
        << "              ^gsg_" << t << ":\n"
        << "                %gsm_" << t << " = spirv.IMul %gsr_" << t << ", %t2_drs : i32\n"
        << "                %gsb_" << t << " = spirv.IAdd %t2_dbase, %gsm_" << t << " : i32\n"
        << "                %gsi_" << t << " = spirv.IAdd %gsb_" << t << ", %t2_oc : i32\n"
        << "                %gsri_" << t << " = spirv.IAdd %t2_rsh0a, %gsy_" << t << " : i32\n"
        << "                %gsrp_" << t << " = spirv.AccessChain %shTile[%gsri_" << t << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                %gsv_" << t << " = spirv.Load \"Workgroup\" %gsrp_" << t << " : i32\n";
    std::string gs_o = "%gsv_" + t;
    if (ebc != 2) {
      out << "                %gso_" << t << " = spirv.UConvert %gsv_" << t << " : i32 to "
          << val_ty << "\n";
      gs_o = "%gso_" + t;
    }
    out << "                %gsp_" << t << " = spirv.AccessChain " << b0v << "[%c0, %gsi_" << t
        << "] : " << sb_ty << ", i32, i32 -> !spirv.ptr<" << val_ty << ", StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %gsp_" << t << ", " << gs_o << " : "
        << val_ty << "\n"
        << "                spirv.Branch ^gsd_" << t << "\n"
        << "              ^gsd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %gssn_" << t << " = spirv.IAdd %gss_" << t << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_s, %gssn_" << t << " : i32\n"
        << "              spirv.Branch ^gsh_" << t << "\n"
        << "            ^gse_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    if (ebc == 2 || ebc == 1) {
      out << "            spirv.Branch ^tfd_" << t << "\n"
          << "          ^tfd_" << t << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    }
  };

  out << "        ^t2_eb4:\n";
  emit_t2_32x32("e4", 2);
  out << "          spirv.Branch ^t2_ebd\n"
      << "        ^t2_ebn4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb1, ^t2_eb2, ^t2_eb18\n"
      << "          ^t2_eb2:\n";
  emit_t2_32x32("e2", 1);
  out << "            spirv.Branch ^t2_eb18d\n"
      << "          ^t2_eb18:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^t2_eb1, ^t2_eb8\n"
      << "            ^t2_eb1:\n";
  emit_t2_32x32("e1", 0);
  out << "              spirv.Branch ^t2_eb18dd\n"
      << "            ^t2_eb8:\n"
      << "              %lx8 = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "              %ly8_0 = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "              %ly8_1 = spirv.IAdd %ly8_0, %c8 : i32\n"
      << "              %w8a = spirv.IMul %ly8_0, %c17 : i32\n"
      << "              %w8_0 = spirv.IAdd %w8a, %lx8 : i32\n"
      << "              %w8b = spirv.IMul %ly8_1, %c17 : i32\n"
      << "              %w8_1 = spirv.IAdd %w8b, %lx8 : i32\n"
      << "              %w8h_0 = spirv.IAdd %w8_0, %c272 : i32\n"
      << "              %w8h_1 = spirv.IAdd %w8_1, %c272 : i32\n"
      << "              %r8a = spirv.IMul %lx8, %c17 : i32\n"
      << "              %r8_0 = spirv.IAdd %r8a, %ly8_0 : i32\n"
      << "              %r8_1 = spirv.IAdd %r8a, %ly8_1 : i32\n"
      << "              %r8h_0 = spirv.IAdd %r8_0, %c272 : i32\n"
      << "              %r8h_1 = spirv.IAdd %r8_1, %c272 : i32\n"
      << "              spirv.Store \"Function\" %v_quad, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^q8h\n"
      << "              ^q8h:\n"
      << "                %qq = spirv.Load \"Function\" %v_quad : i32\n"
      << "                %qc = spirv.ULessThan %qq, %c4 : i32\n"
      << "                spirv.BranchConditional %qc, ^q8b, ^q8e\n"
      << "              ^q8b:\n"
      << "                %qb0 = spirv.BitwiseAnd %qq, %c1 : i32\n"
      << "                %qb1 = spirv.BitwiseAnd %qq, %c2 : i32\n"
      << "                %qx = spirv.ShiftLeftLogical %qb0, %c4 : i32, i32\n"
      << "                %qy = spirv.ShiftLeftLogical %qb1, %c3 : i32, i32\n"
      << "                %qtx = spirv.IAdd %t2_tx, %qx : i32\n"
      << "                %qty = spirv.IAdd %t2_ty, %qy : i32\n"
      << "                %qic = spirv.IAdd %qtx, %lx8 : i32\n"
      << "                %qir0 = spirv.IAdd %qty, %ly8_0 : i32\n"
      << "                %qir1 = spirv.IAdd %qty, %ly8_1 : i32\n"
      << "                %qic_ok = spirv.ULessThan %qic, %a5 : i32\n"
      << "                %qir0_ok = spirv.ULessThan %qir0, %a4 : i32\n"
      << "                %qir1_ok = spirv.ULessThan %qir1, %a4 : i32\n"
      << "                %qld0 = spirv.LogicalAnd %qic_ok, %qir0_ok : i1\n"
      << "                %qld1 = spirv.LogicalAnd %qic_ok, %qir1_ok : i1\n";
  for (int h = 0; h < 2; ++h) {
    const std::string hs = std::to_string(h);
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %qld" << hs << ", ^qlg" << hs << ", ^qld"
        << hs << "\n"
        << "                ^qlg" << hs << ":\n"
        << "                  %qlm" << hs << " = spirv.IMul %qir" << hs << ", %t2_srs : i32\n"
        << "                  %qlb" << hs << " = spirv.IAdd %t2_sbase, %qlm" << hs << " : i32\n"
        << "                  %qli" << hs << " = spirv.IAdd %qlb" << hs << ", %qic : i32\n"
        << "                  %qlp" << hs << " = spirv.AccessChain %b1_v2[%c0, %qli" << hs
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %qlv" << hs << " = spirv.Load \"StorageBuffer\" %qlp" << hs
        << " : vector<2xi32>\n"
        << "                  %qvl" << hs << " = spirv.CompositeExtract %qlv" << hs
        << "[0 : i32] : vector<2xi32>\n"
        << "                  %qvh" << hs << " = spirv.CompositeExtract %qlv" << hs
        << "[1 : i32] : vector<2xi32>\n"
        << "                  %qpl" << hs << " = spirv.AccessChain %shTile[%w8_" << hs << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                  %qph" << hs << " = spirv.AccessChain %shTile[%w8h_" << hs << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                  spirv.Store \"Workgroup\" %qpl" << hs << ", %qvl" << hs << " : i32\n"
        << "                  spirv.Store \"Workgroup\" %qph" << hs << ", %qvh" << hs << " : i32\n"
        << "                  spirv.Branch ^qld" << hs << "\n"
        << "                ^qld" << hs << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  }
  out << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "                %qoc = spirv.IAdd %qty, %lx8 : i32\n"
      << "                %qor0 = spirv.IAdd %qtx, %ly8_0 : i32\n"
      << "                %qor1 = spirv.IAdd %qtx, %ly8_1 : i32\n"
      << "                %qoc_ok = spirv.ULessThan %qoc, %a4 : i32\n"
      << "                %qor0_ok = spirv.ULessThan %qor0, %a5 : i32\n"
      << "                %qor1_ok = spirv.ULessThan %qor1, %a5 : i32\n"
      << "                %qst0 = spirv.LogicalAnd %qoc_ok, %qor0_ok : i1\n"
      << "                %qst1 = spirv.LogicalAnd %qoc_ok, %qor1_ok : i1\n";
  for (int h = 0; h < 2; ++h) {
    const std::string hs = std::to_string(h);
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %qst" << hs << ", ^qsg" << hs << ", ^qsd"
        << hs << "\n"
        << "                ^qsg" << hs << ":\n"
        << "                  %qsm" << hs << " = spirv.IMul %qor" << hs << ", %t2_drs : i32\n"
        << "                  %qsb" << hs << " = spirv.IAdd %t2_dbase, %qsm" << hs << " : i32\n"
        << "                  %qsi" << hs << " = spirv.IAdd %qsb" << hs << ", %qoc : i32\n"
        << "                  %qrl" << hs << " = spirv.AccessChain %shTile[%r8_" << hs << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                  %qrh" << hs << " = spirv.AccessChain %shTile[%r8h_" << hs << "] : "
        << wgTile << ", i32 -> " << b215::kPWgI32 << "\n"
        << "                  %qol" << hs << " = spirv.Load \"Workgroup\" %qrl" << hs << " : i32\n"
        << "                  %qoh" << hs << " = spirv.Load \"Workgroup\" %qrh" << hs << " : i32\n"
        << "                  %qov" << hs << " = spirv.CompositeConstruct %qol" << hs << ", %qoh"
        << hs << " : (i32, i32) -> vector<2xi32>\n"
        << "                  %qsp" << hs << " = spirv.AccessChain %b0_v2[%c0, %qsi" << hs
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %qsp" << hs << ", %qov" << hs
        << " : vector<2xi32>\n"
        << "                  spirv.Branch ^qsd" << hs << "\n"
        << "                ^qsd" << hs << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  }
  out << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "                %qqn = spirv.IAdd %qq, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_quad, %qqn : i32\n"
      << "                spirv.Branch ^q8h\n"
      << "              ^q8e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^t2_eb18dd\n"
      << "            ^t2_eb18dd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^t2_eb18d\n"
      << "          ^t2_eb18d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^t2_ebd\n"
      << "        ^t2_ebd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^t2_done\n"
      << "      ^t2_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // fast_mode 0 & 1 (grid_x = ceil(total_items / 128))
      // =======================================================================
      << "    ^fm01:\n"
      << "      %in_b = spirv.ULessThan %gidx, %a2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_b, ^f01_go, ^f01_done\n"
      << "      ^f01_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_fm1, ^fm1_vec, ^fm0_gen\n"
      // --- fast_mode 1: 16B v4i / 8B v2i inner-contiguous 1D/2D/3D row copy ---
      << "        ^fm1_vec:\n"
      << "          %f1_z = spirv.IEqual %a4, %c0 : i32\n"
      << "          %f1_eq = spirv.IEqual %a4, %a2 : i32\n"
      << "          %f1_flat = spirv.LogicalOr %f1_z, %f1_eq : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %f1_flat, ^f1_1d, ^f1_nd\n"
      << "          ^f1_1d:\n"
      << "            %f1_d1 = spirv.IAdd %a10, %gidx : i32\n"
      << "            %f1_s1 = spirv.IAdd %a11, %gidx : i32\n"
      << "            spirv.Store \"Function\" %v_doff, %f1_d1 : i32\n"
      << "            spirv.Store \"Function\" %v_soff, %f1_s1 : i32\n"
      << "            spirv.Branch ^f1_offd\n"
      << "          ^f1_nd:\n";
  b215::emit_divmod_fast(out, "f1r", "%gidx", "%a4", "%f1_row", "%f1_col");
  out << "            %f1_drsz = spirv.IEqual %a5, %c0 : i32\n"
      << "            %f1_drs = spirv.Select %f1_drsz, %a4, %a5 : i1, i32\n"
      << "            %f1_srsz = spirv.IEqual %a6, %c0 : i32\n"
      << "            %f1_srs = spirv.Select %f1_srsz, %a4, %a6 : i1, i32\n"
      << "            %f1_has3 = spirv.UGreaterThan %a7, %c1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %f1_has3, ^f1_3d, ^f1_2d\n"
      << "            ^f1_3d:\n";
  b215::emit_divmod_fast(out, "f1b", "%f1_row", "%a7", "%f1_o2", "%f1_o1");
  out << "              %f1_d3a = spirv.IMul %f1_o2, %a8 : i32\n"
      << "              %f1_d3b = spirv.IMul %f1_o1, %f1_drs : i32\n"
      << "              %f1_d3c = spirv.IAdd %f1_d3a, %f1_d3b : i32\n"
      << "              %f1_d3d = spirv.IAdd %f1_d3c, %f1_col : i32\n"
      << "              %f1_d3 = spirv.IAdd %a10, %f1_d3d : i32\n"
      << "              %f1_s3a = spirv.IMul %f1_o2, %a9 : i32\n"
      << "              %f1_s3b = spirv.IMul %f1_o1, %f1_srs : i32\n"
      << "              %f1_s3c = spirv.IAdd %f1_s3a, %f1_s3b : i32\n"
      << "              %f1_s3d = spirv.IAdd %f1_s3c, %f1_col : i32\n"
      << "              %f1_s3 = spirv.IAdd %a11, %f1_s3d : i32\n"
      << "              spirv.Store \"Function\" %v_doff, %f1_d3 : i32\n"
      << "              spirv.Store \"Function\" %v_soff, %f1_s3 : i32\n"
      << "              spirv.Branch ^f1_23d\n"
      << "            ^f1_2d:\n"
      << "              %f1_d2a = spirv.IMul %f1_row, %f1_drs : i32\n"
      << "              %f1_d2b = spirv.IAdd %f1_d2a, %f1_col : i32\n"
      << "              %f1_d2 = spirv.IAdd %a10, %f1_d2b : i32\n"
      << "              %f1_s2a = spirv.IMul %f1_row, %f1_srs : i32\n"
      << "              %f1_s2b = spirv.IAdd %f1_s2a, %f1_col : i32\n"
      << "              %f1_s2 = spirv.IAdd %a11, %f1_s2b : i32\n"
      << "              spirv.Store \"Function\" %v_doff, %f1_d2 : i32\n"
      << "              spirv.Store \"Function\" %v_soff, %f1_s2 : i32\n"
      << "              spirv.Branch ^f1_23d\n"
      << "            ^f1_23d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f1_offd\n"
      << "          ^f1_offd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %f1_do = spirv.Load \"Function\" %v_doff : i32\n"
      << "          %f1_so = spirv.Load \"Function\" %v_soff : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vec8, ^f1_v8, ^f1_v16\n"
      << "          ^f1_v8:\n"
      << "            %f1_sp8 = spirv.AccessChain %b1_v2[%c0, %f1_so] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %f1_dp8 = spirv.AccessChain %b0_v2[%c0, %f1_do] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            %f1_vv8 = spirv.Load \"StorageBuffer\" %f1_sp8 : vector<2xi32>\n"
      << "            spirv.Store \"StorageBuffer\" %f1_dp8, %f1_vv8 : vector<2xi32>\n"
      << "            spirv.Branch ^f1_vd\n"
      << "          ^f1_v16:\n"
      << "            %f1_sp16 = spirv.AccessChain %b1_v4[%c0, %f1_so] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %f1_dp16 = spirv.AccessChain %b0_v4[%c0, %f1_do] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %f1_vv16 = spirv.Load \"StorageBuffer\" %f1_sp16 : vector<4xi32>\n"
      << "            spirv.Store \"StorageBuffer\" %f1_dp16, %f1_vv16 : vector<4xi32>\n"
      << "            spirv.Branch ^f1_vd\n"
      << "          ^f1_vd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f01_md\n"
      // --- fast_mode 0: General 4D (contig_dst=1) or 3D (contig_dst=0) zero-div copy ---
      << "        ^fm0_gen:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %contig_dst, ^fm0_4d, ^fm0_3d\n"
      << "          ^fm0_4d:\n"
      << "            spirv.Store \"Function\" %v_rem, %gidx : i32\n"
      << "            spirv.Store \"Function\" %v_soff, %a13 : i32\n";
  // Decompose 4D dims: arg4=s0, arg5=s1, arg6=s2, arg7=s3; strides arg8..11.
  for (int d = 0; d < 3; ++d) {
    const std::string ds = std::to_string(d);
    const std::string s_arg = "%a" + std::to_string(4 + d);
    const std::string st_arg = "%a" + std::to_string(8 + d);
    out << "            %c4_g" << ds << " = spirv.UGreaterThan " << s_arg << ", %c1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %c4_g" << ds << ", ^c4g_" << ds << ", ^c4d_" << ds
        << "\n"
        << "            ^c4g_" << ds << ":\n"
        << "              %c4rm_" << ds << " = spirv.Load \"Function\" %v_rem : i32\n";
    b215::emit_divmod_fast(out, "c4_" + ds, "%c4rm_" + ds, s_arg, "%c4q_" + ds, "%c4k_" + ds);
    out << "              %c4m_" << ds << " = spirv.IMul %c4k_" << ds << ", " << st_arg << " : i32\n"
        << "              %c4o_" << ds << " = spirv.Load \"Function\" %v_soff : i32\n"
        << "              %c4n_" << ds << " = spirv.IAdd %c4o_" << ds << ", %c4m_" << ds << " : i32\n"
        << "              spirv.Store \"Function\" %v_soff, %c4n_" << ds << " : i32\n"
        << "              spirv.Store \"Function\" %v_rem, %c4q_" << ds << " : i32\n"
        << "              spirv.Branch ^c4d_" << ds << "\n"
        << "            ^c4d_" << ds << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            %c4k3 = spirv.Load \"Function\" %v_rem : i32\n"
      << "            %c4m3 = spirv.IMul %c4k3, %a11 : i32\n"
      << "            %c4o3 = spirv.Load \"Function\" %v_soff : i32\n"
      << "            %c4sf = spirv.IAdd %c4o3, %c4m3 : i32\n"
      << "            %c4df = spirv.IAdd %a12, %gidx : i32\n"
      << "            spirv.Store \"Function\" %v_soff, %c4sf : i32\n"
      << "            spirv.Store \"Function\" %v_doff, %c4df : i32\n"
      << "            spirv.Branch ^fm0_cd\n"
      // 3D strided-src -> strided-dst: arg4..6=s0..2, arg7..9=dst_st0..2, arg10..12=src_st0..2, arg13=doff, arg14=soff
      << "          ^fm0_3d:\n"
      << "            spirv.Store \"Function\" %v_rem, %gidx : i32\n"
      << "            spirv.Store \"Function\" %v_doff, %a13 : i32\n"
      << "            spirv.Store \"Function\" %v_soff, %a14 : i32\n";
  for (int d = 0; d < 2; ++d) {
    const std::string ds = std::to_string(d);
    const std::string s_arg = "%a" + std::to_string(4 + d);
    const std::string dst_arg = "%a" + std::to_string(7 + d);
    const std::string src_arg = "%a" + std::to_string(10 + d);
    out << "            %c3_g" << ds << " = spirv.UGreaterThan " << s_arg << ", %c1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %c3_g" << ds << ", ^c3g_" << ds << ", ^c3d_" << ds
        << "\n"
        << "            ^c3g_" << ds << ":\n"
        << "              %c3rm_" << ds << " = spirv.Load \"Function\" %v_rem : i32\n";
    b215::emit_divmod_fast(out, "c3_" + ds, "%c3rm_" + ds, s_arg, "%c3q_" + ds, "%c3k_" + ds);
    out << "              %c3dm_" << ds << " = spirv.IMul %c3k_" << ds << ", " << dst_arg
        << " : i32\n"
        << "              %c3do_" << ds << " = spirv.Load \"Function\" %v_doff : i32\n"
        << "              %c3dn_" << ds << " = spirv.IAdd %c3do_" << ds << ", %c3dm_" << ds
        << " : i32\n"
        << "              %c3sm_" << ds << " = spirv.IMul %c3k_" << ds << ", " << src_arg
        << " : i32\n"
        << "              %c3so_" << ds << " = spirv.Load \"Function\" %v_soff : i32\n"
        << "              %c3sn_" << ds << " = spirv.IAdd %c3so_" << ds << ", %c3sm_" << ds
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_doff, %c3dn_" << ds << " : i32\n"
        << "              spirv.Store \"Function\" %v_soff, %c3sn_" << ds << " : i32\n"
        << "              spirv.Store \"Function\" %v_rem, %c3q_" << ds << " : i32\n"
        << "              spirv.Branch ^c3d_" << ds << "\n"
        << "            ^c3d_" << ds << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            %c3k2 = spirv.Load \"Function\" %v_rem : i32\n"
      << "            %c3dm2 = spirv.IMul %c3k2, %a9 : i32\n"
      << "            %c3do2 = spirv.Load \"Function\" %v_doff : i32\n"
      << "            %c3df = spirv.IAdd %c3do2, %c3dm2 : i32\n"
      << "            %c3sm2 = spirv.IMul %c3k2, %a12 : i32\n"
      << "            %c3so2 = spirv.Load \"Function\" %v_soff : i32\n"
      << "            %c3sf = spirv.IAdd %c3so2, %c3sm2 : i32\n"
      << "            spirv.Store \"Function\" %v_doff, %c3df : i32\n"
      << "            spirv.Store \"Function\" %v_soff, %c3sf : i32\n"
      << "            spirv.Branch ^fm0_cd\n"
      << "          ^fm0_cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %f0_do = spirv.Load \"Function\" %v_doff : i32\n"
      << "          %f0_so = spirv.Load \"Function\" %v_soff : i32\n";
  emit_raw_copy_eb("f0", "%f0_do", "%f0_so");
  out << "          spirv.Branch ^f01_md\n"
      << "        ^f01_md:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^f01_done\n"
      << "      ^f01_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shTile, "
      << "@arg0_i8, @arg0_i16, @arg0, @arg0_v2, @arg0_v4, "
      << "@arg1_i8, @arg1_i16, @arg1, @arg1_v2, @arg1_v4";
  for (std::size_t i = 2U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #210: `metaflux_general_index_put_scatter`
//   16 params = 4 SSBO (arg0 W dst, arg1..3 R src/idx0/idx1) + 12 PushConstant (48 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b215_index_put_scatter_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2 bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2 bind(0, 1) {non_writable} : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) {non_writable} : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b215::kSbI32Arr << "\n";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_idx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_del = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok2 = spirv.Variable : !spirv.ptr<i1, Function>\n"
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
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c_neg1 = spirv.Constant -1 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b215::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b215::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b215::kSbI32Arr << "\n"
      << "    %b0_v2 = spirv.mlir.addressof @arg0_v2 : " << b215::kSbV2I32 << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << b215::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b215::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b215::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b215::kSbI32Arr << "\n"
      << "    %b1_v2 = spirv.mlir.addressof @arg1_v2 : " << b215::kSbV2I32 << "\n"
      << "    %b1_v4 = spirv.mlir.addressof @arg1_v4 : " << b215::kSbV4I32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2 : " << b215::kSbI32Arr << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3 : " << b215::kSbI32Arr << "\n";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "    %p" << i << " = spirv.mlir.addressof @arg" << i << " : " << b215::kSbI32 << "\n"
        << "    %p" << i << "_0 = spirv.AccessChain %p" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %p" << i << "_0 : i32\n";
  }

  out << "    %in_b = spirv.ULessThan %gidx, %a4 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_b, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eb = spirv.BitwiseAnd %a5, %c3 : i32\n"
      << "      %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "      %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "      %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "      %op_sh = spirv.ShiftRightLogical %a5, %c2 : i32, i32\n"
      << "      %op = spirv.BitwiseAnd %op_sh, %c3 : i32\n"
      << "      %is_op0 = spirv.IEqual %op, %c0 : i32\n"
      << "      %is_op1 = spirv.IEqual %op, %c1 : i32\n"
      << "      %i32_sh = spirv.ShiftRightLogical %a5, %c4 : i32, i32\n"
      << "      %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "      %idx_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "      %sc_sh = spirv.ShiftRightLogical %a5, %c5 : i32, i32\n"
      << "      %sc_b = spirv.BitwiseAnd %sc_sh, %c1 : i32\n"
      << "      %use_sc = spirv.INotEqual %sc_b, %c0 : i32\n"
      << "      %gt_sh = spirv.ShiftRightLogical %a5, %c6 : i32, i32\n"
      << "      %gt_b = spirv.BitwiseAnd %gt_sh, %c1 : i32\n"
      << "      %is_gth = spirv.INotEqual %gt_b, %c0 : i32\n"
      << "      %n2_sh = spirv.ShiftRightLogical %a5, %c7 : i32, i32\n"
      << "      %n2_b = spirv.BitwiseAnd %n2_sh, %c1 : i32\n"
      << "      %ni2 = spirv.INotEqual %n2_b, %c0 : i32\n"
      << "      %bc_sh = spirv.ShiftRightLogical %a5, %c8 : i32, i32\n"
      << "      %bc_b = spirv.BitwiseAnd %bc_sh, %c1 : i32\n"
      << "      %idx_bc = spirv.INotEqual %bc_b, %c0 : i32\n"
      << "      %vm_sh = spirv.ShiftRightLogical %a5, %c9 : i32, i32\n"
      << "      %vm = spirv.BitwiseAnd %vm_sh, %c3 : i32\n"
      << "      %vm1 = spirv.IEqual %vm, %c1 : i32\n"
      << "      %vm2 = spirv.IEqual %vm, %c2 : i32\n"
      << "      %pk_sh = spirv.ShiftRightLogical %a5, %c11 : i32, i32\n"
      << "      %pk_b = spirv.BitwiseAnd %pk_sh, %c1 : i32\n"
      << "      %pk_sz = spirv.INotEqual %pk_b, %c0 : i32\n";

  // Helper: load signed i32 or i64 index, negative-wrap against lim, validate bounds.
  auto emit_load_idx = [&](const std::string& t, const char* buf, const std::string& pos,
                           const std::string& lim, const std::string& out_i,
                           const std::string& out_ok) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %idx_i32, ^i32_" << t << ", ^i64_" << t << "\n"
        << "          ^i32_" << t << ":\n"
        << "            %p32_" << t << " = spirv.AccessChain " << buf << "[%c0, " << pos
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %v32_" << t << " = spirv.Load \"StorageBuffer\" %p32_" << t << " : i32\n"
        << "            %n32_" << t << " = spirv.SLessThan %v32_" << t << ", %c0 : i32\n"
        << "            %w32_" << t << " = spirv.IAdd %v32_" << t << ", " << lim << " : i32\n"
        << "            %r32_" << t << " = spirv.Select %n32_" << t << ", %w32_" << t << ", %v32_"
        << t << " : i1, i32\n"
        << "            %o32_" << t << " = spirv.ULessThan %r32_" << t << ", " << lim << " : i32\n"
        << "            spirv.Store \"Function\" %v_idx, %r32_" << t << " : i32\n"
        << "            spirv.Store \"Function\" %v_ok, %o32_" << t << " : i1\n"
        << "            spirv.Branch ^id_" << t << "\n"
        << "          ^i64_" << t << ":\n"
        << "            %p2_" << t << " = spirv.ShiftLeftLogical " << pos << ", %c1 : i32, i32\n"
        << "            %p2h_" << t << " = spirv.IAdd %p2_" << t << ", %c1 : i32\n"
        << "            %pl_" << t << " = spirv.AccessChain " << buf << "[%c0, %p2_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %ph_" << t << " = spirv.AccessChain " << buf << "[%c0, %p2h_" << t
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %vl_" << t << " = spirv.Load \"StorageBuffer\" %pl_" << t << " : i32\n"
        << "            %vh_" << t << " = spirv.Load \"StorageBuffer\" %ph_" << t << " : i32\n"
        << "            %ng_" << t << " = spirv.SLessThan %vl_" << t << ", %c0 : i32\n"
        << "            %hz_" << t << " = spirv.IEqual %vh_" << t << ", %c0 : i32\n"
        << "            %hm1_" << t << " = spirv.IEqual %vh_" << t << ", %c_neg1 : i32\n"
        << "            %hok_" << t << " = spirv.Select %ng_" << t << ", %hm1_" << t << ", %hz_"
        << t << " : i1, i1\n"
        << "            %w64_" << t << " = spirv.IAdd %vl_" << t << ", " << lim << " : i32\n"
        << "            %r64_" << t << " = spirv.Select %ng_" << t << ", %w64_" << t << ", %vl_"
        << t << " : i1, i32\n"
        << "            %b64_" << t << " = spirv.ULessThan %r64_" << t << ", " << lim << " : i32\n"
        << "            %o64_" << t << " = spirv.LogicalAnd %hok_" << t << ", %b64_" << t
        << " : i1\n"
        << "            spirv.Store \"Function\" %v_idx, %r64_" << t << " : i32\n"
        << "            spirv.Store \"Function\" %v_ok, %o64_" << t << " : i1\n"
        << "            spirv.Branch ^id_" << t << "\n"
        << "          ^id_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << out_i << " = spirv.Load \"Function\" %v_idx : i32\n"
        << "          " << out_ok << " = spirv.Load \"Function\" %v_ok : i1\n";
  };

  // Helper: execute copy or scalar store (with auto-splat for vec_mode 1/2!) at (dp, sp).
  auto emit_xfer = [&](const std::string& t, const std::string& dp, const std::string& sp,
                       const std::string& sc_lo, const std::string& sc_hi,
                       const std::string& do_sc_pred, bool allow_vec) {
    auto emit_splat = [&](const std::string& st, const std::string& w0, const std::string& w1) {
      out << "            %sb_" << st << " = spirv.BitwiseAnd " << sc_lo << ", %c_ff : i32\n"
          << "            %sb1_" << st << " = spirv.ShiftLeftLogical %sb_" << st
          << ", %c8 : i32, i32\n"
          << "            %sb01_" << st << " = spirv.BitwiseOr %sb_" << st << ", %sb1_" << st
          << " : i32\n"
          << "            %sb23_" << st << " = spirv.ShiftLeftLogical %sb01_" << st
          << ", %c16 : i32, i32\n"
          << "            %sw1_" << st << " = spirv.BitwiseOr %sb01_" << st << ", %sb23_" << st
          << " : i32\n"
          << "            %sh_" << st << " = spirv.BitwiseAnd " << sc_lo << ", %c_ffff : i32\n"
          << "            %sh1_" << st << " = spirv.ShiftLeftLogical %sh_" << st
          << ", %c16 : i32, i32\n"
          << "            %sw2_" << st << " = spirv.BitwiseOr %sh_" << st << ", %sh1_" << st
          << " : i32\n"
          << "            %wa_" << st << " = spirv.Select %eb1, %sw2_" << st << ", " << sc_lo
          << " : i1, i32\n"
          << "            " << w0 << " = spirv.Select %eb0, %sw1_" << st << ", %wa_" << st
          << " : i1, i32\n"
          << "            %is8_" << st << " = spirv.IEqual %eb, %c3 : i32\n"
          << "            " << w1 << " = spirv.Select %is8_" << st << ", " << sc_hi << ", " << w0
          << " : i1, i32\n";
    };
    if (allow_vec) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %vm1, ^v16_" << t << ", ^nv16_" << t << "\n"
          << "          ^v16_" << t << ":\n"
          << "            %d16_" << t << " = spirv.AccessChain %b0_v4[%c0, " << dp
          << "] : " << b215::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional " << do_sc_pred << ", ^v16s_" << t << ", ^v16c_"
          << t << "\n"
          << "            ^v16s_" << t << ":\n";
      emit_splat(t + "_16", "%w0_" + t + "_16", "%w1_" + t + "_16");
      out << "              %sv16_" << t << " = spirv.CompositeConstruct %w0_" << t << "_16, %w1_"
          << t << "_16, %w0_" << t << "_16, %w1_" << t
          << "_16 : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "              spirv.Store \"StorageBuffer\" %d16_" << t << ", %sv16_" << t
          << " : vector<4xi32>\n"
          << "              spirv.Branch ^v16d_" << t << "\n"
          << "            ^v16c_" << t << ":\n"
          << "              %s16_" << t << " = spirv.AccessChain %b1_v4[%c0, " << sp
          << "] : " << b215::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "              %cv16_" << t << " = spirv.Load \"StorageBuffer\" %s16_" << t
          << " : vector<4xi32>\n"
          << "              spirv.Store \"StorageBuffer\" %d16_" << t << ", %cv16_" << t
          << " : vector<4xi32>\n"
          << "              spirv.Branch ^v16d_" << t << "\n"
          << "            ^v16d_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^vxd_" << t << "\n"
          << "          ^nv16_" << t << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %vm2, ^v8_" << t << ", ^vsc_" << t << "\n"
          << "            ^v8_" << t << ":\n"
          << "              %d8_" << t << " = spirv.AccessChain %b0_v2[%c0, " << dp
          << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional " << do_sc_pred << ", ^v8s_" << t << ", ^v8c_"
          << t << "\n"
          << "              ^v8s_" << t << ":\n";
      emit_splat(t + "_8", "%w0_" + t + "_8", "%w1_" + t + "_8");
      out << "                %sv8_" << t << " = spirv.CompositeConstruct %w0_" << t << "_8, %w1_"
          << t << "_8 : (i32, i32) -> vector<2xi32>\n"
          << "                spirv.Store \"StorageBuffer\" %d8_" << t << ", %sv8_" << t
          << " : vector<2xi32>\n"
          << "                spirv.Branch ^v8d_" << t << "\n"
          << "              ^v8c_" << t << ":\n"
          << "                %s8_" << t << " = spirv.AccessChain %b1_v2[%c0, " << sp
          << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                %cv8_" << t << " = spirv.Load \"StorageBuffer\" %s8_" << t
          << " : vector<2xi32>\n"
          << "                spirv.Store \"StorageBuffer\" %d8_" << t << ", %cv8_" << t
          << " : vector<2xi32>\n"
          << "                spirv.Branch ^v8d_" << t << "\n"
          << "              ^v8d_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^nv16d_" << t << "\n"
          << "            ^vsc_" << t << ":\n";
    }
    // Scalar 1B/2B/4B/8B copy or scalar store
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb2, ^e4_" << t << ", ^en4_" << t << "\n"
        << "              ^e4_" << t << ":\n"
        << "                %dp4_" << t << " = spirv.AccessChain %b0_i32[%c0, " << dp
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional " << do_sc_pred << ", ^e4s_" << t << ", ^e4c_"
        << t << "\n"
        << "                ^e4s_" << t << ":\n"
        << "                  spirv.Store \"StorageBuffer\" %dp4_" << t << ", " << sc_lo << " : i32\n"
        << "                  spirv.Branch ^e4d_" << t << "\n"
        << "                ^e4c_" << t << ":\n"
        << "                  %sp4_" << t << " = spirv.AccessChain %b1_i32[%c0, " << sp
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %v4_" << t << " = spirv.Load \"StorageBuffer\" %sp4_" << t << " : i32\n"
        << "                  spirv.Store \"StorageBuffer\" %dp4_" << t << ", %v4_" << t << " : i32\n"
        << "                  spirv.Branch ^e4d_" << t << "\n"
        << "                ^e4d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^esd_" << t << "\n"
        << "              ^en4_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb1, ^e2_" << t << ", ^e18_" << t << "\n"
        << "                ^e2_" << t << ":\n"
        << "                  %dp2_" << t << " = spirv.AccessChain %b0_i16[%c0, " << dp
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional " << do_sc_pred << ", ^e2s_" << t
        << ", ^e2c_" << t << "\n"
        << "                  ^e2s_" << t << ":\n"
        << "                    %sc2_" << t << " = spirv.UConvert " << sc_lo << " : i32 to i16\n"
        << "                    spirv.Store \"StorageBuffer\" %dp2_" << t << ", %sc2_" << t
        << " : i16\n"
        << "                    spirv.Branch ^e2d_" << t << "\n"
        << "                  ^e2c_" << t << ":\n"
        << "                    %sp2_" << t << " = spirv.AccessChain %b1_i16[%c0, " << sp
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    %v2_" << t << " = spirv.Load \"StorageBuffer\" %sp2_" << t
        << " : i16\n"
        << "                    spirv.Store \"StorageBuffer\" %dp2_" << t << ", %v2_" << t
        << " : i16\n"
        << "                    spirv.Branch ^e2d_" << t << "\n"
        << "                  ^e2d_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^e18d_" << t << "\n"
        << "                ^e18_" << t << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %eb0, ^e1_" << t << ", ^e8_" << t << "\n"
        << "                  ^e1_" << t << ":\n"
        << "                    %dp1_" << t << " = spirv.AccessChain %b0_i8[%c0, " << dp
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional " << do_sc_pred << ", ^e1s_" << t
        << ", ^e1c_" << t << "\n"
        << "                    ^e1s_" << t << ":\n"
        << "                      %sc1_" << t << " = spirv.UConvert " << sc_lo << " : i32 to i8\n"
        << "                      spirv.Store \"StorageBuffer\" %dp1_" << t << ", %sc1_" << t
        << " : i8\n"
        << "                      spirv.Branch ^e1d_" << t << "\n"
        << "                    ^e1c_" << t << ":\n"
        << "                      %sp1_" << t << " = spirv.AccessChain %b1_i8[%c0, " << sp
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                      %v1_" << t << " = spirv.Load \"StorageBuffer\" %sp1_" << t
        << " : i8\n"
        << "                      spirv.Store \"StorageBuffer\" %dp1_" << t << ", %v1_" << t
        << " : i8\n"
        << "                      spirv.Branch ^e1d_" << t << "\n"
        << "                    ^e1d_" << t << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^e18dd_" << t << "\n"
        << "                  ^e8_" << t << ":\n"
        << "                    %dp8_" << t << " = spirv.AccessChain %b0_v2[%c0, " << dp
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional " << do_sc_pred << ", ^e8s_" << t
        << ", ^e8c_" << t << "\n"
        << "                    ^e8s_" << t << ":\n"
        << "                      %sc8_" << t << " = spirv.CompositeConstruct " << sc_lo << ", "
        << sc_hi << " : (i32, i32) -> vector<2xi32>\n"
        << "                      spirv.Store \"StorageBuffer\" %dp8_" << t << ", %sc8_" << t
        << " : vector<2xi32>\n"
        << "                      spirv.Branch ^e8d_" << t << "\n"
        << "                    ^e8c_" << t << ":\n"
        << "                      %sp8_" << t << " = spirv.AccessChain %b1_v2[%c0, " << sp
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                      %v8_" << t << " = spirv.Load \"StorageBuffer\" %sp8_" << t
        << " : vector<2xi32>\n"
        << "                      spirv.Store \"StorageBuffer\" %dp8_" << t << ", %v8_" << t
        << " : vector<2xi32>\n"
        << "                      spirv.Branch ^e8d_" << t << "\n"
        << "                    ^e8d_" << t << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^e18dd_" << t << "\n"
        << "                  ^e18dd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^e18d_" << t << "\n"
        << "                ^e18d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^esd_" << t << "\n"
        << "              ^esd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    if (allow_vec) {
      out << "              spirv.Branch ^nv16d_" << t << "\n"
          << "            ^nv16d_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^vxd_" << t << "\n"
          << "          ^vxd_" << t << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    }
  };

  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_op0, ^op0_scat, ^op12\n"
      // --- op 0: scatter_ along dim (src or scalar val, 1B/2B/4B/8B + vec16/vec8!) ---
      << "      ^op0_scat:\n"
      << "        %s0_inz = spirv.IEqual %a8, %c0 : i32\n"
      << "        %s0_in = spirv.Select %s0_inz, %c1, %a8 : i1, i32\n"
      << "        %s0_idz = spirv.IEqual %a7, %c0 : i32\n"
      << "        %s0_id = spirv.Select %s0_idz, %c1, %a7 : i1, i32\n";
  b215::emit_divmod_fast(out, "o0a", "%gidx", "%s0_in", "%o0_t0", "%o0_in");
  b215::emit_divmod_fast(out, "o0b", "%o0_t0", "%s0_id", "%o0_out", "%o0_j");
  out << "        %o0_dosd = spirv.IMul %a6, %s0_in : i32\n"
      << "        %o0_dosnz = spirv.INotEqual %a9, %c0 : i32\n"
      << "        %o0_dos = spirv.Select %o0_dosnz, %a9, %o0_dosd : i1, i32\n"
      << "        %o0_sosd = spirv.IMul %s0_id, %s0_in : i32\n"
      << "        %o0_sosnz = spirv.INotEqual %a10, %c0 : i32\n"
      << "        %o0_sos = spirv.Select %o0_sosnz, %a10, %o0_sosd : i1, i32\n"
      << "        %o0_ijst = spirv.Select %idx_bc, %c1, %s0_in : i1, i32\n"
      << "        %o0_iist = spirv.Select %idx_bc, %c0, %o0_in : i1, i32\n"
      << "        %o0_iosd = spirv.IMul %s0_id, %o0_ijst : i32\n"
      << "        %o0_iosnz = spirv.INotEqual %a11, %c0 : i32\n"
      << "        %o0_ios = spirv.Select %o0_iosnz, %a11, %o0_iosd : i1, i32\n"
      << "        %o0_ip0 = spirv.IMul %o0_out, %o0_ios : i32\n"
      << "        %o0_ip1 = spirv.IMul %o0_j, %o0_ijst : i32\n"
      << "        %o0_ip2 = spirv.IAdd %o0_ip0, %o0_ip1 : i32\n"
      << "        %o0_ipos = spirv.IAdd %o0_ip2, %o0_iist : i32\n";
  emit_load_idx("o0", "%b2_i32", "%o0_ipos", "%a6", "%o0_idx", "%o0_ok");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %o0_ok, ^o0_hit, ^o0_hd\n"
      << "        ^o0_hit:\n"
      << "          %o0_do0 = spirv.IMul %o0_out, %o0_dos : i32\n"
      << "          %o0_do1 = spirv.IMul %o0_idx, %s0_in : i32\n"
      << "          %o0_do2 = spirv.IAdd %o0_do0, %o0_do1 : i32\n"
      << "          %o0_do3 = spirv.IAdd %o0_do2, %o0_in : i32\n"
      << "          %o0_dp = spirv.IAdd %a12, %o0_do3 : i32\n"
      << "          %o0_so0 = spirv.IMul %o0_out, %o0_sos : i32\n"
      << "          %o0_so1 = spirv.IMul %o0_j, %s0_in : i32\n"
      << "          %o0_so2 = spirv.IAdd %o0_so0, %o0_so1 : i32\n"
      << "          %o0_so3 = spirv.IAdd %o0_so2, %o0_in : i32\n"
      << "          %o0_sp = spirv.IAdd %a13, %o0_so3 : i32\n";
  emit_xfer("o0", "%o0_dp", "%o0_sp", "%a14", "%a15", "%use_sc", true);
  out << "          spirv.Branch ^o0_hd\n"
      << "        ^o0_hd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op_done\n"
      // --- op 1 (take / put_ 1D) & op 2 (index_put_ / index_fill_ / index_gather 2D) ---
      << "      ^op12:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_op1, ^op1_tp, ^op2_ip\n"
      << "        ^op1_tp:\n"
      << "          %o1_ip = spirv.IAdd %a9, %gidx : i32\n";
  emit_load_idx("o1", "%b2_i32", "%o1_ip", "%a6", "%o1_idx", "%o1_ok");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %o1_ok, ^o1_hit, ^o1_hd\n"
      << "          ^o1_hit:\n"
      << "            %o1_dg = spirv.IAdd %a7, %gidx : i32\n"
      << "            %o1_di = spirv.IAdd %a7, %o1_idx : i32\n"
      << "            %o1_sg = spirv.IAdd %a8, %gidx : i32\n"
      << "            %o1_si = spirv.IAdd %a8, %o1_idx : i32\n"
      << "            %o1_dp = spirv.Select %is_gth, %o1_dg, %o1_di : i1, i32\n"
      << "            %o1_sp = spirv.Select %is_gth, %o1_si, %o1_sg : i1, i32\n"
      << "            %o1_ngth = spirv.LogicalNot %is_gth : i1\n"
      << "            %o1_dosc = spirv.LogicalAnd %use_sc, %o1_ngth : i1\n";
  emit_xfer("o1", "%o1_dp", "%o1_sp", "%a14", "%a15", "%o1_dosc", false);
  out << "            spirv.Branch ^o1_hd\n"
      << "          ^o1_hd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^op12_d\n"
      // --- op 2: index_put_(acc=False) / 1-launch index_fill_ / index_gather (1 or 2 indices) ---
      << "        ^op2_ip:\n"
      << "          %o2_s0z = spirv.IEqual %a6, %c0 : i32\n"
      << "          %o2_s0 = spirv.Select %o2_s0z, %c1, %a6 : i1, i32\n";
  b215::emit_divmod_fast(out, "o2g", "%gidx", "%o2_s0", "%o2_c1", "%o2_c0");
  out << "          %o2_sz0p = spirv.BitwiseAnd %a7, %c_ffff : i32\n"
      << "          %o2_sz1p = spirv.ShiftRightLogical %a7, %c16 : i32, i32\n"
      << "          %o2_sz0 = spirv.Select %pk_sz, %o2_sz0p, %a7 : i1, i32\n"
      << "          %o2_sz1 = spirv.Select %pk_sz, %o2_sz1p, %c1 : i1, i32\n"
      << "          %o2_ip0 = spirv.IMul %o2_c0, %a12 : i32\n"
      << "          %o2_ip1 = spirv.IMul %o2_c1, %a13 : i32\n"
      << "          %o2_ipos = spirv.IAdd %o2_ip0, %o2_ip1 : i32\n";
  emit_load_idx("o2a", "%b2_i32", "%o2_ipos", "%o2_sz0", "%o2_i0", "%o2_ok0");
  out << "          %o2_d0 = spirv.IMul %o2_i0, %a14 : i32\n"
      << "          spirv.Store \"Function\" %v_del, %o2_d0 : i32\n"
      << "          spirv.Store \"Function\" %v_ok2, %o2_ok0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ni2, ^o2_i1, ^o2_i1d\n"
      << "          ^o2_i1:\n";
  emit_load_idx("o2b", "%b3_i32", "%o2_ipos", "%o2_sz1", "%o2_i1v", "%o2_ok1");
  out << "            %o2_d1 = spirv.IMul %o2_i1v, %a15 : i32\n"
      << "            %o2_d01 = spirv.IAdd %o2_d0, %o2_d1 : i32\n"
      << "            %o2_ok01 = spirv.LogicalAnd %o2_ok0, %o2_ok1 : i1\n"
      << "            spirv.Store \"Function\" %v_del, %o2_d01 : i32\n"
      << "            spirv.Store \"Function\" %v_ok2, %o2_ok01 : i1\n"
      << "            spirv.Branch ^o2_i1d\n"
      << "          ^o2_i1d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %o2_ok = spirv.Load \"Function\" %v_ok2 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %o2_ok, ^o2_hit, ^o2_hd\n"
      << "          ^o2_hit:\n"
      << "            %o2_del = spirv.Load \"Function\" %v_del : i32\n"
      << "            %o2_db0 = spirv.IMul %o2_c0, %a8 : i32\n"
      << "            %o2_db1 = spirv.IMul %o2_c1, %a9 : i32\n"
      << "            %o2_db = spirv.IAdd %o2_db0, %o2_db1 : i32\n"
      << "            %o2_sb0 = spirv.IMul %o2_c0, %a10 : i32\n"
      << "            %o2_sb1 = spirv.IMul %o2_c1, %a11 : i32\n"
      << "            %o2_sb = spirv.IAdd %o2_sb0, %o2_sb1 : i32\n"
      << "            %o2_dbd = spirv.IAdd %o2_db, %o2_del : i32\n"
      << "            %o2_sbd = spirv.IAdd %o2_sb, %o2_del : i32\n"
      << "            %o2_dp = spirv.Select %is_gth, %o2_db, %o2_dbd : i1, i32\n"
      << "            %o2_sp = spirv.Select %is_gth, %o2_sbd, %o2_sb : i1, i32\n"
      << "            %o2_ngth = spirv.LogicalNot %is_gth : i1\n"
      << "            %o2_dosc = spirv.LogicalAnd %use_sc, %o2_ngth : i1\n";
  emit_xfer("o2", "%o2_dp", "%o2_sp", "%a10", "%a11", "%o2_dosc", true);
  out << "            spirv.Branch ^o2_hd\n"
      << "          ^o2_hd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^op12_d\n"
      << "        ^op12_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op_done\n"
      << "      ^op_done:\n"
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
      << "@arg0_i8, @arg0_i16, @arg0, @arg0_v2, @arg0_v4, "
      << "@arg1_i8, @arg1_i16, @arg1, @arg1_v2, @arg1_v4, @arg2, @arg3";
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #211: `metaflux_general_logcumsumexp_lds`
//   10 params = 3 SSBO (arg0 W dst, arg1..2 R src/tile_prefix) + 7 PushConstant (28 B),
//   64 B LDS (`@shWarp[16 x f32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b215_logcumsumexp_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgW = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";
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
      << "  spirv.GlobalVariable @shWarp : " << wgW << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b215::kSbF32 << "\n";
  for (std::size_t i = 3U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_car = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wc = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant " << static_cast<std::int32_t>(0xFFFF0000U) << " : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_ninf_b = spirv.Constant " << static_cast<std::int32_t>(0xFF800000U) << " : i32\n"
      << "    %neg_inf = spirv.Bitcast %c_ninf_b : i32 to f32\n"
      << "    %c_pinf_b = spirv.Constant " << static_cast<std::int32_t>(0x7F800000U) << " : i32\n"
      << "    %pos_inf = spirv.Bitcast %c_pinf_b : i32 to f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %shWarp = spirv.mlir.addressof @shWarp : " << wgW << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b215::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b215::kSbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b215::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1 : " << b215::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2 : " << b215::kSbF32 << "\n";
  const char* const sn[7] = {"rows", "cols", "flags", "p6", "p7", "p8", "dst_off"};
  for (int i = 0; i < 7; ++i) {
    out << "    %ps" << i << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << b215::kSbI32
        << "\n"
        << "    %ps" << i << "_0 = spirv.AccessChain %ps" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %ps" << i << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub_mode = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %v4_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "    %vec4_ok = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %sg_m1 = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_m1 : i32\n"
      << "    %sg_sh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %nwarps = spirv.Select %is64, %c2, %c4 : i1, i32\n"
      << "    %is_s0 = spirv.IEqual %sub_mode, %c0 : i32\n"
      << "    %is_s2 = spirv.IEqual %sub_mode, %c2 : i32\n"
      << "    %is_scan = spirv.LogicalOr %is_s0, %is_s2 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_scan, ^sm02_scan, ^sm13\n"
      // =======================================================================
      // sub_mode 0 (`row_wg`) & sub_mode 2 (`multi_wg_tile_scan`):
      //   512-elem/chunk (4 elems/thread), 16B v4f / 8B v2i, Wave32/64 + 64B LDS!
      // =======================================================================
      << "    ^sm02_scan:\n"
      << "      %srs_nz = spirv.INotEqual %p6, %c0 : i32\n"
      << "      %srs = spirv.Select %srs_nz, %p6, %cols : i1, i32\n"
      << "      %drs_nz = spirv.INotEqual %p7, %c0 : i32\n"
      << "      %drs = spirv.Select %drs_nz, %p7, %cols : i1, i32\n"
      << "      %s0_r = spirv.IMul %wid, %srs : i32\n"
      << "      %d0_r = spirv.IMul %wid, %drs : i32\n"
      << "      %t2_st = spirv.IMul %wid, %cols : i32\n"
      << "      %sb_rel = spirv.Select %is_s2, %t2_st, %s0_r : i1, i32\n"
      << "      %db_rel = spirv.Select %is_s2, %t2_st, %d0_r : i1, i32\n"
      << "      %s_off0 = spirv.Select %is_s2, %c0, %p8 : i1, i32\n"
      << "      %s_base = spirv.IAdd %s_off0, %sb_rel : i32\n"
      << "      %d_base = spirv.IAdd %dst_off, %db_rel : i32\n"
      << "      %rem2 = spirv.ISub %rows, %t2_st : i32\n"
      << "      %clt2 = spirv.ULessThan %cols, %rem2 : i32\n"
      << "      %len2 = spirv.Select %clt2, %cols, %rem2 : i1, i32\n"
      << "      %seg_len = spirv.Select %is_s2, %len2, %cols : i1, i32\n"
      << "      %ok0 = spirv.ULessThan %wid, %rows : i32\n"
      << "      %ok2 = spirv.ULessThan %t2_st, %rows : i32\n"
      << "      %wg_ok0 = spirv.Select %is_s2, %ok2, %ok0 : i1, i1\n"
      << "      %ln_ok = spirv.UGreaterThan %seg_len, %c0 : i32\n"
      << "      %wg_ok = spirv.LogicalAnd %wg_ok0, %ln_ok : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %wg_ok, ^sc_go, ^sc_done\n"
      << "      ^sc_go:\n"
      << "        spirv.Store \"Function\" %v_car, %neg_inf : f32\n"
      << "        %wgt0 = spirv.UGreaterThan %wid, %c0 : i32\n"
      << "        %ld_car = spirv.LogicalAnd %is_s2, %wgt0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ld_car, ^car_ld, ^car_d\n"
      << "        ^car_ld:\n"
      << "          %wm1 = spirv.ISub %wid, %c1 : i32\n"
      << "          %cp = spirv.AccessChain %b2_f32[%c0, %wm1] : " << b215::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %cv = spirv.Load \"StorageBuffer\" %cp : f32\n"
      << "          spirv.Store \"Function\" %v_car, %cv : f32\n"
      << "          spirv.Branch ^car_d\n"
      << "        ^car_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %sa4 = spirv.BitwiseAnd %s_base, %c3 : i32\n"
      << "        %da4 = spirv.BitwiseAnd %d_base, %c3 : i32\n"
      << "        %sda = spirv.BitwiseOr %sa4, %da4 : i32\n"
      << "        %al4 = spirv.IEqual %sda, %c0 : i32\n"
      << "        %use_v4 = spirv.LogicalAnd %vec4_ok, %al4 : i1\n"
      << "        %tid4 = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
      << "        %ln_gt0 = spirv.UGreaterThan %lane, %c0 : i32\n"
      << "        %ln_m1r = spirv.ISub %lane, %c1 : i32\n"
      << "        %ln_m1 = spirv.Select %ln_gt0, %ln_m1r, %c0 : i1, i32\n"
      << "        %is_last_ln = spirv.IEqual %lane, %sg_m1 : i32\n"
      << "        %t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^ch_h\n"
      << "        ^ch_h:\n"
      << "          %cb = spirv.Load \"Function\" %v_k : i32\n"
      << "          %ch_c = spirv.ULessThan %cb, %seg_len : i32\n"
      << "          spirv.BranchConditional %ch_c, ^ch_b, ^ch_e\n"
      << "        ^ch_b:\n"
      << "          %loc = spirv.IAdd %cb, %tid4 : i32\n"
      << "          %loc4 = spirv.IAdd %loc, %c4 : i32\n"
      << "          %all4 = spirv.ULessThanEqual %loc4, %seg_len : i32\n"
      << "          %v4_go = spirv.LogicalAnd %use_v4, %all4 : i1\n"
      << "          spirv.Store \"Function\" %v_x0, %neg_inf : f32\n"
      << "          spirv.Store \"Function\" %v_x1, %neg_inf : f32\n"
      << "          spirv.Store \"Function\" %v_x2, %neg_inf : f32\n"
      << "          spirv.Store \"Function\" %v_x3, %neg_inf : f32\n"
      // Load 4 elems (16B v4f / 8B v2i fast path, or guarded scalar tail)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %v4_go, ^ld_v4, ^ld_sc\n"
      << "          ^ld_v4:\n"
      << "            %sp0 = spirv.IAdd %s_base, %loc : i32\n"
      << "            %svi = spirv.ShiftRightLogical %sp0, %c2 : i32, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^lv_f32, ^lv_16\n"
      << "            ^lv_f32:\n"
      << "              %lvfp = spirv.AccessChain %b1_v4f[%c0, %svi] : " << b215::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %lvfv = spirv.Load \"StorageBuffer\" %lvfp : vector<4xf32>\n";
  for (int q = 0; q < 4; ++q) {
    out << "              %lvfe" << q << " = spirv.CompositeExtract %lvfv[" << q
        << " : i32] : vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_x" << q << ", %lvfe" << q << " : f32\n";
  }
  out << "              spirv.Branch ^lv_d\n"
      << "            ^lv_16:\n"
      << "              %lvhp = spirv.AccessChain %b1_v2i[%c0, %svi] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %lvhv = spirv.Load \"StorageBuffer\" %lvhp : vector<2xi32>\n"
      << "              %lvw0 = spirv.CompositeExtract %lvhv[0 : i32] : vector<2xi32>\n"
      << "              %lvw1 = spirv.CompositeExtract %lvhv[1 : i32] : vector<2xi32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_bf, ^lv_bf, ^lv_f16\n"
      << "              ^lv_bf:\n";
  b215::emit_unpack_i32_2f(out, "lvb0", 1, "%lvw0", "%lvb_0", "%lvb_1");
  b215::emit_unpack_i32_2f(out, "lvb1", 1, "%lvw1", "%lvb_2", "%lvb_3");
  for (int q = 0; q < 4; ++q) {
    out << "                spirv.Store \"Function\" %v_x" << q << ", %lvb_" << q << " : f32\n";
  }
  out << "                spirv.Branch ^lv_16d\n"
      << "              ^lv_f16:\n";
  b215::emit_unpack_i32_2f(out, "lvh0", 2, "%lvw0", "%lvh_0", "%lvh_1");
  b215::emit_unpack_i32_2f(out, "lvh1", 2, "%lvw1", "%lvh_2", "%lvh_3");
  for (int q = 0; q < 4; ++q) {
    out << "                spirv.Store \"Function\" %v_x" << q << ", %lvh_" << q << " : f32\n";
  }
  out << "                spirv.Branch ^lv_16d\n"
      << "              ^lv_16d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^lv_d\n"
      << "            ^lv_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ld_d\n"
      << "          ^ld_sc:\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "            %lq_" << qs << " = spirv.IAdd %loc, %c" << q << " : i32\n"
        << "            %lok_" << qs << " = spirv.ULessThan %lq_" << qs << ", %seg_len : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lok_" << qs << ", ^lsg_" << qs << ", ^lsd_" << qs
        << "\n"
        << "            ^lsg_" << qs << ":\n"
        << "              %lsp_" << qs << " = spirv.IAdd %s_base, %lq_" << qs << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^lsf_" << qs << ", ^lsh_" << qs << "\n"
        << "              ^lsf_" << qs << ":\n";
    b215::emit_load_f32_dt(out, "lsf" + qs, 0, "%b1_f32", "%b1_i16", "%lsp_" + qs, "%lsfv_" + qs);
    out << "                spirv.Store \"Function\" %v_x" << q << ", %lsfv_" << qs << " : f32\n"
        << "                spirv.Branch ^lsfd_" << qs << "\n"
        << "              ^lsh_" << qs << ":\n";
    b215::emit_load_f32_dt(out, "lsb" + qs, 1, "%b1_f32", "%b1_i16", "%lsp_" + qs, "%lsbv_" + qs);
    b215::emit_load_f32_dt(out, "lsh" + qs, 2, "%b1_f32", "%b1_i16", "%lsp_" + qs, "%lshv_" + qs);
    out << "                %ls16_" << qs << " = spirv.Select %dt_bf, %lsbv_" << qs << ", %lshv_"
        << qs << " : i1, f32\n"
        << "                spirv.Store \"Function\" %v_x" << q << ", %ls16_" << qs << " : f32\n"
        << "                spirv.Branch ^lsfd_" << qs << "\n"
        << "              ^lsfd_" << qs << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^lsd_" << qs << "\n"
        << "            ^lsd_" << qs << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.Branch ^ld_d\n"
      << "          ^ld_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Local 4-elem inclusive LSE scan in registers
      << "          %x0 = spirv.Load \"Function\" %v_x0 : f32\n"
      << "          %x1 = spirv.Load \"Function\" %v_x1 : f32\n"
      << "          %x2 = spirv.Load \"Function\" %v_x2 : f32\n"
      << "          %x3 = spirv.Load \"Function\" %v_x3 : f32\n";
  b215::emit_lse_op(out, "p1", "%x0", "%x1", "%p1_v");
  b215::emit_lse_op(out, "p2", "%p1_v", "%x2", "%p2_v");
  b215::emit_lse_op(out, "p3", "%p2_v", "%x3", "%p3_v");
  // Wave32/Wave64 inclusive LSE prefix scan of %p3_v
  out << "          spirv.Store \"Function\" %v_wc, %p3_v : f32\n";
  const char* const deltas[5] = {"%c1", "%c2", "%c4", "%c8", "%c16"};
  for (int s = 0; s < 5; ++s) {
    const std::string st = "ws" + std::to_string(s);
    out << "          %cur_" << st << " = spirv.Load \"Function\" %v_wc : f32\n"
        << "          %ge_" << st << " = spirv.UGreaterThanEqual %lane, " << deltas[s] << " : i32\n"
        << "          %sr0_" << st << " = spirv.ISub %lane, " << deltas[s] << " : i32\n"
        << "          %srl_" << st << " = spirv.Select %ge_" << st << ", %sr0_" << st
        << ", %c0 : i1, i32\n"
        << "          %sh_" << st << " = spirv.GroupNonUniformShuffle <Subgroup> %cur_" << st
        << ", %srl_" << st << " : f32, i32\n";
    b215::emit_lse_op(out, st, "%sh_" + st, "%cur_" + st, "%cb_" + st);
    out << "          %nx_" << st << " = spirv.Select %ge_" << st << ", %cb_" << st << ", %cur_"
        << st << " : i1, f32\n"
        << "          spirv.Store \"Function\" %v_wc, %nx_" << st << " : f32\n";
  }
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is64, ^ws64, ^ws64d\n"
      << "          ^ws64:\n"
      << "            %cur_ws5 = spirv.Load \"Function\" %v_wc : f32\n"
      << "            %ge_ws5 = spirv.UGreaterThanEqual %lane, %c32 : i32\n"
      << "            %sr0_ws5 = spirv.ISub %lane, %c32 : i32\n"
      << "            %srl_ws5 = spirv.Select %ge_ws5, %sr0_ws5, %c0 : i1, i32\n"
      << "            %sh_ws5 = spirv.GroupNonUniformShuffle <Subgroup> %cur_ws5, %srl_ws5 : f32, i32\n";
  b215::emit_lse_op(out, "ws5", "%sh_ws5", "%cur_ws5", "%cb_ws5");
  out << "            %nx_ws5 = spirv.Select %ge_ws5, %cb_ws5, %cur_ws5 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_wc, %nx_ws5 : f32\n"
      << "            spirv.Branch ^ws64d\n"
      << "          ^ws64d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %w_inc = spirv.Load \"Function\" %v_wc : f32\n"
      << "          %w_prev0 = spirv.GroupNonUniformShuffle <Subgroup> %w_inc, %ln_m1 : f32, i32\n"
      << "          %w_excl = spirv.Select %ln_gt0, %w_prev0, %neg_inf : i1, f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_last_ln, ^wr_w, ^wr_wd\n"
      << "          ^wr_w:\n"
      << "            %wp_s = spirv.AccessChain %shWarp[%warp] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %wp_s, %w_inc : f32\n"
      << "            spirv.Branch ^wr_wd\n"
      << "          ^wr_wd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %t0, ^scan_w, ^scan_wd\n"
      << "          ^scan_w:\n"
      << "            %w0p = spirv.AccessChain %shWarp[%c0] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %w1p = spirv.AccessChain %shWarp[%c1] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %w2p = spirv.AccessChain %shWarp[%c2] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %w3p = spirv.AccessChain %shWarp[%c3] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %w4p = spirv.AccessChain %shWarp[%c4] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %wt0 = spirv.Load \"Workgroup\" %w0p : f32\n"
      << "            %wt1 = spirv.Load \"Workgroup\" %w1p : f32\n"
      << "            spirv.Store \"Workgroup\" %w0p, %neg_inf : f32\n"
      << "            spirv.Store \"Workgroup\" %w1p, %wt0 : f32\n";
  b215::emit_lse_op(out, "w01", "%wt0", "%wt1", "%wp01");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is64, ^sw_2, ^sw_4\n"
      << "            ^sw_2:\n"
      << "              spirv.Store \"Workgroup\" %w4p, %wp01 : f32\n"
      << "              spirv.Branch ^sw_24d\n"
      << "            ^sw_4:\n"
      << "              %wt2 = spirv.Load \"Workgroup\" %w2p : f32\n"
      << "              %wt3 = spirv.Load \"Workgroup\" %w3p : f32\n"
      << "              spirv.Store \"Workgroup\" %w2p, %wp01 : f32\n";
  b215::emit_lse_op(out, "w012", "%wp01", "%wt2", "%wp012");
  out << "              spirv.Store \"Workgroup\" %w3p, %wp012 : f32\n";
  b215::emit_lse_op(out, "w0123", "%wp012", "%wt3", "%wp0123");
  out << "              spirv.Store \"Workgroup\" %w4p, %wp0123 : f32\n"
      << "              spirv.Branch ^sw_24d\n"
      << "            ^sw_24d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^scan_wd\n"
      << "          ^scan_wd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %wpre_p = spirv.AccessChain %shWarp[%warp] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "          %wpre = spirv.Load \"Workgroup\" %wpre_p : f32\n"
      << "          %wtot_p = spirv.AccessChain %shWarp[%c4] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "          %wtot = spirv.Load \"Workgroup\" %wtot_p : f32\n"
      << "          %car_old = spirv.Load \"Function\" %v_car : f32\n";
  b215::emit_lse_op(out, "pre0", "%car_old", "%wpre", "%pre0");
  b215::emit_lse_op(out, "pre", "%pre0", "%w_excl", "%pre");
  b215::emit_lse_op(out, "y0", "%pre", "%x0", "%y0");
  b215::emit_lse_op(out, "y1", "%pre", "%p1_v", "%y1");
  b215::emit_lse_op(out, "y2", "%pre", "%p2_v", "%y2");
  b215::emit_lse_op(out, "y3", "%pre", "%p3_v", "%y3");
  b215::emit_lse_op(out, "carn", "%car_old", "%wtot", "%car_new");
  out << "          spirv.Store \"Function\" %v_car, %car_new : f32\n"
      // Store 4 outputs (16B v4f / 8B v2i fast path, or guarded scalar tail)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %v4_go, ^st_v4, ^st_sc\n"
      << "          ^st_v4:\n"
      << "            %dp0 = spirv.IAdd %d_base, %loc : i32\n"
      << "            %dvi = spirv.ShiftRightLogical %dp0, %c2 : i32, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^sv_f32, ^sv_16\n"
      << "            ^sv_f32:\n"
      << "              %svfv = spirv.CompositeConstruct %y0, %y1, %y2, %y3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %svfp = spirv.AccessChain %b0_v4f[%c0, %dvi] : " << b215::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %svfp, %svfv : vector<4xf32>\n"
      << "              spirv.Branch ^sv_d\n"
      << "            ^sv_16:\n"
      << "              %svhp = spirv.AccessChain %b0_v2i[%c0, %dvi] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_bf, ^sv_bf, ^sv_f16\n"
      << "              ^sv_bf:\n";
  b215::emit_pack_2f_i32(out, "svb0", 1, "%y0", "%y1", "%svbw0");
  b215::emit_pack_2f_i32(out, "svb1", 1, "%y2", "%y3", "%svbw1");
  out << "                %svbv = spirv.CompositeConstruct %svbw0, %svbw1 : (i32, i32) -> vector<2xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %svhp, %svbv : vector<2xi32>\n"
      << "                spirv.Branch ^sv_16d\n"
      << "              ^sv_f16:\n";
  b215::emit_pack_2f_i32(out, "svh0", 2, "%y0", "%y1", "%svhw0");
  b215::emit_pack_2f_i32(out, "svh1", 2, "%y2", "%y3", "%svhw1");
  out << "                %svhv = spirv.CompositeConstruct %svhw0, %svhw1 : (i32, i32) -> vector<2xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %svhp, %svhv : vector<2xi32>\n"
      << "                spirv.Branch ^sv_16d\n"
      << "              ^sv_16d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^sv_d\n"
      << "            ^sv_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^st_d\n"
      << "          ^st_sc:\n";
  for (int q = 0; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "            %sq_" << qs << " = spirv.IAdd %loc, %c" << q << " : i32\n"
        << "            %sok_" << qs << " = spirv.ULessThan %sq_" << qs << ", %seg_len : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %sok_" << qs << ", ^ssg_" << qs << ", ^ssd_" << qs
        << "\n"
        << "            ^ssg_" << qs << ":\n"
        << "              %ssp_" << qs << " = spirv.IAdd %d_base, %sq_" << qs << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^ssf_" << qs << ", ^ssh_" << qs << "\n"
        << "              ^ssf_" << qs << ":\n";
    b215::emit_store_f32_dt(out, "ssf" + qs, 0, "%b0_f32", "%b0_i16", "%ssp_" + qs, "%y" + qs);
    out << "                spirv.Branch ^ssfd_" << qs << "\n"
        << "              ^ssh_" << qs << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_bf, ^ssb_" << qs << ", ^ssh2_" << qs
        << "\n"
        << "                ^ssb_" << qs << ":\n";
    b215::emit_store_f32_dt(out, "ssb" + qs, 1, "%b0_f32", "%b0_i16", "%ssp_" + qs, "%y" + qs);
    out << "                  spirv.Branch ^ss16d_" << qs << "\n"
        << "                ^ssh2_" << qs << ":\n";
    b215::emit_store_f32_dt(out, "ssh" + qs, 2, "%b0_f32", "%b0_i16", "%ssp_" + qs, "%y" + qs);
    out << "                  spirv.Branch ^ss16d_" << qs << "\n"
        << "                ^ss16d_" << qs << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ssfd_" << qs << "\n"
        << "              ^ssfd_" << qs << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ssd_" << qs << "\n"
        << "            ^ssd_" << qs << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.Branch ^st_d\n"
      << "          ^st_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %cbn = spirv.IAdd %cb, %c512 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %cbn : i32\n"
      << "          spirv.Branch ^ch_h\n"
      << "        ^ch_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sc_done\n"
      << "      ^sc_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // sub_mode 1 (`multi_wg_tile_reduce`) & sub_mode 3 (`strided_inner`)
      // =======================================================================
      << "    ^sm13:\n"
      << "      %is_s1 = spirv.IEqual %sub_mode, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s1, ^sm1_red, ^sm3_str\n"
      // --- sub_mode 1: multi-WG tile total LSE reduction (writes f32 tile_totals[wid]) ---
      << "      ^sm1_red:\n"
      << "        %r1_st = spirv.IMul %wid, %cols : i32\n"
      << "        %r1_ok = spirv.ULessThan %r1_st, %rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %r1_ok, ^r1_go, ^r1_done\n"
      << "        ^r1_go:\n"
      << "          %r1_rem = spirv.ISub %rows, %r1_st : i32\n"
      << "          %r1_clt = spirv.ULessThan %cols, %r1_rem : i32\n"
      << "          %r1_len = spirv.Select %r1_clt, %cols, %r1_rem : i1, i32\n"
      << "          %r1_a4 = spirv.BitwiseAnd %r1_st, %c3 : i32\n"
      << "          %r1_az = spirv.IEqual %r1_a4, %c0 : i32\n"
      << "          %r1_vok = spirv.LogicalAnd %vec4_ok, %r1_az : i1\n"
      << "          spirv.Store \"Function\" %v_acc, %neg_inf : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %r1_vok, ^r1_vec, ^r1_sc\n"
      << "          ^r1_vec:\n"
      << "            %r1_vc = spirv.ShiftRightLogical %r1_len, %c2 : i32, i32\n"
      << "            %r1_vb = spirv.ShiftRightLogical %r1_st, %c2 : i32, i32\n"
      << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^r1vh\n"
      << "            ^r1vh:\n"
      << "              %r1vi = spirv.Load \"Function\" %v_k : i32\n"
      << "              %r1vc = spirv.ULessThan %r1vi, %r1_vc : i32\n"
      << "              spirv.BranchConditional %r1vc, ^r1vb, ^r1ve\n"
      << "            ^r1vb:\n"
      << "              %r1vp = spirv.IAdd %r1_vb, %r1vi : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_f32, ^r1vf, ^r1vh16\n"
      << "              ^r1vf:\n"
      << "                %r1fp = spirv.AccessChain %b1_v4f[%c0, %r1vp] : " << b215::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %r1fv = spirv.Load \"StorageBuffer\" %r1fp : vector<4xf32>\n";
  for (int q = 0; q < 4; ++q) {
    out << "                %r1fe" << q << " = spirv.CompositeExtract %r1fv[" << q
        << " : i32] : vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_x" << q << ", %r1fe" << q << " : f32\n";
  }
  out << "                spirv.Branch ^r1vd\n"
      << "              ^r1vh16:\n"
      << "                %r1hp = spirv.AccessChain %b1_v2i[%c0, %r1vp] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %r1hv = spirv.Load \"StorageBuffer\" %r1hp : vector<2xi32>\n"
      << "                %r1w0 = spirv.CompositeExtract %r1hv[0 : i32] : vector<2xi32>\n"
      << "                %r1w1 = spirv.CompositeExtract %r1hv[1 : i32] : vector<2xi32>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_bf, ^r1vbf, ^r1vf16\n"
      << "                ^r1vbf:\n";
  b215::emit_unpack_i32_2f(out, "r1b0", 1, "%r1w0", "%r1b_0", "%r1b_1");
  b215::emit_unpack_i32_2f(out, "r1b1", 1, "%r1w1", "%r1b_2", "%r1b_3");
  for (int q = 0; q < 4; ++q) {
    out << "                  spirv.Store \"Function\" %v_x" << q << ", %r1b_" << q << " : f32\n";
  }
  out << "                  spirv.Branch ^r1v16d\n"
      << "                ^r1vf16:\n";
  b215::emit_unpack_i32_2f(out, "r1h0", 2, "%r1w0", "%r1h_0", "%r1h_1");
  b215::emit_unpack_i32_2f(out, "r1h1", 2, "%r1w1", "%r1h_2", "%r1h_3");
  for (int q = 0; q < 4; ++q) {
    out << "                  spirv.Store \"Function\" %v_x" << q << ", %r1h_" << q << " : f32\n";
  }
  out << "                  spirv.Branch ^r1v16d\n"
      << "                ^r1v16d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^r1vd\n"
      << "              ^r1vd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %r1e0 = spirv.Load \"Function\" %v_x0 : f32\n"
      << "              %r1e1 = spirv.Load \"Function\" %v_x1 : f32\n"
      << "              %r1e2 = spirv.Load \"Function\" %v_x2 : f32\n"
      << "              %r1e3 = spirv.Load \"Function\" %v_x3 : f32\n"
      << "              %r1ac0 = spirv.Load \"Function\" %v_acc : f32\n";
  b215::emit_lse_op(out, "r1a", "%r1e0", "%r1e1", "%r1p01");
  b215::emit_lse_op(out, "r1b", "%r1e2", "%r1e3", "%r1p23");
  b215::emit_lse_op(out, "r1c", "%r1p01", "%r1p23", "%r1p4");
  b215::emit_lse_op(out, "r1d", "%r1ac0", "%r1p4", "%r1ac1");
  out << "              spirv.Store \"Function\" %v_acc, %r1ac1 : f32\n"
      << "              %r1vn = spirv.IAdd %r1vi, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %r1vn : i32\n"
      << "              spirv.Branch ^r1vh\n"
      << "            ^r1ve:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %r1tb = spirv.ShiftLeftLogical %r1_vc, %c2 : i32, i32\n"
      << "            %r1tk = spirv.IAdd %r1tb, %tid : i32\n"
      << "            %r1tok = spirv.ULessThan %r1tk, %r1_len : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %r1tok, ^r1tg, ^r1td\n"
      << "            ^r1tg:\n"
      << "              %r1tp = spirv.IAdd %r1_st, %r1tk : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_f32, ^r1tf, ^r1th\n"
      << "              ^r1tf:\n";
  b215::emit_load_f32_dt(out, "r1tf", 0, "%b1_f32", "%b1_i16", "%r1tp", "%r1tfv");
  out << "                spirv.Store \"Function\" %v_x0, %r1tfv : f32\n"
      << "                spirv.Branch ^r1tfd\n"
      << "              ^r1th:\n";
  b215::emit_load_f32_dt(out, "r1tb", 1, "%b1_f32", "%b1_i16", "%r1tp", "%r1tbv");
  b215::emit_load_f32_dt(out, "r1th", 2, "%b1_f32", "%b1_i16", "%r1tp", "%r1thv");
  out << "                %r1t16 = spirv.Select %dt_bf, %r1tbv, %r1thv : i1, f32\n"
      << "                spirv.Store \"Function\" %v_x0, %r1t16 : f32\n"
      << "                spirv.Branch ^r1tfd\n"
      << "              ^r1tfd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %r1tv = spirv.Load \"Function\" %v_x0 : f32\n"
      << "              %r1ta = spirv.Load \"Function\" %v_acc : f32\n";
  b215::emit_lse_op(out, "r1t", "%r1ta", "%r1tv", "%r1tn");
  out << "              spirv.Store \"Function\" %v_acc, %r1tn : f32\n"
      << "              spirv.Branch ^r1td\n"
      << "            ^r1td:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r1_ldd\n"
      << "          ^r1_sc:\n"
      << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^r1sh\n"
      << "            ^r1sh:\n"
      << "              %r1sk = spirv.Load \"Function\" %v_k : i32\n"
      << "              %r1sc = spirv.ULessThan %r1sk, %r1_len : i32\n"
      << "              spirv.BranchConditional %r1sc, ^r1sb, ^r1se\n"
      << "            ^r1sb:\n"
      << "              %r1sp = spirv.IAdd %r1_st, %r1sk : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_f32, ^r1sf, ^r1sh16\n"
      << "              ^r1sf:\n";
  b215::emit_load_f32_dt(out, "r1sf", 0, "%b1_f32", "%b1_i16", "%r1sp", "%r1sfv");
  out << "                spirv.Store \"Function\" %v_x0, %r1sfv : f32\n"
      << "                spirv.Branch ^r1sfd\n"
      << "              ^r1sh16:\n";
  b215::emit_load_f32_dt(out, "r1sb", 1, "%b1_f32", "%b1_i16", "%r1sp", "%r1sbv");
  b215::emit_load_f32_dt(out, "r1sh", 2, "%b1_f32", "%b1_i16", "%r1sp", "%r1shv");
  out << "                %r1s16 = spirv.Select %dt_bf, %r1sbv, %r1shv : i1, f32\n"
      << "                spirv.Store \"Function\" %v_x0, %r1s16 : f32\n"
      << "                spirv.Branch ^r1sfd\n"
      << "              ^r1sfd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %r1sv = spirv.Load \"Function\" %v_x0 : f32\n"
      << "              %r1sa = spirv.Load \"Function\" %v_acc : f32\n";
  b215::emit_lse_op(out, "r1s", "%r1sa", "%r1sv", "%r1sn0");
  out << "              spirv.Store \"Function\" %v_acc, %r1sn0 : f32\n"
      << "              %r1skn = spirv.IAdd %r1sk, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %r1skn : i32\n"
      << "              spirv.Branch ^r1sh\n"
      << "            ^r1se:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r1_ldd\n"
      << "          ^r1_ldd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  // Wave32/64 ShuffleXor LSE reduction + 64B LDS -> arg0_f32[wid]
  const char* const xmasks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int s = 0; s < 5; ++s) {
    const std::string st = "r1x" + std::to_string(s);
    out << "          %a_" << st << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "          %s_" << st << " = spirv.GroupNonUniformShuffleXor <Subgroup> %a_" << st << ", "
        << xmasks[s] << " : f32, i32\n";
    b215::emit_lse_op(out, st, "%a_" + st, "%s_" + st, "%n_" + st);
    out << "          spirv.Store \"Function\" %v_acc, %n_" << st << " : f32\n";
  }
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is64, ^r1x64, ^r1x64d\n"
      << "          ^r1x64:\n"
      << "            %a_r1x5 = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %s_r1x5 = spirv.GroupNonUniformShuffleXor <Subgroup> %a_r1x5, %c32 : f32, i32\n";
  b215::emit_lse_op(out, "r1x5", "%a_r1x5", "%s_r1x5", "%n_r1x5");
  out << "            spirv.Store \"Function\" %v_acc, %n_r1x5 : f32\n"
      << "            spirv.Branch ^r1x64d\n"
      << "          ^r1x64d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %r1_ln0 = spirv.IEqual %lane, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %r1_ln0, ^r1sw, ^r1swd\n"
      << "          ^r1sw:\n"
      << "            %r1wv = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %r1wp = spirv.AccessChain %shWarp[%warp] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            spirv.Store \"Workgroup\" %r1wp, %r1wv : f32\n"
      << "            spirv.Branch ^r1swd\n"
      << "          ^r1swd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %r1_t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %r1_t0, ^r1f0, ^r1f0d\n"
      << "          ^r1f0:\n"
      << "            %r1p0 = spirv.AccessChain %shWarp[%c0] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %r1p1 = spirv.AccessChain %shWarp[%c1] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "            %r1v0 = spirv.Load \"Workgroup\" %r1p0 : f32\n"
      << "            %r1v1 = spirv.Load \"Workgroup\" %r1p1 : f32\n";
  b215::emit_lse_op(out, "r1f01", "%r1v0", "%r1v1", "%r1f01");
  out << "            spirv.Store \"Function\" %v_acc, %r1f01 : f32\n"
      << "            %r1_n64 = spirv.LogicalNot %is64 : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %r1_n64, ^r1f23, ^r1f23d\n"
      << "            ^r1f23:\n"
      << "              %r1p2 = spirv.AccessChain %shWarp[%c2] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "              %r1p3 = spirv.AccessChain %shWarp[%c3] : " << wgW << ", i32 -> "
      << b215::kPWgF32 << "\n"
      << "              %r1v2 = spirv.Load \"Workgroup\" %r1p2 : f32\n"
      << "              %r1v3 = spirv.Load \"Workgroup\" %r1p3 : f32\n";
  b215::emit_lse_op(out, "r1f23", "%r1v2", "%r1v3", "%r1f23");
  b215::emit_lse_op(out, "r1f03", "%r1f01", "%r1f23", "%r1f03");
  out << "              spirv.Store \"Function\" %v_acc, %r1f03 : f32\n"
      << "              spirv.Branch ^r1f23d\n"
      << "            ^r1f23d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %r1_res = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %r1_op = spirv.AccessChain %b0_f32[%c0, %wid] : " << b215::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %r1_op, %r1_res : f32\n"
      << "            spirv.Branch ^r1f0d\n"
      << "          ^r1f0d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^r1_done\n"
      << "        ^r1_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sm13_d\n"
      // --- sub_mode 3: strided_inner ([outer, cols, inner], coalesced across inner!) ---
      << "      ^sm3_str:\n"
      << "        %s3_ok0 = spirv.ULessThan %gidx, %rows : i32\n"
      << "        %s3_ok1 = spirv.UGreaterThan %cols, %c0 : i32\n"
      << "        %s3_ok = spirv.LogicalAnd %s3_ok0, %s3_ok1 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s3_ok, ^s3_go, ^s3_done\n"
      << "        ^s3_go:\n"
      << "          %s3_inz = spirv.IEqual %p6, %c0 : i32\n"
      << "          %s3_in = spirv.Select %s3_inz, %c1, %p6 : i1, i32\n";
  b215::emit_divmod_fast(out, "l3", "%gidx", "%s3_in", "%s3_o", "%s3_i");
  out << "          %s3_osd = spirv.IMul %cols, %s3_in : i32\n"
      << "          %s3_snz = spirv.INotEqual %p7, %c0 : i32\n"
      << "          %s3_sos = spirv.Select %s3_snz, %p7, %s3_osd : i1, i32\n"
      << "          %s3_dnz = spirv.INotEqual %p8, %c0 : i32\n"
      << "          %s3_dos = spirv.Select %s3_dnz, %p8, %s3_osd : i1, i32\n"
      << "          %s3_so0 = spirv.IMul %s3_o, %s3_sos : i32\n"
      << "          %s3_sb = spirv.IAdd %s3_so0, %s3_i : i32\n"
      << "          %s3_do0 = spirv.IMul %s3_o, %s3_dos : i32\n"
      << "          %s3_do1 = spirv.IAdd %dst_off, %s3_do0 : i32\n"
      << "          %s3_db = spirv.IAdd %s3_do1, %s3_i : i32\n"
      << "          spirv.Store \"Function\" %v_acc, %neg_inf : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^s3f, ^s3h\n";
  auto emit_s3_lse = [&](const std::string& st, int dt_c) {
    out << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^" << st << "h\n"
        << "            ^" << st << "h:\n"
        << "              %" << st << "j = spirv.Load \"Function\" %v_k : i32\n"
        << "              %" << st << "c = spirv.ULessThan %" << st << "j, %cols : i32\n"
        << "              spirv.BranchConditional %" << st << "c, ^" << st << "b, ^" << st << "e\n"
        << "            ^" << st << "b:\n"
        << "              %" << st << "ji = spirv.IMul %" << st << "j, %s3_in : i32\n"
        << "              %" << st << "sp = spirv.IAdd %s3_sb, %" << st << "ji : i32\n"
        << "              %" << st << "dp = spirv.IAdd %s3_db, %" << st << "ji : i32\n";
    b215::emit_load_f32_dt(out, st + "l", dt_c, "%b1_f32", "%b1_i16", "%" + st + "sp",
                           "%" + st + "x");
    out << "              %" << st << "a = spirv.Load \"Function\" %v_acc : f32\n"
        << "              %" << st << "fst = spirv.IEqual %" << st << "j, %c0 : i32\n";
    b215::emit_lse_op(out, st + "o", "%" + st + "a", "%" + st + "x", "%" + st + "cb");
    out << "              %" << st << "nf = spirv.Select %" << st << "fst, %" << st << "x, %" << st
        << "cb : i1, f32\n"
        << "              spirv.Store \"Function\" %v_acc, %" << st << "nf : f32\n";
    b215::emit_store_f32_dt(out, st + "s", dt_c, "%b0_f32", "%b0_i16", "%" + st + "dp",
                            "%" + st + "nf");
    out << "              %" << st << "jn = spirv.IAdd %" << st << "j, %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %" << st << "jn : i32\n"
        << "              spirv.Branch ^" << st << "h\n"
        << "            ^" << st << "e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "          ^s3f:\n";
  emit_s3_lse("l3f", 0);
  out << "            spirv.Branch ^s3dtd\n"
      << "          ^s3h:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^s3b, ^s3f16\n"
      << "            ^s3b:\n";
  emit_s3_lse("l3b", 1);
  out << "              spirv.Branch ^s316d\n"
      << "            ^s3f16:\n";
  emit_s3_lse("l3h", 2);
  out << "              spirv.Branch ^s316d\n"
      << "            ^s316d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3dtd\n"
      << "          ^s3dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s3_done\n"
      << "        ^s3_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sm13_d\n"
      << "      ^sm13_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shWarp, "
      << "@arg0_f32, @arg0, @arg0_v4f, @arg0_v2i, "
      << "@arg1_f32, @arg1, @arg1_v4f, @arg1_v2i, @arg2";
  for (std::size_t i = 3U; i < 10U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #212: `metaflux_general_diag_tri_repeat`
//   10 params = 2 SSBO (arg0 W dst, arg1 R src) + 8 PushConstant (32 B),
//   4,096 B LDS (`@shCum[1024 x i32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b215_diag_tri_repeat_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgCum = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, Int8, StorageBuffer16BitAccess, StorageBuffer8BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, SPV_KHR_8bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shCum : " << wgCum << "\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2 bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2 bind(0, 1) {non_writable} : " << b215::kSbV2I32 << "\n";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_imax = spirv.Constant 2147483647 : i32\n"
      << "    %z_i8 = spirv.Constant 0 : i8\n"
      << "    %z_i16 = spirv.Constant 0 : i16\n"
      << "    %z_v2 = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_v4 = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %eight_f = spirv.Constant 8.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %shCum = spirv.mlir.addressof @shCum : " << wgCum << "\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b215::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b215::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0 : " << b215::kSbI32Arr << "\n"
      << "    %b0_v2 = spirv.mlir.addressof @arg0_v2 : " << b215::kSbV2I32 << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << b215::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b215::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b215::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1 : " << b215::kSbI32Arr << "\n"
      << "    %b1_v2 = spirv.mlir.addressof @arg1_v2 : " << b215::kSbV2I32 << "\n";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << "    %p" << i << " = spirv.mlir.addressof @arg" << i << " : " << b215::kSbI32 << "\n"
        << "    %p" << i << "_0 = spirv.AccessChain %p" << i << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %a" << i << " = spirv.Load \"StorageBuffer\" %p" << i << "_0 : i32\n";
  }

  out << "    %eb = spirv.BitwiseAnd %a3, %c3 : i32\n"
      << "    %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "    %eb1 = spirv.IEqual %eb, %c1 : i32\n"
      << "    %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %a3, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c3 : i32\n"
      << "    %op_lt2 = spirv.ULessThan %op, %c2 : i32\n"
      << "    %oi_sh = spirv.ShiftRightLogical %a3, %c4 : i32, i32\n"
      << "    %oi_b = spirv.BitwiseAnd %oi_sh, %c1 : i32\n"
      << "    %out_i32 = spirv.INotEqual %oi_b, %c0 : i32\n"
      << "    %ii_sh = spirv.ShiftRightLogical %a3, %c5 : i32, i32\n"
      << "    %ii_b = spirv.BitwiseAnd %ii_sh, %c1 : i32\n"
      << "    %in_i32 = spirv.INotEqual %ii_b, %c0 : i32\n"
      << "    %tu_sh = spirv.ShiftRightLogical %a3, %c6 : i32, i32\n"
      << "    %tu_b = spirv.BitwiseAnd %tu_sh, %c1 : i32\n"
      << "    %is_triu = spirv.INotEqual %tu_b, %c0 : i32\n"
      << "    %v4_sh = spirv.ShiftRightLogical %a3, %c7 : i32, i32\n"
      << "    %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "    %vec4_ok = spirv.INotEqual %v4_b, %c0 : i32\n";

  // Helper: write one element for diag_1d2d (hit ? src[si] : 0) across 1B/2B/4B/8B.
  auto emit_diag_write = [&](const std::string& t, const std::string& di, const std::string& si,
                             const std::string& hit) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %eb2, ^dw4_" << t << ", ^dwn4_" << t << "\n"
        << "            ^dw4_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_lo, %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional " << hit << ", ^dw4l_" << t << ", ^dw4d_" << t
        << "\n"
        << "              ^dw4l_" << t << ":\n"
        << "                %s4p_" << t << " = spirv.AccessChain %b1_i32[%c0, " << si
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %s4v_" << t << " = spirv.Load \"StorageBuffer\" %s4p_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_lo, %s4v_" << t << " : i32\n"
        << "                spirv.Branch ^dw4d_" << t << "\n"
        << "              ^dw4d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %w4v_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "              %d4p_" << t << " = spirv.AccessChain %b0_i32[%c0, " << di
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %d4p_" << t << ", %w4v_" << t << " : i32\n"
        << "              spirv.Branch ^dwd_" << t << "\n"
        << "            ^dwn4_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %eb1, ^dw2_" << t << ", ^dw18_" << t << "\n"
        << "              ^dw2_" << t << ":\n"
        << "                %d2p_" << t << " = spirv.AccessChain %b0_i16[%c0, " << di
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional " << hit << ", ^dw2l_" << t << ", ^dw2z_" << t
        << "\n"
        << "                ^dw2l_" << t << ":\n"
        << "                  %s2p_" << t << " = spirv.AccessChain %b1_i16[%c0, " << si
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                  %s2v_" << t << " = spirv.Load \"StorageBuffer\" %s2p_" << t
        << " : i16\n"
        << "                  spirv.Store \"StorageBuffer\" %d2p_" << t << ", %s2v_" << t
        << " : i16\n"
        << "                  spirv.Branch ^dw2d_" << t << "\n"
        << "                ^dw2z_" << t << ":\n"
        << "                  spirv.Store \"StorageBuffer\" %d2p_" << t << ", %z_i16 : i16\n"
        << "                  spirv.Branch ^dw2d_" << t << "\n"
        << "                ^dw2d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^dw18d_" << t << "\n"
        << "              ^dw18_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eb0, ^dw1_" << t << ", ^dw8_" << t << "\n"
        << "                ^dw1_" << t << ":\n"
        << "                  %d1p_" << t << " = spirv.AccessChain %b0_i8[%c0, " << di
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional " << hit << ", ^dw1l_" << t << ", ^dw1z_"
        << t << "\n"
        << "                  ^dw1l_" << t << ":\n"
        << "                    %s1p_" << t << " = spirv.AccessChain %b1_i8[%c0, " << si
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                    %s1v_" << t << " = spirv.Load \"StorageBuffer\" %s1p_" << t
        << " : i8\n"
        << "                    spirv.Store \"StorageBuffer\" %d1p_" << t << ", %s1v_" << t
        << " : i8\n"
        << "                    spirv.Branch ^dw1d_" << t << "\n"
        << "                  ^dw1z_" << t << ":\n"
        << "                    spirv.Store \"StorageBuffer\" %d1p_" << t << ", %z_i8 : i8\n"
        << "                    spirv.Branch ^dw1d_" << t << "\n"
        << "                  ^dw1d_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^dw18dd_" << t << "\n"
        << "                ^dw8_" << t << ":\n"
        << "                  %d8p_" << t << " = spirv.AccessChain %b0_v2[%c0, " << di
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional " << hit << ", ^dw8l_" << t << ", ^dw8z_"
        << t << "\n"
        << "                  ^dw8l_" << t << ":\n"
        << "                    %s8p_" << t << " = spirv.AccessChain %b1_v2[%c0, " << si
        << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                    %s8v_" << t << " = spirv.Load \"StorageBuffer\" %s8p_" << t
        << " : vector<2xi32>\n"
        << "                    spirv.Store \"StorageBuffer\" %d8p_" << t << ", %s8v_" << t
        << " : vector<2xi32>\n"
        << "                    spirv.Branch ^dw8d_" << t << "\n"
        << "                  ^dw8z_" << t << ":\n"
        << "                    spirv.Store \"StorageBuffer\" %d8p_" << t
        << ", %z_v2 : vector<2xi32>\n"
        << "                    spirv.Branch ^dw8d_" << t << "\n"
        << "                  ^dw8d_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^dw18dd_" << t << "\n"
        << "                ^dw18dd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^dw18d_" << t << "\n"
        << "              ^dw18d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dwd_" << t << "\n"
        << "            ^dwd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: exact tril/triu quadratic root + integer refine at position `pos` -> (%v_rr, %v_cc).
  auto emit_tri_pos = [&](const std::string& t, const std::string& pos) {
    out << "            %csz_" << t << " = spirv.IEqual %a6, %c0 : i32\n"
        << "            %cs_" << t << " = spirv.Select %csz_" << t << ", %c1, %a6 : i1, i32\n"
        << "            %mfz_" << t << " = spirv.IEqual %a5, %c0 : i32\n"
        << "            %mfs_" << t << " = spirv.Select %mfz_" << t << ", %c1, %a5 : i1, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_triu, ^tu_" << t << ", ^tl_" << t << "\n"
        // tril_indices
        << "            ^tl_" << t << ":\n"
        << "              %lin_" << t << " = spirv.ULessThan " << pos << ", %a7 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %lin_" << t << ", ^tlt_" << t << ", ^tlr_" << t
        << "\n"
        << "              ^tlt_" << t << ":\n"
        << "                %lmf_" << t << " = spirv.ConvertUToF %a5 : i32 to f32\n"
        << "                %lif_" << t << " = spirv.ConvertUToF " << pos << " : i32 to f32\n"
        << "                %l2m_" << t << " = spirv.FMul %two_f, %lmf_" << t << " : f32\n"
        << "                %lbf_" << t << " = spirv.FSub %l2m_" << t << ", %one_f : f32\n"
        << "                %lb2_" << t << " = spirv.FMul %lbf_" << t << ", %lbf_" << t << " : f32\n"
        << "                %l8i_" << t << " = spirv.FMul %eight_f, %lif_" << t << " : f32\n"
        << "                %ldc_" << t << " = spirv.FAdd %lb2_" << t << ", %l8i_" << t << " : f32\n"
        << "                %lsq_" << t << " = spirv.GL.Sqrt %ldc_" << t << " : f32\n"
        << "                %lnm_" << t << " = spirv.FSub %lsq_" << t << ", %lbf_" << t << " : f32\n"
        << "                %lk0f_" << t << " = spirv.FMul %lnm_" << t << ", %half_f : f32\n"
        << "                %lkf_" << t << " = spirv.GL.FMax %lk0f_" << t << ", %z_f : f32\n"
        << "                %lk0_" << t << " = spirv.ConvertFToU %lkf_" << t << " : f32 to i32\n"
        << "                spirv.Store \"Function\" %v_lo, %lk0_" << t << " : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^tldh_" << t << "\n"
        << "                ^tldh_" << t << ":\n"
        << "                  %dk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                  %dg0_" << t << " = spirv.UGreaterThan %dk_" << t << ", %c0 : i32\n"
        << "                  %dkm_" << t << " = spirv.ISub %dk_" << t << ", %c1 : i32\n"
        << "                  %do_" << t << " = spirv.BitwiseAnd %dk_" << t << ", %c1 : i32\n"
        << "                  %dio_" << t << " = spirv.INotEqual %do_" << t << ", %c0 : i32\n"
        << "                  %dkh_" << t << " = spirv.ShiftRightLogical %dk_" << t
        << ", %c1 : i32, i32\n"
        << "                  %dmh_" << t << " = spirv.ShiftRightLogical %dkm_" << t
        << ", %c1 : i32, i32\n"
        << "                  %da_" << t << " = spirv.Select %dio_" << t << ", %dk_" << t << ", %dkh_"
        << t << " : i1, i32\n"
        << "                  %db_" << t << " = spirv.Select %dio_" << t << ", %dmh_" << t
        << ", %dkm_" << t << " : i1, i32\n"
        << "                  %dt0_" << t << " = spirv.IMul %dk_" << t << ", %a5 : i32\n"
        << "                  %dt1_" << t << " = spirv.IMul %da_" << t << ", %db_" << t << " : i32\n"
        << "                  %dtr_" << t << " = spirv.IAdd %dt0_" << t << ", %dt1_" << t << " : i32\n"
        << "                  %dgt_" << t << " = spirv.UGreaterThan %dtr_" << t << ", " << pos
        << " : i32\n"
        << "                  %dgo_" << t << " = spirv.LogicalAnd %dg0_" << t << ", %dgt_" << t
        << " : i1\n"
        << "                  spirv.BranchConditional %dgo_" << t << ", ^tldb_" << t << ", ^tlde_"
        << t << "\n"
        << "                ^tldb_" << t << ":\n"
        << "                  spirv.Store \"Function\" %v_lo, %dkm_" << t << " : i32\n"
        << "                  spirv.Branch ^tldh_" << t << "\n"
        << "                ^tlde_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^tluh_" << t << "\n"
        << "                ^tluh_" << t << ":\n"
        << "                  %uk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                  %ukp_" << t << " = spirv.IAdd %uk_" << t << ", %c1 : i32\n"
        << "                  %uo_" << t << " = spirv.BitwiseAnd %ukp_" << t << ", %c1 : i32\n"
        << "                  %uio_" << t << " = spirv.INotEqual %uo_" << t << ", %c0 : i32\n"
        << "                  %ukh_" << t << " = spirv.ShiftRightLogical %ukp_" << t
        << ", %c1 : i32, i32\n"
        << "                  %umh_" << t << " = spirv.ShiftRightLogical %uk_" << t
        << ", %c1 : i32, i32\n"
        << "                  %ua_" << t << " = spirv.Select %uio_" << t << ", %ukp_" << t
        << ", %ukh_" << t << " : i1, i32\n"
        << "                  %ub_" << t << " = spirv.Select %uio_" << t << ", %umh_" << t << ", %uk_"
        << t << " : i1, i32\n"
        << "                  %ut0_" << t << " = spirv.IMul %ukp_" << t << ", %a5 : i32\n"
        << "                  %ut1_" << t << " = spirv.IMul %ua_" << t << ", %ub_" << t << " : i32\n"
        << "                  %utr_" << t << " = spirv.IAdd %ut0_" << t << ", %ut1_" << t << " : i32\n"
        << "                  %ule_" << t << " = spirv.ULessThanEqual %utr_" << t << ", " << pos
        << " : i32\n"
        << "                  spirv.BranchConditional %ule_" << t << ", ^tlub_" << t << ", ^tlue_"
        << t << "\n"
        << "                ^tlub_" << t << ":\n"
        << "                  spirv.Store \"Function\" %v_lo, %ukp_" << t << " : i32\n"
        << "                  spirv.Branch ^tluh_" << t << "\n"
        << "                ^tlue_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %fk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                %fkm_" << t << " = spirv.ISub %fk_" << t << ", %c1 : i32\n"
        << "                %fo_" << t << " = spirv.BitwiseAnd %fk_" << t << ", %c1 : i32\n"
        << "                %fio_" << t << " = spirv.INotEqual %fo_" << t << ", %c0 : i32\n"
        << "                %fkh_" << t << " = spirv.ShiftRightLogical %fk_" << t
        << ", %c1 : i32, i32\n"
        << "                %fmh_" << t << " = spirv.ShiftRightLogical %fkm_" << t
        << ", %c1 : i32, i32\n"
        << "                %fa_" << t << " = spirv.Select %fio_" << t << ", %fk_" << t << ", %fkh_"
        << t << " : i1, i32\n"
        << "                %fb_" << t << " = spirv.Select %fio_" << t << ", %fmh_" << t << ", %fkm_"
        << t << " : i1, i32\n"
        << "                %ft0_" << t << " = spirv.IMul %fk_" << t << ", %a5 : i32\n"
        << "                %ft1_" << t << " = spirv.IMul %fa_" << t << ", %fb_" << t << " : i32\n"
        << "                %ftr_" << t << " = spirv.IAdd %ft0_" << t << ", %ft1_" << t << " : i32\n"
        << "                %fr0_" << t << " = spirv.IAdd %a4, %fk_" << t << " : i32\n"
        << "                %fc0_" << t << " = spirv.ISub " << pos << ", %ftr_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_rr, %fr0_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_cc, %fc0_" << t << " : i32\n"
        << "                spirv.Branch ^tld_" << t << "\n"
        << "              ^tlr_" << t << ":\n"
        << "                %lrm_" << t << " = spirv.ISub " << pos << ", %a7 : i32\n"
        << "                %lrq_" << t << " = spirv.UDiv %lrm_" << t << ", %cs_" << t << " : i32\n"
        << "                %lrc_" << t << " = spirv.UMod %lrm_" << t << ", %cs_" << t << " : i32\n"
        << "                %lcm0_" << t << " = spirv.ISub %a6, %a5 : i32\n"
        << "                %lcm_" << t << " = spirv.IAdd %lcm0_" << t << ", %c1 : i32\n"
        << "                %lr1a_" << t << " = spirv.IAdd %a4, %lcm_" << t << " : i32\n"
        << "                %lr1_" << t << " = spirv.IAdd %lr1a_" << t << ", %lrq_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_rr, %lr1_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_cc, %lrc_" << t << " : i32\n"
        << "                spirv.Branch ^tld_" << t << "\n"
        << "              ^tld_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^trd_" << t << "\n"
        // triu_indices
        << "            ^tu_" << t << ":\n"
        << "              %uin_" << t << " = spirv.ULessThan " << pos << ", %a7 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %uin_" << t << ", ^tur_" << t << ", ^tut_" << t
        << "\n"
        << "              ^tur_" << t << ":\n"
        << "                %ur0_" << t << " = spirv.UDiv " << pos << ", %cs_" << t << " : i32\n"
        << "                %uc0_" << t << " = spirv.UMod " << pos << ", %cs_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_rr, %ur0_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_cc, %uc0_" << t << " : i32\n"
        << "                spirv.Branch ^tud_" << t << "\n"
        << "              ^tut_" << t << ":\n"
        << "                %urm_" << t << " = spirv.ISub " << pos << ", %a7 : i32\n"
        << "                %umf_" << t << " = spirv.ConvertUToF %a5 : i32 to f32\n"
        << "                %urf_" << t << " = spirv.ConvertUToF %urm_" << t << " : i32 to f32\n"
        << "                %u2m_" << t << " = spirv.FMul %two_f, %umf_" << t << " : f32\n"
        << "                %ubf_" << t << " = spirv.FAdd %u2m_" << t << ", %one_f : f32\n"
        << "                %ub2_" << t << " = spirv.FMul %ubf_" << t << ", %ubf_" << t << " : f32\n"
        << "                %u8r_" << t << " = spirv.FMul %eight_f, %urf_" << t << " : f32\n"
        << "                %ud0_" << t << " = spirv.FSub %ub2_" << t << ", %u8r_" << t << " : f32\n"
        << "                %udc_" << t << " = spirv.GL.FMax %ud0_" << t << ", %z_f : f32\n"
        << "                %usq_" << t << " = spirv.GL.Sqrt %udc_" << t << " : f32\n"
        << "                %unm_" << t << " = spirv.FSub %ubf_" << t << ", %usq_" << t << " : f32\n"
        << "                %uk0f_" << t << " = spirv.FMul %unm_" << t << ", %half_f : f32\n"
        << "                %ukf_" << t << " = spirv.GL.FMax %uk0f_" << t << ", %z_f : f32\n"
        << "                %uk0r_" << t << " = spirv.ConvertFToU %ukf_" << t << " : f32 to i32\n"
        << "                %umm1_" << t << " = spirv.ISub %mfs_" << t << ", %c1 : i32\n"
        << "                %ukgt_" << t << " = spirv.UGreaterThan %uk0r_" << t << ", %umm1_" << t
        << " : i32\n"
        << "                %uk0_" << t << " = spirv.Select %ukgt_" << t << ", %umm1_" << t
        << ", %uk0r_" << t << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_lo, %uk0_" << t << " : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^tudh_" << t << "\n"
        << "                ^tudh_" << t << ":\n"
        << "                  %udk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                  %udg0_" << t << " = spirv.UGreaterThan %udk_" << t << ", %c0 : i32\n"
        << "                  %udkm_" << t << " = spirv.ISub %udk_" << t << ", %c1 : i32\n"
        << "                  %udo_" << t << " = spirv.BitwiseAnd %udk_" << t << ", %c1 : i32\n"
        << "                  %udio_" << t << " = spirv.INotEqual %udo_" << t << ", %c0 : i32\n"
        << "                  %udkh_" << t << " = spirv.ShiftRightLogical %udk_" << t
        << ", %c1 : i32, i32\n"
        << "                  %udmh_" << t << " = spirv.ShiftRightLogical %udkm_" << t
        << ", %c1 : i32, i32\n"
        << "                  %uda_" << t << " = spirv.Select %udio_" << t << ", %udk_" << t
        << ", %udkh_" << t << " : i1, i32\n"
        << "                  %udb_" << t << " = spirv.Select %udio_" << t << ", %udmh_" << t
        << ", %udkm_" << t << " : i1, i32\n"
        << "                  %udt0_" << t << " = spirv.IMul %udk_" << t << ", %a5 : i32\n"
        << "                  %udt1_" << t << " = spirv.IMul %uda_" << t << ", %udb_" << t << " : i32\n"
        << "                  %udsk_" << t << " = spirv.ISub %udt0_" << t << ", %udt1_" << t
        << " : i32\n"
        << "                  %udgt_" << t << " = spirv.UGreaterThan %udsk_" << t << ", %urm_" << t
        << " : i32\n"
        << "                  %udgo_" << t << " = spirv.LogicalAnd %udg0_" << t << ", %udgt_" << t
        << " : i1\n"
        << "                  spirv.BranchConditional %udgo_" << t << ", ^tudb_" << t << ", ^tude_"
        << t << "\n"
        << "                ^tudb_" << t << ":\n"
        << "                  spirv.Store \"Function\" %v_lo, %udkm_" << t << " : i32\n"
        << "                  spirv.Branch ^tudh_" << t << "\n"
        << "                ^tude_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^tuuh_" << t << "\n"
        << "                ^tuuh_" << t << ":\n"
        << "                  %uuk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                  %uukp_" << t << " = spirv.IAdd %uuk_" << t << ", %c1 : i32\n"
        << "                  %uum_" << t << " = spirv.ULessThan %uukp_" << t << ", %a5 : i32\n"
        << "                  %uuo_" << t << " = spirv.BitwiseAnd %uukp_" << t << ", %c1 : i32\n"
        << "                  %uuio_" << t << " = spirv.INotEqual %uuo_" << t << ", %c0 : i32\n"
        << "                  %uukh_" << t << " = spirv.ShiftRightLogical %uukp_" << t
        << ", %c1 : i32, i32\n"
        << "                  %uumh_" << t << " = spirv.ShiftRightLogical %uuk_" << t
        << ", %c1 : i32, i32\n"
        << "                  %uua_" << t << " = spirv.Select %uuio_" << t << ", %uukp_" << t
        << ", %uukh_" << t << " : i1, i32\n"
        << "                  %uub_" << t << " = spirv.Select %uuio_" << t << ", %uumh_" << t
        << ", %uuk_" << t << " : i1, i32\n"
        << "                  %uut0_" << t << " = spirv.IMul %uukp_" << t << ", %a5 : i32\n"
        << "                  %uut1_" << t << " = spirv.IMul %uua_" << t << ", %uub_" << t << " : i32\n"
        << "                  %uusk_" << t << " = spirv.ISub %uut0_" << t << ", %uut1_" << t
        << " : i32\n"
        << "                  %uule_" << t << " = spirv.ULessThanEqual %uusk_" << t << ", %urm_" << t
        << " : i32\n"
        << "                  %uugo_" << t << " = spirv.LogicalAnd %uum_" << t << ", %uule_" << t
        << " : i1\n"
        << "                  spirv.BranchConditional %uugo_" << t << ", ^tuub_" << t << ", ^tuue_"
        << t << "\n"
        << "                ^tuub_" << t << ":\n"
        << "                  spirv.Store \"Function\" %v_lo, %uukp_" << t << " : i32\n"
        << "                  spirv.Branch ^tuuh_" << t << "\n"
        << "                ^tuue_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %ufk_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "                %ufkm_" << t << " = spirv.ISub %ufk_" << t << ", %c1 : i32\n"
        << "                %ufo_" << t << " = spirv.BitwiseAnd %ufk_" << t << ", %c1 : i32\n"
        << "                %ufio_" << t << " = spirv.INotEqual %ufo_" << t << ", %c0 : i32\n"
        << "                %ufkh_" << t << " = spirv.ShiftRightLogical %ufk_" << t
        << ", %c1 : i32, i32\n"
        << "                %ufmh_" << t << " = spirv.ShiftRightLogical %ufkm_" << t
        << ", %c1 : i32, i32\n"
        << "                %ufa_" << t << " = spirv.Select %ufio_" << t << ", %ufk_" << t
        << ", %ufkh_" << t << " : i1, i32\n"
        << "                %ufb_" << t << " = spirv.Select %ufio_" << t << ", %ufmh_" << t
        << ", %ufkm_" << t << " : i1, i32\n"
        << "                %uft0_" << t << " = spirv.IMul %ufk_" << t << ", %a5 : i32\n"
        << "                %uft1_" << t << " = spirv.IMul %ufa_" << t << ", %ufb_" << t << " : i32\n"
        << "                %ufsk_" << t << " = spirv.ISub %uft0_" << t << ", %uft1_" << t
        << " : i32\n"
        << "                %urr_" << t << " = spirv.UDiv %a7, %cs_" << t << " : i32\n"
        << "                %ur1_" << t << " = spirv.IAdd %urr_" << t << ", %ufk_" << t << " : i32\n"
        << "                %ucd0_" << t << " = spirv.ISub %urm_" << t << ", %ufsk_" << t << " : i32\n"
        << "                %ucd1_" << t << " = spirv.IAdd %ucd0_" << t << ", %a4 : i32\n"
        << "                %uc1_" << t << " = spirv.IAdd %ucd1_" << t << ", %ufk_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_rr, %ur1_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_cc, %uc1_" << t << " : i32\n"
        << "                spirv.Branch ^tud_" << t << "\n"
        << "              ^tud_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^trd_" << t << "\n"
        << "            ^trd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %op_lt2, ^op01_diag, ^op23_rt\n"
      // =======================================================================
      // op 0 (`diag_1d2d`) & op 1 (`diag_2d1d`): 1B/2B/4B/8B + vec4 zero-skip!
      // =======================================================================
      << "    ^op01_diag:\n"
      << "      %in_b01 = spirv.ULessThan %gidx, %a2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_b01, ^d01_go, ^d01_done\n"
      << "      ^d01_go:\n"
      << "        %is_op0 = spirv.IEqual %op, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_op0, ^op0_1d2d, ^op1_2d1d\n"
      << "        ^op0_1d2d:\n"
      << "          %sz_z = spirv.IEqual %a4, %c0 : i32\n"
      << "          %S = spirv.Select %sz_z, %c1, %a4 : i1, i32\n"
      << "          %kge0 = spirv.SGreaterThanEqual %a6, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vec4_ok, ^d0_v4, ^d0_sc\n"
      << "          ^d0_v4:\n"
      << "            %p0 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n";
  b215::emit_divmod_fast(out, "d0v", "%p0", "%S", "%v0_r", "%v0_c");
  out << "            %v0_c3 = spirv.IAdd %v0_c, %c3 : i32\n"
      << "            %v0_same = spirv.ULessThan %v0_c3, %S : i32\n"
      << "            %v0_chit = spirv.IAdd %v0_r, %a6 : i32\n"
      << "            %v0_lt = spirv.SLessThan %v0_chit, %v0_c : i32\n"
      << "            %v0_gt = spirv.SGreaterThan %v0_chit, %v0_c3 : i32\n"
      << "            %v0_miss = spirv.LogicalOr %v0_lt, %v0_gt : i1\n"
      << "            %v0_allz = spirv.LogicalAnd %v0_same, %v0_miss : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %v0_allz, ^d0_vz, ^d0_vhit\n"
      << "            ^d0_vz:\n"
      << "              %v0_do = spirv.ShiftRightLogical %a7, %c2 : i32, i32\n"
      << "              %v0_di = spirv.IAdd %v0_do, %gidx : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb2, ^dvz4, ^dvzn4\n"
      << "              ^dvz4:\n"
      << "                %zp4 = spirv.AccessChain %b0_v4[%c0, %v0_di] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %zp4, %z_v4 : vector<4xi32>\n"
      << "                spirv.Branch ^dvzd\n"
      << "              ^dvzn4:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %eb1, ^dvz2, ^dvz18\n"
      << "                ^dvz2:\n"
      << "                  %zp2 = spirv.AccessChain %b0_v2[%c0, %v0_di] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %zp2, %z_v2 : vector<2xi32>\n"
      << "                  spirv.Branch ^dvz18d\n"
      << "                ^dvz18:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %eb0, ^dvz1, ^dvz8\n"
      << "                  ^dvz1:\n"
      << "                    %zp1 = spirv.AccessChain %b0_i32[%c0, %v0_di] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %zp1, %c0 : i32\n"
      << "                    spirv.Branch ^dvz18dd\n"
      << "                  ^dvz8:\n"
      << "                    %z8i0 = spirv.ShiftLeftLogical %v0_di, %c1 : i32, i32\n"
      << "                    %z8i1 = spirv.IAdd %z8i0, %c1 : i32\n"
      << "                    %zp8a = spirv.AccessChain %b0_v4[%c0, %z8i0] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                    %zp8b = spirv.AccessChain %b0_v4[%c0, %z8i1] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %zp8a, %z_v4 : vector<4xi32>\n"
      << "                    spirv.Store \"StorageBuffer\" %zp8b, %z_v4 : vector<4xi32>\n"
      << "                    spirv.Branch ^dvz18dd\n"
      << "                  ^dvz18dd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^dvz18d\n"
      << "                ^dvz18d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^dvzd\n"
      << "              ^dvzd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^d0_vzd\n"
      << "            ^d0_vhit:\n"
      << "              spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^d0lh\n"
      << "              ^d0lh:\n"
      << "                %d0q = spirv.Load \"Function\" %v_k : i32\n"
      << "                %d0c = spirv.ULessThan %d0q, %c4 : i32\n"
      << "                spirv.BranchConditional %d0c, ^d0lb, ^d0le\n"
      << "              ^d0lb:\n"
      << "                %d0p = spirv.IAdd %p0, %d0q : i32\n";
  b215::emit_divmod_fast(out, "d0l", "%d0p", "%S", "%d0r", "%d0col");
  out << "                %d0df = spirv.ISub %d0col, %d0r : i32\n"
      << "                %d0on = spirv.IEqual %d0df, %a6 : i32\n"
      << "                %d0si0 = spirv.Select %kge0, %d0r, %d0col : i1, i32\n"
      << "                %d0in = spirv.ULessThan %d0si0, %a5 : i32\n"
      << "                %d0ht = spirv.LogicalAnd %d0on, %d0in : i1\n"
      << "                %d0di = spirv.IAdd %a7, %d0p : i32\n"
      << "                %d0si = spirv.IAdd %a8, %d0si0 : i32\n";
  emit_diag_write("d0l", "%d0di", "%d0si", "%d0ht");
  out << "                %d0qn = spirv.IAdd %d0q, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_k, %d0qn : i32\n"
      << "                spirv.Branch ^d0lh\n"
      << "              ^d0le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^d0_vzd\n"
      << "            ^d0_vzd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^d0_md\n"
      << "          ^d0_sc:\n";
  b215::emit_divmod_fast(out, "d0s", "%gidx", "%S", "%ds_r", "%ds_c");
  out << "            %ds_df = spirv.ISub %ds_c, %ds_r : i32\n"
      << "            %ds_on = spirv.IEqual %ds_df, %a6 : i32\n"
      << "            %ds_si0 = spirv.Select %kge0, %ds_r, %ds_c : i1, i32\n"
      << "            %ds_in = spirv.ULessThan %ds_si0, %a5 : i32\n"
      << "            %ds_ht = spirv.LogicalAnd %ds_on, %ds_in : i1\n"
      << "            %ds_di = spirv.IAdd %a7, %gidx : i32\n"
      << "            %ds_si = spirv.IAdd %a8, %ds_si0 : i32\n";
  emit_diag_write("d0s", "%ds_di", "%ds_si", "%ds_ht");
  out << "            spirv.Branch ^d0_md\n"
      << "          ^d0_md:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^d01_md\n"
      // --- op 1: diag_2d_to_1d (1B/2B/4B/8B) ---
      << "        ^op1_2d1d:\n"
      << "          %d1_kge = spirv.SGreaterThanEqual %a5, %c0 : i32\n"
      << "          %d1_nk = spirv.ISub %c0, %a5 : i32\n"
      << "          %d1_r0 = spirv.Select %d1_kge, %c0, %d1_nk : i1, i32\n"
      << "          %d1_c0 = spirv.Select %d1_kge, %a5, %c0 : i1, i32\n"
      << "          %d1_csz = spirv.IEqual %a6, %c0 : i32\n"
      << "          %d1_cs = spirv.Select %d1_csz, %c1, %a6 : i1, i32\n"
      << "          %d1_rr = spirv.IAdd %d1_r0, %gidx : i32\n"
      << "          %d1_cc = spirv.IAdd %d1_c0, %gidx : i32\n"
      << "          %d1_ro = spirv.IMul %d1_rr, %a4 : i32\n"
      << "          %d1_co = spirv.IMul %d1_cc, %d1_cs : i32\n"
      << "          %d1_s0 = spirv.IAdd %d1_ro, %d1_co : i32\n"
      << "          %d1_si = spirv.IAdd %a8, %d1_s0 : i32\n"
      << "          %d1_di = spirv.IAdd %a7, %gidx : i32\n"
      << "          %d1_tr = spirv.IEqual %c0, %c0 : i32\n";
  emit_diag_write("d1", "%d1_di", "%d1_si", "%d1_tr");
  out << "          spirv.Branch ^d01_md\n"
      << "        ^d01_md:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^d01_done\n"
      << "      ^d01_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // op 2 (`repeat_interleave` with 4 KiB LDS cumsum cache!) & op 3 (`tril_triu_indices`)
      // =======================================================================
      << "    ^op23_rt:\n"
      << "      %is_op2 = spirv.IEqual %op, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_op2, ^op2_rep, ^op3_tri\n"
      // --- op 2: repeat_interleave (cooperative LDS cache for n_repeats <= 1024 + vec4!) ---
      << "      ^op2_rep:\n"
      << "        %r_gt0 = spirv.UGreaterThan %a4, %c0 : i32\n"
      << "        %r_le1k = spirv.ULessThanEqual %a4, %c1024 : i32\n"
      << "        %r_lds = spirv.LogicalAnd %r_gt0, %r_le1k : i1\n"
      // Uniform WG cooperative load into @shCum BEFORE gidx bounds check!
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %r_lds, ^r_ld_go, ^r_ld_d\n"
      << "        ^r_ld_go:\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^rlh\n"
      << "          ^rlh:\n"
      << "            %rk = spirv.Load \"Function\" %v_k : i32\n"
      << "            %rc = spirv.ULessThan %rk, %a4 : i32\n"
      << "            spirv.BranchConditional %rc, ^rlb, ^rle\n"
      << "          ^rlb:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %in_i32, ^rli32, ^rli64\n"
      << "            ^rli32:\n"
      << "              %rp32 = spirv.AccessChain %b1_i32[%c0, %rk] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %rv32 = spirv.Load \"StorageBuffer\" %rp32 : i32\n"
      << "              %rn32 = spirv.SLessThan %rv32, %c0 : i32\n"
      << "              %rc32 = spirv.Select %rn32, %c0, %rv32 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_lo, %rc32 : i32\n"
      << "              spirv.Branch ^rlid\n"
      << "            ^rli64:\n"
      << "              %rp64 = spirv.AccessChain %b1_v2[%c0, %rk] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %rv64 = spirv.Load \"StorageBuffer\" %rp64 : vector<2xi32>\n"
      << "              %rlo = spirv.CompositeExtract %rv64[0 : i32] : vector<2xi32>\n"
      << "              %rhi = spirv.CompositeExtract %rv64[1 : i32] : vector<2xi32>\n"
      << "              %rhn = spirv.SLessThan %rhi, %c0 : i32\n"
      << "              %rhp = spirv.SGreaterThan %rhi, %c0 : i32\n"
      << "              %rln = spirv.SLessThan %rlo, %c0 : i32\n"
      << "              %rsat = spirv.LogicalOr %rhp, %rln : i1\n"
      << "              %rv0 = spirv.Select %rsat, %c_imax, %rlo : i1, i32\n"
      << "              %rv1 = spirv.Select %rhn, %c0, %rv0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_lo, %rv1 : i32\n"
      << "              spirv.Branch ^rlid\n"
      << "            ^rlid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rcv = spirv.Load \"Function\" %v_lo : i32\n"
      << "            %rshp = spirv.AccessChain %shCum[%rk] : " << wgCum << ", i32 -> "
      << b215::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %rshp, %rcv : i32\n"
      << "            %rkn = spirv.IAdd %rk, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %rkn : i32\n"
      << "            spirv.Branch ^rlh\n"
      << "          ^rle:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Branch ^r_ld_d\n"
      << "        ^r_ld_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %r_inb = spirv.ULessThan %gidx, %a2 : i32\n"
      << "        %r_go = spirv.LogicalAnd %r_inb, %r_gt0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %r_go, ^r_run, ^r_done\n"
      << "        ^r_run:\n";
  // Emit binary search for `target_pos` -> `%v_lo` (in LDS if use_lds_c else global)
  auto emit_rep_bsearch = [&](const std::string& t, bool use_lds_c, const std::string& tpos) {
    out << "            spirv.Store \"Function\" %v_lo, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_hi, %a4 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^bsh_" << t << "\n"
        << "            ^bsh_" << t << ":\n"
        << "              %bl_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "              %bh_" << t << " = spirv.Load \"Function\" %v_hi : i32\n"
        << "              %bc_" << t << " = spirv.ULessThan %bl_" << t << ", %bh_" << t << " : i32\n"
        << "              spirv.BranchConditional %bc_" << t << ", ^bsb_" << t << ", ^bse_" << t
        << "\n"
        << "            ^bsb_" << t << ":\n"
        << "              %bdf_" << t << " = spirv.ISub %bh_" << t << ", %bl_" << t << " : i32\n"
        << "              %bhf_" << t << " = spirv.ShiftRightLogical %bdf_" << t
        << ", %c1 : i32, i32\n"
        << "              %bmd_" << t << " = spirv.IAdd %bl_" << t << ", %bhf_" << t << " : i32\n";
    if (use_lds_c) {
      out << "              %bp_" << t << " = spirv.AccessChain %shCum[%bmd_" << t << "] : " << wgCum
          << ", i32 -> " << b215::kPWgI32 << "\n"
          << "              %bv_" << t << " = spirv.Load \"Workgroup\" %bp_" << t << " : i32\n"
          << "              %ble_" << t << " = spirv.ULessThanEqual %bv_" << t << ", " << tpos
          << " : i32\n";
    } else {
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %in_i32, ^bg32_" << t << ", ^bg64_" << t
          << "\n"
          << "              ^bg32_" << t << ":\n"
          << "                %gp32_" << t << " = spirv.AccessChain %b1_i32[%c0, %bmd_" << t
          << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %gv32_" << t << " = spirv.Load \"StorageBuffer\" %gp32_" << t
          << " : i32\n"
          << "                %gn32_" << t << " = spirv.SLessThan %gv32_" << t << ", %c0 : i32\n"
          << "                %gl32_" << t << " = spirv.ULessThanEqual %gv32_" << t << ", " << tpos
          << " : i32\n"
          << "                %gr32_" << t << " = spirv.LogicalOr %gn32_" << t << ", %gl32_" << t
          << " : i1\n"
          << "                %gr32i_" << t << " = spirv.Select %gr32_" << t
          << ", %c1, %c0 : i1, i32\n"
          << "                spirv.Store \"Function\" %v_r, %gr32i_" << t << " : i32\n"
          << "                spirv.Branch ^bgd_" << t << "\n"
          << "              ^bg64_" << t << ":\n"
          << "                %gp64_" << t << " = spirv.AccessChain %b1_v2[%c0, %bmd_" << t
          << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                %gv64_" << t << " = spirv.Load \"StorageBuffer\" %gp64_" << t
          << " : vector<2xi32>\n"
          << "                %gl_" << t << " = spirv.CompositeExtract %gv64_" << t
          << "[0 : i32] : vector<2xi32>\n"
          << "                %gh_" << t << " = spirv.CompositeExtract %gv64_" << t
          << "[1 : i32] : vector<2xi32>\n"
          << "                %ghn_" << t << " = spirv.SLessThan %gh_" << t << ", %c0 : i32\n"
          << "                %ghz_" << t << " = spirv.IEqual %gh_" << t << ", %c0 : i32\n"
          << "                %gle_" << t << " = spirv.ULessThanEqual %gl_" << t << ", " << tpos
          << " : i32\n"
          << "                %gzl_" << t << " = spirv.LogicalAnd %ghz_" << t << ", %gle_" << t
          << " : i1\n"
          << "                %gr64_" << t << " = spirv.LogicalOr %ghn_" << t << ", %gzl_" << t
          << " : i1\n"
          << "                %gr64i_" << t << " = spirv.Select %gr64_" << t
          << ", %c1, %c0 : i1, i32\n"
          << "                spirv.Store \"Function\" %v_r, %gr64i_" << t << " : i32\n"
          << "                spirv.Branch ^bgd_" << t << "\n"
          << "              ^bgd_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %bgr_" << t << " = spirv.Load \"Function\" %v_r : i32\n"
          << "              %ble_" << t << " = spirv.INotEqual %bgr_" << t << ", %c0 : i32\n";
    }
    out << "              %bmp_" << t << " = spirv.IAdd %bmd_" << t << ", %c1 : i32\n"
        << "              %bnl_" << t << " = spirv.Select %ble_" << t << ", %bmp_" << t << ", %bl_"
        << t << " : i1, i32\n"
        << "              %bnh_" << t << " = spirv.Select %ble_" << t << ", %bh_" << t << ", %bmd_"
        << t << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_lo, %bnl_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_hi, %bnh_" << t << " : i32\n"
        << "              spirv.Branch ^bsh_" << t << "\n"
        << "            ^bse_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  // Emit advance-step while (idx < n_repeats && cumsum[idx] <= pos) ++idx;
  auto emit_rep_step = [&](const std::string& t, bool use_lds_c, const std::string& tpos) {
    out << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^sth_" << t << "\n"
        << "            ^sth_" << t << ":\n"
        << "              %si_" << t << " = spirv.Load \"Function\" %v_lo : i32\n"
        << "              %sin_" << t << " = spirv.ULessThan %si_" << t << ", %a4 : i32\n"
        << "              spirv.BranchConditional %sin_" << t << ", ^stb_" << t << ", ^ste_" << t
        << "\n"
        << "            ^stb_" << t << ":\n";
    if (use_lds_c) {
      out << "              %sp_" << t << " = spirv.AccessChain %shCum[%si_" << t << "] : " << wgCum
          << ", i32 -> " << b215::kPWgI32 << "\n"
          << "              %sv_" << t << " = spirv.Load \"Workgroup\" %sp_" << t << " : i32\n"
          << "              %sle_" << t << " = spirv.ULessThanEqual %sv_" << t << ", " << tpos
          << " : i32\n";
    } else {
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %in_i32, ^sg32_" << t << ", ^sg64_" << t
          << "\n"
          << "              ^sg32_" << t << ":\n"
          << "                %gp32_" << t << " = spirv.AccessChain %b1_i32[%c0, %si_" << t
          << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %gv32_" << t << " = spirv.Load \"StorageBuffer\" %gp32_" << t
          << " : i32\n"
          << "                %gn32_" << t << " = spirv.SLessThan %gv32_" << t << ", %c0 : i32\n"
          << "                %gl32_" << t << " = spirv.ULessThanEqual %gv32_" << t << ", " << tpos
          << " : i32\n"
          << "                %gr32_" << t << " = spirv.LogicalOr %gn32_" << t << ", %gl32_" << t
          << " : i1\n"
          << "                %gr32i_" << t << " = spirv.Select %gr32_" << t
          << ", %c1, %c0 : i1, i32\n"
          << "                spirv.Store \"Function\" %v_r, %gr32i_" << t << " : i32\n"
          << "                spirv.Branch ^sgd_" << t << "\n"
          << "              ^sg64_" << t << ":\n"
          << "                %gp64_" << t << " = spirv.AccessChain %b1_v2[%c0, %si_" << t
          << "] : " << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                %gv64_" << t << " = spirv.Load \"StorageBuffer\" %gp64_" << t
          << " : vector<2xi32>\n"
          << "                %gl_" << t << " = spirv.CompositeExtract %gv64_" << t
          << "[0 : i32] : vector<2xi32>\n"
          << "                %gh_" << t << " = spirv.CompositeExtract %gv64_" << t
          << "[1 : i32] : vector<2xi32>\n"
          << "                %ghn_" << t << " = spirv.SLessThan %gh_" << t << ", %c0 : i32\n"
          << "                %ghz_" << t << " = spirv.IEqual %gh_" << t << ", %c0 : i32\n"
          << "                %gle_" << t << " = spirv.ULessThanEqual %gl_" << t << ", " << tpos
          << " : i32\n"
          << "                %gzl_" << t << " = spirv.LogicalAnd %ghz_" << t << ", %gle_" << t
          << " : i1\n"
          << "                %gr64_" << t << " = spirv.LogicalOr %ghn_" << t << ", %gzl_" << t
          << " : i1\n"
          << "                %gr64i_" << t << " = spirv.Select %gr64_" << t
          << ", %c1, %c0 : i1, i32\n"
          << "                spirv.Store \"Function\" %v_r, %gr64i_" << t << " : i32\n"
          << "                spirv.Branch ^sgd_" << t << "\n"
          << "              ^sgd_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %sgr_" << t << " = spirv.Load \"Function\" %v_r : i32\n"
          << "              %sle_" << t << " = spirv.INotEqual %sgr_" << t << ", %c0 : i32\n";
    }
    out << "              spirv.BranchConditional %sle_" << t << ", ^sti_" << t << ", ^ste_" << t
        << "\n"
        << "            ^sti_" << t << ":\n"
        << "              %sn_" << t << " = spirv.IAdd %si_" << t << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_lo, %sn_" << t << " : i32\n"
        << "              spirv.Branch ^sth_" << t << "\n"
        << "            ^ste_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vec4_ok, ^r_v4, ^r_sc\n"
      << "          ^r_v4:\n"
      << "            %rp0 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
      << "            %rp1 = spirv.IAdd %rp0, %c1 : i32\n"
      << "            %rp2 = spirv.IAdd %rp0, %c2 : i32\n"
      << "            %rp3 = spirv.IAdd %rp0, %c3 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %r_lds, ^rv4_l, ^rv4_g\n"
      << "            ^rv4_l:\n";
  emit_rep_bsearch("rv4l0", true, "%rp0");
  out << "              %rv4la0 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a0, %rv4la0 : i32\n";
  emit_rep_step("rv4l1", true, "%rp1");
  out << "              %rv4la1 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a1, %rv4la1 : i32\n";
  emit_rep_step("rv4l2", true, "%rp2");
  out << "              %rv4la2 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a2, %rv4la2 : i32\n";
  emit_rep_step("rv4l3", true, "%rp3");
  out << "              %rv4la3 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a3, %rv4la3 : i32\n"
      << "              spirv.Branch ^rv4_lgd\n"
      << "            ^rv4_g:\n";
  emit_rep_bsearch("rv4g0", false, "%rp0");
  out << "              %rv4ga0 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a0, %rv4ga0 : i32\n";
  emit_rep_step("rv4g1", false, "%rp1");
  out << "              %rv4ga1 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a1, %rv4ga1 : i32\n";
  emit_rep_step("rv4g2", false, "%rp2");
  out << "              %rv4ga2 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a2, %rv4ga2 : i32\n";
  emit_rep_step("rv4g3", false, "%rp3");
  out << "              %rv4ga3 = spirv.Load \"Function\" %v_lo : i32\n"
      << "              spirv.Store \"Function\" %v_a3, %rv4ga3 : i32\n"
      << "              spirv.Branch ^rv4_lgd\n"
      << "            ^rv4_lgd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %ra0 = spirv.Load \"Function\" %v_a0 : i32\n"
      << "            %ra1 = spirv.Load \"Function\" %v_a1 : i32\n"
      << "            %ra2 = spirv.Load \"Function\" %v_a2 : i32\n"
      << "            %ra3 = spirv.Load \"Function\" %v_a3 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %out_i32, ^rv4_o32, ^rv4_o64\n"
      << "            ^rv4_o32:\n"
      << "              %rv4_v = spirv.CompositeConstruct %ra0, %ra1, %ra2, %ra3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %rv4_p = spirv.AccessChain %b0_v4[%c0, %gidx] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %rv4_p, %rv4_v : vector<4xi32>\n"
      << "              spirv.Branch ^rv4_od\n"
      << "            ^rv4_o64:\n"
      << "              %rg2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "              %rg2p = spirv.IAdd %rg2, %c1 : i32\n"
      << "              %r64a = spirv.CompositeConstruct %ra0, %c0, %ra1, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %r64b = spirv.CompositeConstruct %ra2, %c0, %ra3, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %r64pa = spirv.AccessChain %b0_v4[%c0, %rg2] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %r64pb = spirv.AccessChain %b0_v4[%c0, %rg2p] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %r64pa, %r64a : vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %r64pb, %r64b : vector<4xi32>\n"
      << "              spirv.Branch ^rv4_od\n"
      << "            ^rv4_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r_md\n"
      << "          ^r_sc:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %r_lds, ^rsc_l, ^rsc_g\n"
      << "            ^rsc_l:\n";
  emit_rep_bsearch("rscl", true, "%gidx");
  out << "              spirv.Branch ^rsc_lgd\n"
      << "            ^rsc_g:\n";
  emit_rep_bsearch("rscg", false, "%gidx");
  out << "              spirv.Branch ^rsc_lgd\n"
      << "            ^rsc_lgd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rans = spirv.Load \"Function\" %v_lo : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %out_i32, ^rs_o32, ^rs_o64\n"
      << "            ^rs_o32:\n"
      << "              %rsp32 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %rsp32, %rans : i32\n"
      << "              spirv.Branch ^rs_od\n"
      << "            ^rs_o64:\n"
      << "              %rsv64 = spirv.CompositeConstruct %rans, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %rsp64 = spirv.AccessChain %b0_v2[%c0, %gidx] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %rsp64, %rsv64 : vector<2xi32>\n"
      << "              spirv.Branch ^rs_od\n"
      << "            ^rs_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^r_md\n"
      << "          ^r_md:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^r_done\n"
      << "        ^r_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op23_d\n"
      // --- op 3: tril_indices / triu_indices (O(1) quadratic root + vec4 stepped 16B stores!) ---
      << "      ^op3_tri:\n"
      << "        %t3_inb = spirv.ULessThan %gidx, %a2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %t3_inb, ^t3_go, ^t3_done\n"
      << "        ^t3_go:\n"
      << "          %t3_tot0 = spirv.ShiftLeftLogical %a2, %c2 : i32, i32\n"
      << "          %t3_def = spirv.Select %vec4_ok, %t3_tot0, %a2 : i1, i32\n"
      << "          %t3_a8nz = spirv.INotEqual %a8, %c0 : i32\n"
      << "          %t3_tot = spirv.Select %t3_a8nz, %a8, %t3_def : i1, i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vec4_ok, ^t3_v4, ^t3_sc\n"
      << "          ^t3_v4:\n"
      << "            %t3_p0 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n";
  emit_tri_pos("v4", "%t3_p0");
  out << "            %t3_csz = spirv.IEqual %a6, %c0 : i32\n"
      << "            %t3_cs = spirv.Select %t3_csz, %c1, %a6 : i1, i32\n"
      << "            %t3_cm1 = spirv.ISub %t3_cs, %c1 : i32\n"
      << "            %t3_mfm1 = spirv.ISub %a5, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_q, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_triu, ^t3_ur, ^t3_urd\n"
      << "            ^t3_ur:\n"
      << "              %t3_rr0 = spirv.UDiv %a7, %t3_cs : i32\n"
      << "              spirv.Store \"Function\" %v_q, %t3_rr0 : i32\n"
      << "              spirv.Branch ^t3_urd\n"
      << "            ^t3_urd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %t3_rrows = spirv.Load \"Function\" %v_q : i32\n"
      << "            %t3_r0 = spirv.Load \"Function\" %v_rr : i32\n"
      << "            %t3_c0 = spirv.Load \"Function\" %v_cc : i32\n"
      << "            spirv.Store \"Function\" %v_a0, %t3_r0 : i32\n"
      << "            spirv.Store \"Function\" %v_b0, %t3_c0 : i32\n";
  for (int q = 1; q < 4; ++q) {
    const std::string qs = std::to_string(q);
    out << "            %pr_" << qs << " = spirv.Load \"Function\" %v_rr : i32\n"
        << "            %pc_" << qs << " = spirv.Load \"Function\" %v_cc : i32\n"
        << "            %pcp1_" << qs << " = spirv.IAdd %pc_" << qs << ", %c1 : i32\n"
        << "            %prp1_" << qs << " = spirv.IAdd %pr_" << qs << ", %c1 : i32\n"
        // tril: c_lim = min(col-1, (m_first_row - 1) + (r - row_off))
        << "            %lk_" << qs << " = spirv.ISub %pr_" << qs << ", %a4 : i32\n"
        << "            %lcl0_" << qs << " = spirv.IAdd %t3_mfm1, %lk_" << qs << " : i32\n"
        << "            %lclm_" << qs << " = spirv.SLessThan %lcl0_" << qs << ", %t3_cm1 : i32\n"
        << "            %lcl_" << qs << " = spirv.Select %lclm_" << qs << ", %lcl0_" << qs
        << ", %t3_cm1 : i1, i32\n"
        << "            %lsm_" << qs << " = spirv.SLessThan %pc_" << qs << ", %lcl_" << qs
        << " : i32\n"
        << "            %lrn_" << qs << " = spirv.Select %lsm_" << qs << ", %pr_" << qs << ", %prp1_"
        << qs << " : i1, i32\n"
        << "            %lcn_" << qs << " = spirv.Select %lsm_" << qs << ", %pcp1_" << qs
        << ", %c0 : i1, i32\n"
        // triu: if c < col-1 -> (r, c+1); else rn = r+1, c_st = (rn < rect_rows) ? 0 : col_off + (rn - rect_rows)
        << "            %usm_" << qs << " = spirv.ULessThan %pc_" << qs << ", %t3_cm1 : i32\n"
        << "            %uir_" << qs << " = spirv.ULessThan %prp1_" << qs << ", %t3_rrows : i32\n"
        << "            %uk_" << qs << " = spirv.ISub %prp1_" << qs << ", %t3_rrows : i32\n"
        << "            %ucs0_" << qs << " = spirv.IAdd %a4, %uk_" << qs << " : i32\n"
        << "            %ucs_" << qs << " = spirv.Select %uir_" << qs << ", %c0, %ucs0_" << qs
        << " : i1, i32\n"
        << "            %urn_" << qs << " = spirv.Select %usm_" << qs << ", %pr_" << qs << ", %prp1_"
        << qs << " : i1, i32\n"
        << "            %ucn_" << qs << " = spirv.Select %usm_" << qs << ", %pcp1_" << qs
        << ", %ucs_" << qs << " : i1, i32\n"
        << "            %nr_" << qs << " = spirv.Select %is_triu, %urn_" << qs << ", %lrn_" << qs
        << " : i1, i32\n"
        << "            %nc_" << qs << " = spirv.Select %is_triu, %ucn_" << qs << ", %lcn_" << qs
        << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_rr, %nr_" << qs << " : i32\n"
        << "            spirv.Store \"Function\" %v_cc, %nc_" << qs << " : i32\n"
        << "            spirv.Store \"Function\" %v_a" << q << ", %nr_" << qs << " : i32\n"
        << "            spirv.Store \"Function\" %v_b" << q << ", %nc_" << qs << " : i32\n";
  }
  out << "            %tr0 = spirv.Load \"Function\" %v_a0 : i32\n"
      << "            %tr1 = spirv.Load \"Function\" %v_a1 : i32\n"
      << "            %tr2 = spirv.Load \"Function\" %v_a2 : i32\n"
      << "            %tr3 = spirv.Load \"Function\" %v_a3 : i32\n"
      << "            %tc0 = spirv.Load \"Function\" %v_b0 : i32\n"
      << "            %tc1 = spirv.Load \"Function\" %v_b1 : i32\n"
      << "            %tc2 = spirv.Load \"Function\" %v_b2 : i32\n"
      << "            %tc3 = spirv.Load \"Function\" %v_b3 : i32\n"
      << "            %t3_vt = spirv.ShiftRightLogical %t3_tot, %c2 : i32, i32\n"
      << "            %t3_cg = spirv.IAdd %t3_vt, %gidx : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %out_i32, ^t3v_o32, ^t3v_o64\n"
      << "            ^t3v_o32:\n"
      << "              %t3rv = spirv.CompositeConstruct %tr0, %tr1, %tr2, %tr3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3cv = spirv.CompositeConstruct %tc0, %tc1, %tc2, %tc3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3rp = spirv.AccessChain %b0_v4[%c0, %gidx] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %t3cp = spirv.AccessChain %b0_v4[%c0, %t3_cg] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %t3rp, %t3rv : vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %t3cp, %t3cv : vector<4xi32>\n"
      << "              spirv.Branch ^t3v_od\n"
      << "            ^t3v_o64:\n"
      << "              %t3rg0 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "              %t3rg1 = spirv.IAdd %t3rg0, %c1 : i32\n"
      << "              %t3cg0 = spirv.ShiftLeftLogical %t3_cg, %c1 : i32, i32\n"
      << "              %t3cg1 = spirv.IAdd %t3cg0, %c1 : i32\n"
      << "              %t3ra = spirv.CompositeConstruct %tr0, %c0, %tr1, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3rb = spirv.CompositeConstruct %tr2, %c0, %tr3, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3ca = spirv.CompositeConstruct %tc0, %c0, %tc1, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3cb = spirv.CompositeConstruct %tc2, %c0, %tc3, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %t3rpa = spirv.AccessChain %b0_v4[%c0, %t3rg0] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %t3rpb = spirv.AccessChain %b0_v4[%c0, %t3rg1] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %t3cpa = spirv.AccessChain %b0_v4[%c0, %t3cg0] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %t3cpb = spirv.AccessChain %b0_v4[%c0, %t3cg1] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %t3rpa, %t3ra : vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %t3rpb, %t3rb : vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %t3cpa, %t3ca : vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %t3cpb, %t3cb : vector<4xi32>\n"
      << "              spirv.Branch ^t3v_od\n"
      << "            ^t3v_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^t3_md\n"
      << "          ^t3_sc:\n";
  emit_tri_pos("sc", "%gidx");
  out << "            %tsr = spirv.Load \"Function\" %v_rr : i32\n"
      << "            %tsc = spirv.Load \"Function\" %v_cc : i32\n"
      << "            %tsci = spirv.IAdd %t3_tot, %gidx : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %out_i32, ^t3s_o32, ^t3s_o64\n"
      << "            ^t3s_o32:\n"
      << "              %tsrp = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %tscp = spirv.AccessChain %b0_i32[%c0, %tsci] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %tsrp, %tsr : i32\n"
      << "              spirv.Store \"StorageBuffer\" %tscp, %tsc : i32\n"
      << "              spirv.Branch ^t3s_od\n"
      << "            ^t3s_o64:\n"
      << "              %tsrv = spirv.CompositeConstruct %tsr, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %tscv = spirv.CompositeConstruct %tsc, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %tsrp6 = spirv.AccessChain %b0_v2[%c0, %gidx] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %tscp6 = spirv.AccessChain %b0_v2[%c0, %tsci] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %tsrp6, %tsrv : vector<2xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %tscp6, %tscv : vector<2xi32>\n"
      << "              spirv.Branch ^t3s_od\n"
      << "            ^t3s_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^t3_md\n"
      << "          ^t3_md:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^t3_done\n"
      << "        ^t3_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op23_d\n"
      << "      ^op23_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shCum, "
      << "@arg0_i8, @arg0_i16, @arg0, @arg0_v2, @arg0_v4, "
      << "@arg1_i8, @arg1_i16, @arg1, @arg1_v2";
  for (std::size_t i = 2U; i < 10U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// NEW KERNEL #6 (#213): `metaflux_general_rng_philox`
//   15 params = 4 SSBO (arg0..1 W, arg2..3 R) + 11 PushConstant (44 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics,
//   0 Float64, 0 Int64.
// =============================================================================
std::string build_b215_rng_philox_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b215::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b215::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b215::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b215::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b215::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b215::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b215::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_v2i bind(0, 3) {non_writable} : " << b215::kSbV2I32 << "\n";
  for (std::size_t i = 4U; i < 15U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b215::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s8_0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s8_1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s8_2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s8_3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m8_0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m8_1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pk0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_pk1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ns0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ns1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_mk0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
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
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b215::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0 : " << b215::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b215::kSbI32Arr << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b215::kSbV4I32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1 : " << b215::kSbI8 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b215::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b215::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b215::kSbI32Arr << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b215::kSbV4I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b215::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2 : " << b215::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b215::kSbV4F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b215::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b215::kSbV4I32 << "\n"
      << "    %b3_i8 = spirv.mlir.addressof @arg3 : " << b215::kSbI8 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b215::kSbI32Arr << "\n"
      << "    %b3_v2i = spirv.mlir.addressof @arg3_v2i : " << b215::kSbV2I32 << "\n";
  const char* const s_names[11] = {"total_elems", "flags", "seed_lo", "seed_hi", "offset_lo",
                                   "offset_hi",   "domain", "p0",     "p1",      "p2",
                                   "p3"};
  for (std::size_t si = 0U; si < 11U; ++si) {
    const std::size_t ai = 4U + si;
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << ai << " : " << b215::kSbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b215::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << s_names[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Helpers inside the kernel
  auto emit_load_src_scalar = [&](const std::string& pfx, const std::string& idx_ssa,
                                  const std::string& out_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^ls32_" << pfx << ", ^ls16_" << pfx << "\n"
        << "          ^ls32_" << pfx << ":\n";
    b215::emit_load_f32_dt(out, "lsf_" + pfx, 0, "%b2_f32", "%b2_i16", idx_ssa, "%lsfv_" + pfx);
    out << "            spirv.Store \"Function\" %v_ld, %lsfv_" << pfx << " : f32\n"
        << "            spirv.Branch ^lsd_" << pfx << "\n"
        << "          ^ls16_" << pfx << ":\n"
        << "            %lp16_" << pfx << " = spirv.AccessChain %b2_i16[%c0, " << idx_ssa
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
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
        << "            spirv.Branch ^lsd_" << pfx << "\n"
        << "          ^lsd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_unpack_2w_4f_rt = [&](const std::string& pfx, const std::string& w0,
                                  const std::string& w1) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^u2b_" << pfx << ", ^u2h_" << pfx << "\n"
        << "            ^u2b_" << pfx << ":\n";
    b215::emit_unpack_i32_2f(out, pfx + "b0", 1, w0, "%ub0_" + pfx, "%ub1_" + pfx);
    b215::emit_unpack_i32_2f(out, pfx + "b1", 1, w1, "%ub2_" + pfx, "%ub3_" + pfx);
    out << "              spirv.Store \"Function\" %v_s0, %ub0_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s1, %ub1_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s2, %ub2_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s3, %ub3_" << pfx << " : f32\n"
        << "              spirv.Branch ^u2d_" << pfx << "\n"
        << "            ^u2h_" << pfx << ":\n";
    b215::emit_unpack_i32_2f(out, pfx + "h0", 2, w0, "%uh0_" + pfx, "%uh1_" + pfx);
    b215::emit_unpack_i32_2f(out, pfx + "h1", 2, w1, "%uh2_" + pfx, "%uh3_" + pfx);
    out << "              spirv.Store \"Function\" %v_s0, %uh0_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s1, %uh1_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s2, %uh2_" << pfx << " : f32\n"
        << "              spirv.Store \"Function\" %v_s3, %uh3_" << pfx << " : f32\n"
        << "              spirv.Branch ^u2d_" << pfx << "\n"
        << "            ^u2d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_pack_4f_2w_rt = [&](const std::string& pfx, const std::string& f0,
                                const std::string& f1, const std::string& f2,
                                const std::string& f3, const std::string& ow0,
                                const std::string& ow1) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^p2b_" << pfx << ", ^p2h_" << pfx << "\n"
        << "            ^p2b_" << pfx << ":\n";
    b215::emit_pack_2f_i32(out, pfx + "b0", 1, f0, f1, "%pb0_" + pfx);
    b215::emit_pack_2f_i32(out, pfx + "b1", 1, f2, f3, "%pb1_" + pfx);
    out << "              spirv.Store \"Function\" %v_w0, %pb0_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_w1, %pb1_" << pfx << " : i32\n"
        << "              spirv.Branch ^p2d_" << pfx << "\n"
        << "            ^p2h_" << pfx << ":\n";
    b215::emit_pack_2f_i32(out, pfx + "h0", 2, f0, f1, "%ph0_" + pfx);
    b215::emit_pack_2f_i32(out, pfx + "h1", 2, f2, f3, "%ph1_" + pfx);
    out << "              spirv.Store \"Function\" %v_w0, %ph0_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_w1, %ph1_" << pfx << " : i32\n"
        << "              spirv.Branch ^p2d_" << pfx << "\n"
        << "            ^p2d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ow0 << " = spirv.Load \"Function\" %v_w0 : i32\n"
        << "            " << ow1 << " = spirv.Load \"Function\" %v_w1 : i32\n";
  };

  // Vectorized 4-elem src load supporting %all8 cached 16B v4i, %all4 16B v4f / 8B v2i, and tail!
  auto emit_load4_src = [&](const std::string& pfx, const std::string& o0, const std::string& o1,
                            const std::string& o2, const std::string& o3) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all8, ^l8_" << pfx << ", ^ln8_" << pfx << "\n"
        << "          ^l8_" << pfx << ":\n"
        << "            %l8a0_" << pfx << " = spirv.Load \"Function\" %v_s8_0 : i32\n"
        << "            %l8a1_" << pfx << " = spirv.Load \"Function\" %v_s8_1 : i32\n"
        << "            %l8b0_" << pfx << " = spirv.Load \"Function\" %v_s8_2 : i32\n"
        << "            %l8b1_" << pfx << " = spirv.Load \"Function\" %v_s8_3 : i32\n"
        << "            %l8w0_" << pfx << " = spirv.Select %is_it1, %l8b0_" << pfx << ", %l8a0_"
        << pfx << " : i1, i32\n"
        << "            %l8w1_" << pfx << " = spirv.Select %is_it1, %l8b1_" << pfx << ", %l8a1_"
        << pfx << " : i1, i32\n";
    emit_unpack_2w_4f_rt(pfx + "_8", "%l8w0_" + pfx, "%l8w1_" + pfx);
    out << "            spirv.Branch ^l4d_" << pfx << "\n"
        << "          ^ln8_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %all4, ^l4v_" << pfx << ", ^l4t_" << pfx << "\n"
        << "            ^l4v_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^l4f_" << pfx << ", ^l4h_" << pfx
        << "\n"
        << "              ^l4f_" << pfx << ":\n"
        << "                %l4fp_" << pfx << " = spirv.AccessChain %b2_v4f[%c0, %blk] : "
        << b215::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %l4fv_" << pfx << " = spirv.Load \"StorageBuffer\" %l4fp_" << pfx
        << " : vector<4xf32>\n"
        << "                %l4f0_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[0 : i32] : vector<4xf32>\n"
        << "                %l4f1_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[1 : i32] : vector<4xf32>\n"
        << "                %l4f2_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[2 : i32] : vector<4xf32>\n"
        << "                %l4f3_" << pfx << " = spirv.CompositeExtract %l4fv_" << pfx
        << "[3 : i32] : vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_s0, %l4f0_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s1, %l4f1_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s2, %l4f2_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_s3, %l4f3_" << pfx << " : f32\n"
        << "                spirv.Branch ^l4vd_" << pfx << "\n"
        << "              ^l4h_" << pfx << ":\n"
        << "                %l4hp_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, %blk] : "
        << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %l4hv_" << pfx << " = spirv.Load \"StorageBuffer\" %l4hp_" << pfx
        << " : vector<2xi32>\n"
        << "                %l4w0_" << pfx << " = spirv.CompositeExtract %l4hv_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "                %l4w1_" << pfx << " = spirv.CompositeExtract %l4hv_" << pfx
        << "[1 : i32] : vector<2xi32>\n";
    emit_unpack_2w_4f_rt(pfx + "_4", "%l4w0_" + pfx, "%l4w1_" + pfx);
    out << "                spirv.Branch ^l4vd_" << pfx << "\n"
        << "              ^l4vd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ln8d_" << pfx << "\n"
        << "            ^l4t_" << pfx << ":\n"
        << "              spirv.Store \"Function\" %v_s1, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_s2, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_s3, %z_f : f32\n";
    emit_load_src_scalar(pfx + "_t0", "%base4", "%lt0_" + pfx);
    out << "              spirv.Store \"Function\" %v_s0, %lt0_" << pfx << " : f32\n";
    for (int k = 1; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %ok" << k << ", ^ltg_" << pfx << "_" << k
          << ", ^ltd_" << pfx << "_" << k << "\n"
          << "              ^ltg_" << pfx << "_" << k << ":\n";
      emit_load_src_scalar(pfx + "_t" + ks, "%idx" + ks, "%lt" + ks + "_" + pfx);
      out << "                spirv.Store \"Function\" %v_s" << k << ", %lt" << ks << "_" << pfx
          << " : f32\n"
          << "                spirv.Branch ^ltd_" << pfx << "_" << k << "\n"
          << "              ^ltd_" << pfx << "_" << k << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^ln8d_" << pfx << "\n"
        << "            ^ln8d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^l4d_" << pfx << "\n"
        << "          ^l4d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          " << o0 << " = spirv.Load \"Function\" %v_s0 : f32\n"
        << "          " << o1 << " = spirv.Load \"Function\" %v_s1 : f32\n"
        << "          " << o2 << " = spirv.Load \"Function\" %v_s2 : f32\n"
        << "          " << o3 << " = spirv.Load \"Function\" %v_s3 : f32\n";
  };

  // Vectorized 4-elem store supporting %all8 16B v4i coalescing, %all4 16B v4f / 8B v2i, and tail!
  auto emit_store4_buf = [&](const std::string& pfx, const char* bf32, const char* bi16,
                             const char* bv4f, const char* bv2i, const char* bv4i,
                             const char* sv_p0, const char* sv_p1, const std::string& v0,
                             const std::string& v1, const std::string& v2,
                             const std::string& v3) {
    const std::string vs[4] = {v0, v1, v2, v3};
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %all8, ^s8_" << pfx << ", ^sn8_" << pfx << "\n"
        << "          ^s8_" << pfx << ":\n";
    emit_pack_4f_2w_rt(pfx + "_8", v0, v1, v2, v3, "%s8w0_" + pfx, "%s8w1_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_it1, ^s8w_" << pfx << ", ^s8h_" << pfx << "\n"
        << "            ^s8h_" << pfx << ":\n"
        << "              spirv.Store \"Function\" " << sv_p0 << ", %s8w0_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" " << sv_p1 << ", %s8w1_" << pfx << " : i32\n"
        << "              spirv.Branch ^s8d_" << pfx << "\n"
        << "            ^s8w_" << pfx << ":\n"
        << "              %s8p0_" << pfx << " = spirv.Load \"Function\" " << sv_p0 << " : i32\n"
        << "              %s8p1_" << pfx << " = spirv.Load \"Function\" " << sv_p1 << " : i32\n"
        << "              %s8v4_" << pfx << " = spirv.CompositeConstruct %s8p0_" << pfx
        << ", %s8p1_" << pfx << ", %s8w0_" << pfx << ", %s8w1_" << pfx
        << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "              %s8ap_" << pfx << " = spirv.AccessChain " << bv4i << "[%c0, %gid] : "
        << b215::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %s8ap_" << pfx << ", %s8v4_" << pfx
        << " : vector<4xi32>\n"
        << "              spirv.Branch ^s8d_" << pfx << "\n"
        << "            ^s8d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^s4d_" << pfx << "\n"
        << "          ^sn8_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %all4, ^s4v_" << pfx << ", ^s4t_" << pfx << "\n"
        << "            ^s4v_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_f32, ^s4f_" << pfx << ", ^s4h_" << pfx
        << "\n"
        << "              ^s4f_" << pfx << ":\n"
        << "                %s4fv_" << pfx << " = spirv.CompositeConstruct " << v0 << ", " << v1
        << ", " << v2 << ", " << v3 << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %s4fp_" << pfx << " = spirv.AccessChain " << bv4f << "[%c0, %blk] : "
        << b215::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %s4fp_" << pfx << ", %s4fv_" << pfx
        << " : vector<4xf32>\n"
        << "                spirv.Branch ^s4vd_" << pfx << "\n"
        << "              ^s4h_" << pfx << ":\n";
    emit_pack_4f_2w_rt(pfx + "_4", v0, v1, v2, v3, "%s4w0_" + pfx, "%s4w1_" + pfx);
    out << "                %s4v2_" << pfx << " = spirv.CompositeConstruct %s4w0_" << pfx
        << ", %s4w1_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "                %s4hp_" << pfx << " = spirv.AccessChain " << bv2i << "[%c0, %blk] : "
        << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %s4hp_" << pfx << ", %s4v2_" << pfx
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^s4vd_" << pfx << "\n"
        << "              ^s4vd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sn8d_" << pfx << "\n"
        << "            ^s4t_" << pfx << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      const std::string idx = (k == 0) ? "%base4" : ("%idx" + ks);
      const std::string kt = pfx + "_t" + ks;
      if (k > 0) {
        out << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %ok" << k << ", ^stg_" << kt << ", ^std_"
            << kt << "\n"
            << "              ^stg_" << kt << ":\n";
      }
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_f32, ^st32_" << kt << ", ^st16_" << kt
          << "\n"
          << "                ^st32_" << kt << ":\n"
          << "                  %sp32_" << kt << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
          << "] : " << b215::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %sp32_" << kt << ", " << vs[k]
          << " : f32\n"
          << "                  spirv.Branch ^stdd_" << kt << "\n"
          << "                ^st16_" << kt << ":\n";
      b215::emit_f32_to_i16(out, kt + "b", 1, vs[k], "%sbf_" + kt);
      b215::emit_f32_to_i16(out, kt + "h", 2, vs[k], "%sf16_" + kt);
      out << "                  %so16_" << kt << " = spirv.Select %dt_bf, %sbf_" << kt << ", %sf16_"
          << kt << " : i1, i16\n"
          << "                  %sp16_" << kt << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
          << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %sp16_" << kt << ", %so16_" << kt
          << " : i16\n"
          << "                  spirv.Branch ^stdd_" << kt << "\n"
          << "                ^stdd_" << kt << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
      if (k > 0) {
        out << "                spirv.Branch ^std_" << kt << "\n"
            << "              ^std_" << kt << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
    }
    out << "              spirv.Branch ^sn8d_" << pfx << "\n"
        << "            ^sn8d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^s4d_" << pfx << "\n"
        << "          ^s4d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Decode flags
  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c4 : i32\n"
      << "    %dt_16b = spirv.LogicalOr %dt_bf, %dt_f16 : i1\n"
      << "    %md_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %md_sh, %c15 : i32\n"
      << "    %b7_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %b7_b = spirv.BitwiseAnd %b7_sh, %c1 : i32\n"
      << "    %flag7 = spirv.INotEqual %b7_b, %c0 : i32\n"
      << "    %b8_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %b8_b = spirv.BitwiseAnd %b8_sh, %c1 : i32\n"
      << "    %p8_req = spirv.INotEqual %b8_b, %c0 : i32\n"
      << "    %b9_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %b9_b = spirv.BitwiseAnd %b9_sh, %c1 : i32\n"
      << "    %out_i32 = spirv.INotEqual %b9_b, %c0 : i32\n"
      << "    %is_m7 = spirv.IEqual %mode, %c7 : i32\n"
      << "    %is_m7_rep = spirv.LogicalAnd %is_m7, %flag7 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_m7_rep, ^m7_rep_entry, ^vec_entry\n"
      // =======================================================================
      // Mode 7 (`is_replacement == 1`): Multinomial CDF binary search (1 elem/thread)
      // =======================================================================
      << "    ^m7_rep_entry:\n"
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
      << "        %m7_nsz = spirv.IEqual %p0, %c0 : i32\n"
      << "        %m7_ns = spirv.Select %m7_nsz, %c1, %p0 : i1, i32\n";
  b215::emit_divmod_fast(out, "m7", "%gid", "%m7_ns", "%m7_row", "%m7_rem");
  out << "        %m7_rbase = spirv.IMul %m7_row, %domain : i32\n"
      << "        %m7_cm1 = spirv.ISub %domain, %c1 : i32\n"
      << "        %m7_last = spirv.IAdd %m7_rbase, %m7_cm1 : i32\n";
  emit_load_src_scalar("m7_tot", "%m7_last", "%m7_tot");
  out << "        %m7_t0 = spirv.FMul %m7_u, %m7_tot : f32\n"
      << "        %m7_t = spirv.GL.FMax %m7_t0, %fmin_f : f32\n"
      << "        spirv.Store \"Function\" %v_m7_lo, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_m7_hi, %m7_cm1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^m7_bsf, ^m7_bs16\n";
  auto emit_m7_bsearch = [&](const std::string& bt, int dt_c) {
    out << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^m7b_h_" << bt << "\n"
        << "          ^m7b_h_" << bt << ":\n"
        << "            %m7l_" << bt << " = spirv.Load \"Function\" %v_m7_lo : i32\n"
        << "            %m7h_" << bt << " = spirv.Load \"Function\" %v_m7_hi : i32\n"
        << "            %m7c_" << bt << " = spirv.ULessThan %m7l_" << bt << ", %m7h_" << bt
        << " : i32\n"
        << "            spirv.BranchConditional %m7c_" << bt << ", ^m7b_b_" << bt << ", ^m7b_e_"
        << bt << "\n"
        << "          ^m7b_b_" << bt << ":\n"
        << "            %m7s_" << bt << " = spirv.IAdd %m7l_" << bt << ", %m7h_" << bt << " : i32\n"
        << "            %m7m_" << bt << " = spirv.ShiftRightLogical %m7s_" << bt
        << ", %c1 : i32, i32\n"
        << "            %m7i_" << bt << " = spirv.IAdd %m7_rbase, %m7m_" << bt << " : i32\n";
    b215::emit_load_f32_dt(out, "m7_" + bt, dt_c, "%b2_f32", "%b2_i16", "%m7i_" + bt, "%m7v_" + bt);
    out << "            %m7g_" << bt << " = spirv.FOrdGreaterThanEqual %m7v_" << bt
        << ", %m7_t : f32\n"
        << "            %m7p_" << bt << " = spirv.IAdd %m7m_" << bt << ", %c1 : i32\n"
        << "            %m7nl_" << bt << " = spirv.Select %m7g_" << bt << ", %m7l_" << bt
        << ", %m7p_" << bt << " : i1, i32\n"
        << "            %m7nh_" << bt << " = spirv.Select %m7g_" << bt << ", %m7m_" << bt
        << ", %m7h_" << bt << " : i1, i32\n"
        << "            spirv.Store \"Function\" %v_m7_lo, %m7nl_" << bt << " : i32\n"
        << "            spirv.Store \"Function\" %v_m7_hi, %m7nh_" << bt << " : i32\n"
        << "            spirv.Branch ^m7b_h_" << bt << "\n"
        << "          ^m7b_e_" << bt << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };
  out << "        ^m7_bsf:\n";
  emit_m7_bsearch("f32", 0);
  out << "          spirv.Branch ^m7_bsd\n"
      << "        ^m7_bs16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^m7_bsb, ^m7_bsh\n"
      << "          ^m7_bsb:\n";
  emit_m7_bsearch("bf16", 1);
  out << "            spirv.Branch ^m7_bs16d\n"
      << "          ^m7_bsh:\n";
  emit_m7_bsearch("f16", 2);
  out << "            spirv.Branch ^m7_bs16d\n"
      << "          ^m7_bs16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m7_bsd\n"
      << "        ^m7_bsd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %m7_ans = spirv.Load \"Function\" %v_m7_lo : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %out_i32, ^m7_o32, ^m7_o64\n"
      << "        ^m7_o32:\n"
      << "          %m7_p32 = spirv.AccessChain %b0_i32[%c0, %gid] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m7_p32, %m7_ans : i32\n"
      << "          spirv.Branch ^m7_od\n"
      << "        ^m7_o64:\n"
      << "          %m7_v2 = spirv.CompositeConstruct %m7_ans, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "          %m7_pv2 = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %m7_pv2, %m7_v2 : vector<2xi32>\n"
      << "          spirv.Branch ^m7_od\n"
      << "        ^m7_od:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^m7_done\n"
      << "      ^m7_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_rng_done\n"
      // =======================================================================
      // Vectorized 4-elem (16B v4f/v4i) & 8-elem pack8_16b (16B v4i) Path!
      // Modes 0..6, Mode 7 (Gumbel-max 4-elem/thread!), Mode 8 (rrelu_with_noise)
      // =======================================================================
      << "    ^vec_entry:\n"
      << "      %is_m5 = spirv.IEqual %mode, %c5 : i32\n"
      << "      %is_m57 = spirv.LogicalOr %is_m5, %is_m7 : i1\n"
      << "      %not_m57 = spirv.LogicalNot %is_m57 : i1\n"
      << "      %p8_m = spirv.LogicalAnd %dt_16b, %not_m57 : i1\n"
      << "      %p8_ok = spirv.LogicalAnd %p8_req, %p8_m : i1\n"
      << "      %gid_sh = spirv.Select %p8_ok, %c3, %c2 : i1, i32\n"
      << "      %t_base = spirv.ShiftLeftLogical %gid, %gid_sh : i32, i32\n"
      << "      %t_ok = spirv.ULessThan %t_base, %total_elems : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %t_ok, ^v_go, ^v_done\n"
      << "      ^v_go:\n"
      << "        %rem8 = spirv.ISub %total_elems, %t_base : i32\n"
      << "        %has8 = spirv.UGreaterThanEqual %rem8, %c8 : i32\n"
      << "        %all8 = spirv.LogicalAnd %p8_ok, %has8 : i1\n"
      << "        %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "        %is_m3 = spirv.IEqual %mode, %c3 : i32\n"
      << "        %is_m4 = spirv.IEqual %mode, %c4 : i32\n"
      << "        %is_m8 = spirv.IEqual %mode, %c8 : i32\n"
      << "        %m2_tp = spirv.LogicalAnd %is_m2, %flag7 : i1\n"
      << "        %nsrc0 = spirv.LogicalOr %is_m3, %is_m4 : i1\n"
      << "        %nsrc1 = spirv.LogicalOr %is_m8, %m2_tp : i1\n"
      << "        %need_src = spirv.LogicalOr %nsrc0, %nsrc1 : i1\n"
      << "        %pre_src = spirv.LogicalAnd %all8, %need_src : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %pre_src, ^psrc_g, ^psrc_d\n"
      << "        ^psrc_g:\n"
      << "          %ps_ap = spirv.AccessChain %b2_v4i[%c0, %gid] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %ps_v4 = spirv.Load \"StorageBuffer\" %ps_ap : vector<4xi32>\n"
      << "          %ps_e0 = spirv.CompositeExtract %ps_v4[0 : i32] : vector<4xi32>\n"
      << "          %ps_e1 = spirv.CompositeExtract %ps_v4[1 : i32] : vector<4xi32>\n"
      << "          %ps_e2 = spirv.CompositeExtract %ps_v4[2 : i32] : vector<4xi32>\n"
      << "          %ps_e3 = spirv.CompositeExtract %ps_v4[3 : i32] : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_s8_0, %ps_e0 : i32\n"
      << "          spirv.Store \"Function\" %v_s8_1, %ps_e1 : i32\n"
      << "          spirv.Store \"Function\" %v_s8_2, %ps_e2 : i32\n"
      << "          spirv.Store \"Function\" %v_s8_3, %ps_e3 : i32\n"
      << "          spirv.Branch ^psrc_d\n"
      << "        ^psrc_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %pre_msk = spirv.LogicalAnd %all8, %is_m4 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %pre_msk, ^pmsk_g, ^pmsk_d\n"
      << "        ^pmsk_g:\n"
      << "          %pm_ap = spirv.AccessChain %b3_v2i[%c0, %gid] : " << b215::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %pm_v2 = spirv.Load \"StorageBuffer\" %pm_ap : vector<2xi32>\n"
      << "          %pm_e0 = spirv.CompositeExtract %pm_v2[0 : i32] : vector<2xi32>\n"
      << "          %pm_e1 = spirv.CompositeExtract %pm_v2[1 : i32] : vector<2xi32>\n"
      << "          spirv.Store \"Function\" %v_m8_0, %pm_e0 : i32\n"
      << "          spirv.Store \"Function\" %v_m8_1, %pm_e1 : i32\n"
      << "          spirv.Branch ^pmsk_d\n"
      << "        ^pmsk_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %n_iters = spirv.Select %p8_ok, %c2, %c1 : i1, i32\n"
      << "        %gid2 = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
      << "        %blk_base = spirv.Select %p8_ok, %gid2, %gid : i1, i32\n"
      << "        spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^it_h\n"
      << "        ^it_h:\n"
      << "          %iter = spirv.Load \"Function\" %v_it : i32\n"
      << "          %it_lt = spirv.ULessThan %iter, %n_iters : i32\n"
      << "          spirv.BranchConditional %it_lt, ^it_b, ^it_e\n"
      << "        ^it_b:\n"
      << "          %blk = spirv.IAdd %blk_base, %iter : i32\n"
      << "          %base4 = spirv.ShiftLeftLogical %blk, %c2 : i32, i32\n"
      << "          %b4_ok = spirv.ULessThan %base4, %total_elems : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %b4_ok, ^b4_go, ^b4_done\n"
      << "          ^b4_go:\n"
      << "            %is_it1 = spirv.INotEqual %iter, %c0 : i32\n"
      << "            %rem4 = spirv.ISub %total_elems, %base4 : i32\n"
      << "            %all4 = spirv.UGreaterThanEqual %rem4, %c4 : i32\n"
      << "            %idx1 = spirv.IAdd %base4, %c1 : i32\n"
      << "            %idx2 = spirv.IAdd %base4, %c2 : i32\n"
      << "            %idx3 = spirv.IAdd %base4, %c3 : i32\n"
      << "            %ok1 = spirv.ULessThan %idx1, %total_elems : i32\n"
      << "            %ok2 = spirv.ULessThan %idx2, %total_elems : i32\n"
      << "            %ok3 = spirv.ULessThan %idx3, %total_elems : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_m4, ^mode4, ^philox_modes\n"
      // Mode 4: dropout_bwd (skips Philox! 16B v4i in pack8, 16B v4f/8B v2i in 4-elem)
      << "            ^mode4:\n"
      << "              %m4_invk = spirv.Bitcast %p1 : i32 to f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %all4, ^m4_v4, ^m4_tail\n"
      << "              ^m4_v4:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %all8, ^m4_m8, ^m4_m4\n"
      << "                ^m4_m8:\n"
      << "                  %m4_m0 = spirv.Load \"Function\" %v_m8_0 : i32\n"
      << "                  %m4_m1 = spirv.Load \"Function\" %v_m8_1 : i32\n"
      << "                  %m4_ms = spirv.Select %is_it1, %m4_m1, %m4_m0 : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_w0, %m4_ms : i32\n"
      << "                  spirv.Branch ^m4_md\n"
      << "                ^m4_m4:\n"
      << "                  %m4_mp = spirv.AccessChain %b3_i32[%c0, %blk] : " << b215::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %m4_mv = spirv.Load \"StorageBuffer\" %m4_mp : i32\n"
      << "                  spirv.Store \"Function\" %v_w0, %m4_mv : i32\n"
      << "                  spirv.Branch ^m4_md\n"
      << "                ^m4_md:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %m4_mpk = spirv.Load \"Function\" %v_w0 : i32\n"
      << "                %m4_b0 = spirv.BitwiseAnd %m4_mpk, %c_b0 : i32\n"
      << "                %m4_b1 = spirv.BitwiseAnd %m4_mpk, %c_b1 : i32\n"
      << "                %m4_b2 = spirv.BitwiseAnd %m4_mpk, %c_b2 : i32\n"
      << "                %m4_b3 = spirv.BitwiseAnd %m4_mpk, %c_b3 : i32\n"
      << "                %m4_k0 = spirv.INotEqual %m4_b0, %c0 : i32\n"
      << "                %m4_k1 = spirv.INotEqual %m4_b1, %c0 : i32\n"
      << "                %m4_k2 = spirv.INotEqual %m4_b2, %c0 : i32\n"
      << "                %m4_k3 = spirv.INotEqual %m4_b3, %c0 : i32\n";
  emit_load4_src("m4", "%m4_g0", "%m4_g1", "%m4_g2", "%m4_g3");
  out << "                %m4_s0 = spirv.FMul %m4_g0, %m4_invk : f32\n"
      << "                %m4_s1 = spirv.FMul %m4_g1, %m4_invk : f32\n"
      << "                %m4_s2 = spirv.FMul %m4_g2, %m4_invk : f32\n"
      << "                %m4_s3 = spirv.FMul %m4_g3, %m4_invk : f32\n"
      << "                %m4_o0 = spirv.Select %m4_k0, %m4_s0, %z_f : i1, f32\n"
      << "                %m4_o1 = spirv.Select %m4_k1, %m4_s1, %z_f : i1, f32\n"
      << "                %m4_o2 = spirv.Select %m4_k2, %m4_s2, %z_f : i1, f32\n"
      << "                %m4_o3 = spirv.Select %m4_k3, %m4_s3, %z_f : i1, f32\n";
  emit_store4_buf("m4", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m4_o0", "%m4_o1", "%m4_o2", "%m4_o3");
  out << "                spirv.Branch ^m4_done\n"
      << "              ^m4_tail:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string idx = (k == 0) ? "%base4" : ("%idx" + ks);
    if (k > 0) {
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok" << k << ", ^m4t_g" << k << ", ^m4t_e"
          << k << "\n"
          << "                ^m4t_g" << k << ":\n";
    }
    out << "                  %m4t_mp" << k << " = spirv.AccessChain %b3_i8[%c0, " << idx
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                  %m4t_mv" << k << " = spirv.Load \"StorageBuffer\" %m4t_mp" << k
        << " : i8\n"
        << "                  %m4t_kp" << k << " = spirv.INotEqual %m4t_mv" << k
        << ", %c0_i8 : i8\n";
    emit_load_src_scalar("m4t_" + ks, idx, "%m4t_g" + ks);
    out << "                  %m4t_sc" << k << " = spirv.FMul %m4t_g" << k << ", %m4_invk : f32\n"
        << "                  %m4t_ov" << k << " = spirv.Select %m4t_kp" << k << ", %m4t_sc" << k
        << ", %z_f : i1, f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %dt_f32, ^m4ts32_" << k << ", ^m4ts16_" << k
        << "\n"
        << "                  ^m4ts32_" << k << ":\n"
        << "                    %m4tp32_" << k << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b215::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %m4tp32_" << k << ", %m4t_ov" << k
        << " : f32\n"
        << "                    spirv.Branch ^m4tsd_" << k << "\n"
        << "                  ^m4ts16_" << k << ":\n";
    b215::emit_f32_to_i16(out, "m4tb_" + ks, 1, "%m4t_ov" + ks, "%m4tbf_" + ks);
    b215::emit_f32_to_i16(out, "m4th_" + ks, 2, "%m4t_ov" + ks, "%m4tfh_" + ks);
    out << "                    %m4t16_" << k << " = spirv.Select %dt_bf, %m4tbf_" << k
        << ", %m4tfh_" << k << " : i1, i16\n"
        << "                    %m4tp16_" << k << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b215::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %m4tp16_" << k << ", %m4t16_" << k
        << " : i16\n"
        << "                    spirv.Branch ^m4tsd_" << k << "\n"
        << "                  ^m4tsd_" << k << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
    if (k > 0) {
      out << "                  spirv.Branch ^m4t_e" << k << "\n"
          << "                ^m4t_e" << k << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
  }
  out << "                spirv.Branch ^m4_done\n"
      << "              ^m4_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^modes_done\n"
      // Unrolled 10-round Philox4x32-10 PRNG (shared across modes 0,1,2,3,5,6,7-Gumbel,8!)
      << "            ^philox_modes:\n"
      << "              %pc0_0 = spirv.IAdd %offset_lo, %blk : i32\n"
      << "              %pc0_ovf = spirv.ULessThan %pc0_0, %offset_lo : i32\n"
      << "              %pc0_car = spirv.Select %pc0_ovf, %c1, %c0 : i1, i32\n"
      << "              %pc1_0 = spirv.IAdd %offset_hi, %pc0_car : i32\n"
      << "              %pc3_0 = spirv.Select %is_m7, %c_mult_tag, %domain : i1, i32\n";
  for (int r = 0; r < 10; ++r) {
    const std::string c0_s = "%pc0_" + std::to_string(r);
    const std::string c1_s = (r == 0) ? "%pc1_0" : ("%plo1_" + std::to_string(r - 1));
    const std::string c2_s = (r == 0) ? "%c0" : ("%pc2_" + std::to_string(r));
    const std::string c3_s = (r == 0) ? "%pc3_0" : ("%plo0_" + std::to_string(r - 1));
    const std::string k0_s = (r == 0) ? "%seed_lo" : ("%pk0_" + std::to_string(r));
    const std::string k1_s = (r == 0) ? "%seed_hi" : ("%pk1_" + std::to_string(r));
    out << "              %pm0_" << r << " = spirv.UMulExtended " << c0_s
        << ", %c_M0 : !spirv.struct<(i32, i32)>\n"
        << "              %plo0_" << r << " = spirv.CompositeExtract %pm0_" << r
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "              %phi0_" << r << " = spirv.CompositeExtract %pm0_" << r
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "              %pm1_" << r << " = spirv.UMulExtended " << c2_s
        << ", %c_M1 : !spirv.struct<(i32, i32)>\n"
        << "              %plo1_" << r << " = spirv.CompositeExtract %pm1_" << r
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "              %phi1_" << r << " = spirv.CompositeExtract %pm1_" << r
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "              %px0_" << r << " = spirv.BitwiseXor %phi1_" << r << ", " << c1_s
        << " : i32\n"
        << "              %pc0_" << (r + 1) << " = spirv.BitwiseXor %px0_" << r << ", " << k0_s
        << " : i32\n"
        << "              %px2_" << r << " = spirv.BitwiseXor %phi0_" << r << ", " << c3_s
        << " : i32\n"
        << "              %pc2_" << (r + 1) << " = spirv.BitwiseXor %px2_" << r << ", " << k1_s
        << " : i32\n";
    if (r < 9) {
      out << "              %pk0_" << (r + 1) << " = spirv.IAdd " << k0_s << ", %c_W0 : i32\n"
          << "              %pk1_" << (r + 1) << " = spirv.IAdd " << k1_s << ", %c_W1 : i32\n";
    }
  }
  const std::string rw[4] = {"%pc0_10", "%plo1_9", "%pc2_10", "%plo0_9"};

  // Dispatch tree across modes 0,1,2,3,5,6,7(Gumbel),8
  out << "              %md_lt4 = spirv.ULessThan %mode, %c4 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %md_lt4, ^m03, ^m58\n"
      << "              ^m03:\n"
      << "                %md_lt2 = spirv.ULessThan %mode, %c2 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %md_lt2, ^m01, ^m23\n"
      << "                ^m01:\n"
      << "                  %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_m0, ^mode0, ^mode1\n"
      // Mode 0: uniform [a, b)
      << "                  ^mode0:\n"
      << "                    %m0_a = spirv.Bitcast %p0 : i32 to f32\n"
      << "                    %m0_sp = spirv.Bitcast %p1 : i32 to f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                    %m0_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m0_uf" << k << " = spirv.ConvertUToF %m0_sh" << k
        << " : i32 to f32\n"
        << "                    %m0_u" << k << " = spirv.FMul %m0_uf" << k << ", %inv24_f : f32\n"
        << "                    %m0_ov" << k << " = spirv.GL.Fma %m0_u" << k
        << ", %m0_sp, %m0_a : f32\n";
  }
  emit_store4_buf("m0", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m0_ov0", "%m0_ov1", "%m0_ov2", "%m0_ov3");
  out << "                    spirv.Branch ^m01_d\n"
      // Mode 1: normal(mean, std) Box-Muller
      << "                  ^mode1:\n"
      << "                    %m1_mu = spirv.Bitcast %p0 : i32 to f32\n"
      << "                    %m1_sd = spirv.Bitcast %p1 : i32 to f32\n";
  for (int p = 0; p < 2; ++p) {
    const int k0 = p * 2;
    const int k1 = p * 2 + 1;
    out << "                    %m1_sa" << p << " = spirv.ShiftRightLogical " << rw[k0]
        << ", %c8 : i32, i32\n"
        << "                    %m1_sb" << p << " = spirv.ShiftRightLogical " << rw[k1]
        << ", %c8 : i32, i32\n"
        << "                    %m1_fa" << p << " = spirv.ConvertUToF %m1_sa" << p
        << " : i32 to f32\n"
        << "                    %m1_fb" << p << " = spirv.ConvertUToF %m1_sb" << p
        << " : i32 to f32\n"
        << "                    %m1_u1r" << p << " = spirv.GL.Fma %m1_fa" << p
        << ", %inv24_f, %inv25_f : f32\n"
        << "                    %m1_u1" << p << " = spirv.GL.FMax %m1_u1r" << p
        << ", %fmin_f : f32\n"
        << "                    %m1_th" << p << " = spirv.FMul %m1_fb" << p
        << ", %twopi24_f : f32\n"
        << "                    %m1_lg" << p << " = spirv.GL.Log %m1_u1" << p << " : f32\n"
        << "                    %m1_nl" << p << " = spirv.FMul %neg2_f, %m1_lg" << p << " : f32\n"
        << "                    %m1_rd" << p << " = spirv.GL.Sqrt %m1_nl" << p << " : f32\n"
        << "                    %m1_cs" << p << " = spirv.GL.Cos %m1_th" << p << " : f32\n"
        << "                    %m1_sn" << p << " = spirv.GL.Sin %m1_th" << p << " : f32\n"
        << "                    %m1_rc" << p << " = spirv.FMul %m1_rd" << p << ", %m1_cs" << p
        << " : f32\n"
        << "                    %m1_rs" << p << " = spirv.FMul %m1_rd" << p << ", %m1_sn" << p
        << " : f32\n"
        << "                    %m1_za" << p << " = spirv.GL.Fma %m1_rc" << p
        << ", %m1_sd, %m1_mu : f32\n"
        << "                    %m1_zb" << p << " = spirv.GL.Fma %m1_rs" << p
        << ", %m1_sd, %m1_mu : f32\n";
  }
  emit_store4_buf("m1", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m1_za0", "%m1_zb0", "%m1_za1", "%m1_zb1");
  out << "                    spirv.Branch ^m01_d\n"
      << "                  ^m01_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m03_d\n"
      << "                ^m23:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_m2, ^mode2, ^mode3\n"
      // Mode 2: bernoulli (scalar p or tensor_p)
      << "                  ^mode2:\n"
      << "                    %m2_psc = spirv.Bitcast %p0 : i32 to f32\n"
      << "                    spirv.Store \"Function\" %v_s0, %m2_psc : f32\n"
      << "                    spirv.Store \"Function\" %v_s1, %m2_psc : f32\n"
      << "                    spirv.Store \"Function\" %v_s2, %m2_psc : f32\n"
      << "                    spirv.Store \"Function\" %v_s3, %m2_psc : f32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %flag7, ^m2_tp, ^m2_tpe\n"
      << "                    ^m2_tp:\n";
  emit_load4_src("m2p", "%m2_pt0", "%m2_pt1", "%m2_pt2", "%m2_pt3");
  out << "                      spirv.Store \"Function\" %v_s0, %m2_pt0 : f32\n"
      << "                      spirv.Store \"Function\" %v_s1, %m2_pt1 : f32\n"
      << "                      spirv.Store \"Function\" %v_s2, %m2_pt2 : f32\n"
      << "                      spirv.Store \"Function\" %v_s3, %m2_pt3 : f32\n"
      << "                      spirv.Branch ^m2_tpe\n"
      << "                    ^m2_tpe:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n";
  for (int k = 0; k < 4; ++k) {
    out << "                    %m2_pv" << k << " = spirv.Load \"Function\" %v_s" << k << " : f32\n"
        << "                    %m2_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m2_uf" << k << " = spirv.ConvertUToF %m2_sh" << k
        << " : i32 to f32\n"
        << "                    %m2_u" << k << " = spirv.FMul %m2_uf" << k << ", %inv24_f : f32\n"
        << "                    %m2_ht" << k << " = spirv.FOrdLessThan %m2_u" << k << ", %m2_pv"
        << k << " : f32\n"
        << "                    %m2_ov" << k << " = spirv.Select %m2_ht" << k
        << ", %one_f, %z_f : i1, f32\n";
  }
  emit_store4_buf("m2", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m2_ov0", "%m2_ov1", "%m2_ov2", "%m2_ov3");
  out << "                    spirv.Branch ^m23_d\n"
      // Mode 3: dropout_fwd (8B v2i mask in pack8, 4B i32 mask in 4-elem!)
      << "                  ^mode3:\n"
      << "                    %m3_pd = spirv.Bitcast %p0 : i32 to f32\n"
      << "                    %m3_ik = spirv.Bitcast %p1 : i32 to f32\n"
      << "                    %m3_pz = spirv.FOrdLessThanEqual %m3_pd, %z_f : f32\n"
      << "                    %m3_pl1 = spirv.FOrdLessThan %m3_pd, %one_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                    %m3_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m3_uf" << k << " = spirv.ConvertUToF %m3_sh" << k
        << " : i32 to f32\n"
        << "                    %m3_u" << k << " = spirv.FMul %m3_uf" << k << ", %inv24_f : f32\n"
        << "                    %m3_ge" << k << " = spirv.FOrdGreaterThanEqual %m3_u" << k
        << ", %m3_pd : f32\n"
        << "                    %m3_km" << k << " = spirv.LogicalAnd %m3_pl1, %m3_ge" << k
        << " : i1\n"
        << "                    %m3_kp" << k << " = spirv.LogicalOr %m3_pz, %m3_km" << k
        << " : i1\n";
  }
  out << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %all4, ^m3_mk4, ^m3_mkt\n"
      << "                    ^m3_mk4:\n"
      << "                      %m3_p0 = spirv.Select %m3_kp0, %c1, %c0 : i1, i32\n"
      << "                      %m3_p1 = spirv.Select %m3_kp1, %c_m1b, %c0 : i1, i32\n"
      << "                      %m3_p2 = spirv.Select %m3_kp2, %c_m2b, %c0 : i1, i32\n"
      << "                      %m3_p3 = spirv.Select %m3_kp3, %c_m3b, %c0 : i1, i32\n"
      << "                      %m3_o01 = spirv.BitwiseOr %m3_p0, %m3_p1 : i32\n"
      << "                      %m3_o23 = spirv.BitwiseOr %m3_p2, %m3_p3 : i32\n"
      << "                      %m3_mpk = spirv.BitwiseOr %m3_o01, %m3_o23 : i32\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %all8, ^m3_m8, ^m3_m4\n"
      << "                      ^m3_m8:\n"
      << "                        spirv.mlir.selection {\n"
      << "                          spirv.BranchConditional %is_it1, ^m3_m8w, ^m3_m8h\n"
      << "                        ^m3_m8h:\n"
      << "                          spirv.Store \"Function\" %v_mk0, %m3_mpk : i32\n"
      << "                          spirv.Branch ^m3_m8d\n"
      << "                        ^m3_m8w:\n"
      << "                          %m3_pr = spirv.Load \"Function\" %v_mk0 : i32\n"
      << "                          %m3_v2 = spirv.CompositeConstruct %m3_pr, %m3_mpk : (i32, i32) -> vector<2xi32>\n"
      << "                          %m3_ap8 = spirv.AccessChain %b1_v2i[%c0, %gid] : "
      << b215::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                          spirv.Store \"StorageBuffer\" %m3_ap8, %m3_v2 : vector<2xi32>\n"
      << "                          spirv.Branch ^m3_m8d\n"
      << "                        ^m3_m8d:\n"
      << "                          spirv.mlir.merge\n"
      << "                        }\n"
      << "                        spirv.Branch ^m3_m48d\n"
      << "                      ^m3_m4:\n"
      << "                        %m3_mp4 = spirv.AccessChain %b1_i32[%c0, %blk] : "
      << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                        spirv.Store \"StorageBuffer\" %m3_mp4, %m3_mpk : i32\n"
      << "                        spirv.Branch ^m3_m48d\n"
      << "                      ^m3_m48d:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^m3_mkd\n"
      << "                    ^m3_mkt:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string idx = (k == 0) ? "%base4" : ("%idx" + std::to_string(k));
    if (k > 0) {
      out << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %ok" << k << ", ^m3mt_g" << k
          << ", ^m3mt_d" << k << "\n"
          << "                      ^m3mt_g" << k << ":\n";
    }
    out << "                        %m3_m8_" << k << " = spirv.Select %m3_kp" << k
        << ", %c1_i8, %c0_i8 : i1, i8\n"
        << "                        %m3_mp" << k << " = spirv.AccessChain %b1_i8[%c0, " << idx
        << "] : " << b215::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                        spirv.Store \"StorageBuffer\" %m3_mp" << k << ", %m3_m8_" << k
        << " : i8\n";
    if (k > 0) {
      out << "                        spirv.Branch ^m3mt_d" << k << "\n"
          << "                      ^m3mt_d" << k << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n";
    }
  }
  out << "                      spirv.Branch ^m3_mkd\n"
      << "                    ^m3_mkd:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n";
  emit_load4_src("m3", "%m3_x0", "%m3_x1", "%m3_x2", "%m3_x3");
  for (int k = 0; k < 4; ++k) {
    out << "                    %m3_sc" << k << " = spirv.FMul %m3_x" << k << ", %m3_ik : f32\n"
        << "                    %m3_ov" << k << " = spirv.Select %m3_kp" << k << ", %m3_sc" << k
        << ", %z_f : i1, f32\n";
  }
  emit_store4_buf("m3", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m3_ov0", "%m3_ov1", "%m3_ov2", "%m3_ov3");
  out << "                    spirv.Branch ^m23_d\n"
      << "                  ^m23_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m03_d\n"
      << "                ^m03_d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^ph_done\n"
      // Modes 5..8: 5=randint (i64 & i32!), 6=exponential, 7=Gumbel-max (4-elem/thread!), 8=rrelu
      << "              ^m58:\n"
      << "                %md_lt7 = spirv.ULessThan %mode, %c7 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %md_lt7, ^m56, ^m78\n"
      << "                ^m56:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_m5, ^mode5, ^mode6\n"
      // Mode 5: randint (i32 16B v4i OR i64 2x 16B v4i!)
      << "                  ^mode5:\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %dt_i32, ^m5_i32, ^m5_i64\n"
      << "                    ^m5_i32:\n"
      << "                      %m5i_sz = spirv.IEqual %p2, %c0 : i32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                      %m5i_m" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                      %m5i_h" << k << " = spirv.CompositeExtract %m5i_m" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                      %m5i_o" << k << " = spirv.Select %m5i_sz, " << rw[k]
        << ", %m5i_h" << k << " : i1, i32\n"
        << "                      %m5i_r" << k << " = spirv.IAdd %p0, %m5i_o" << k << " : i32\n";
  }
  out << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %all4, ^m5i_v4, ^m5i_t\n"
      << "                      ^m5i_v4:\n"
      << "                        %m5i_vv = spirv.CompositeConstruct %m5i_r0, %m5i_r1, %m5i_r2, %m5i_r3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                        %m5i_vp = spirv.AccessChain %b0_v4i[%c0, %blk] : " << b215::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                        spirv.Store \"StorageBuffer\" %m5i_vp, %m5i_vv : vector<4xi32>\n"
      << "                        spirv.Branch ^m5i_sd\n"
      << "                      ^m5i_t:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string idx = (k == 0) ? "%base4" : ("%idx" + std::to_string(k));
    if (k > 0) {
      out << "                        spirv.mlir.selection {\n"
          << "                          spirv.BranchConditional %ok" << k << ", ^m5it_g" << k
          << ", ^m5it_d" << k << "\n"
          << "                        ^m5it_g" << k << ":\n";
    }
    out << "                          %m5it_p" << k << " = spirv.AccessChain %b0_i32[%c0, " << idx
        << "] : " << b215::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                          spirv.Store \"StorageBuffer\" %m5it_p" << k << ", %m5i_r" << k
        << " : i32\n";
    if (k > 0) {
      out << "                          spirv.Branch ^m5it_d" << k << "\n"
          << "                        ^m5it_d" << k << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n";
    }
  }
  out << "                        spirv.Branch ^m5i_sd\n"
      << "                      ^m5i_sd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^m5_dtd\n"
      << "                    ^m5_i64:\n"
      << "                      %m5_hinz = spirv.INotEqual %p3, %c0 : i32\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %m5_hinz, ^m5_hi64, ^m5_lo32\n"
      << "                      ^m5_lo32:\n";
  for (int k = 0; k < 4; ++k) {
    out << "                        %m5l_m" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                        %m5l_o" << k << " = spirv.CompositeExtract %m5l_m" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5l_rl" << k << " = spirv.IAdd %p0, %m5l_o" << k << " : i32\n"
        << "                        %m5l_ac" << k << " = spirv.ULessThan %m5l_rl" << k
        << ", %p0 : i32\n"
        << "                        %m5l_cu" << k << " = spirv.Select %m5l_ac" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5l_rh" << k << " = spirv.IAdd %p1, %m5l_cu" << k << " : i32\n";
  }
  auto emit_m5_store64 = [&](const std::string& mt, const std::string& rl_pfx,
                             const std::string& rh_pfx) {
    out << "                        spirv.mlir.selection {\n"
        << "                          spirv.BranchConditional %all4, ^m5v_" << mt << ", ^m5t_" << mt
        << "\n"
        << "                        ^m5v_" << mt << ":\n"
        << "                          %m5g2_" << mt << " = spirv.ShiftLeftLogical %blk, %c1 : i32, i32\n"
        << "                          %m5g2p_" << mt << " = spirv.IAdd %m5g2_" << mt
        << ", %c1 : i32\n"
        << "                          %m5va_" << mt << " = spirv.CompositeConstruct " << rl_pfx
        << "0, " << rh_pfx << "0, " << rl_pfx << "1, " << rh_pfx
        << "1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                          %m5vb_" << mt << " = spirv.CompositeConstruct " << rl_pfx
        << "2, " << rh_pfx << "2, " << rl_pfx << "3, " << rh_pfx
        << "3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                          %m5pa_" << mt << " = spirv.AccessChain %b0_v4i[%c0, %m5g2_"
        << mt << "] : " << b215::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                          %m5pb_" << mt << " = spirv.AccessChain %b0_v4i[%c0, %m5g2p_"
        << mt << "] : " << b215::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                          spirv.Store \"StorageBuffer\" %m5pa_" << mt << ", %m5va_" << mt
        << " : vector<4xi32>\n"
        << "                          spirv.Store \"StorageBuffer\" %m5pb_" << mt << ", %m5vb_" << mt
        << " : vector<4xi32>\n"
        << "                          spirv.Branch ^m5sd_" << mt << "\n"
        << "                        ^m5t_" << mt << ":\n";
    for (int k = 0; k < 4; ++k) {
      const std::string idx = (k == 0) ? "%base4" : ("%idx" + std::to_string(k));
      if (k > 0) {
        out << "                          spirv.mlir.selection {\n"
            << "                            spirv.BranchConditional %ok" << k << ", ^m5tg_" << mt
            << k << ", ^m5td_" << mt << k << "\n"
            << "                          ^m5tg_" << mt << k << ":\n";
      }
      out << "                            %m5tv_" << mt << k << " = spirv.CompositeConstruct "
          << rl_pfx << k << ", " << rh_pfx << k << " : (i32, i32) -> vector<2xi32>\n"
          << "                            %m5tp_" << mt << k << " = spirv.AccessChain %b0_v2i[%c0, "
          << idx << "] : " << b215::kSbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                            spirv.Store \"StorageBuffer\" %m5tp_" << mt << k
          << ", %m5tv_" << mt << k << " : vector<2xi32>\n";
      if (k > 0) {
        out << "                            spirv.Branch ^m5td_" << mt << k << "\n"
            << "                          ^m5td_" << mt << k << ":\n"
            << "                            spirv.mlir.merge\n"
            << "                          }\n";
      }
    }
    out << "                          spirv.Branch ^m5sd_" << mt << "\n"
        << "                        ^m5sd_" << mt << ":\n"
        << "                          spirv.mlir.merge\n"
        << "                        }\n";
  };
  emit_m5_store64("l", "%m5l_rl", "%m5l_rh");
  out << "                        spirv.Branch ^m5_i64d\n"
      << "                      ^m5_hi64:\n";
  for (int k = 0; k < 4; ++k) {
    out << "                        %m5h_00_" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_00h_" << k << " = spirv.CompositeExtract %m5h_00_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_01_" << k << " = spirv.UMulExtended " << rw[k]
        << ", %p3 : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_01l_" << k << " = spirv.CompositeExtract %m5h_01_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_01h_" << k << " = spirv.CompositeExtract %m5h_01_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_10_" << k << " = spirv.UMulExtended " << rw[k ^ 1]
        << ", %p2 : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_10l_" << k << " = spirv.CompositeExtract %m5h_10_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_10h_" << k << " = spirv.CompositeExtract %m5h_10_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_11_" << k << " = spirv.UMulExtended " << rw[k ^ 1]
        << ", %p3 : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_11l_" << k << " = spirv.CompositeExtract %m5h_11_" << k
        << "[0 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_11h_" << k << " = spirv.CompositeExtract %m5h_11_" << k
        << "[1 : i32] : !spirv.struct<(i32, i32)>\n"
        << "                        %m5h_md0_" << k << " = spirv.IAdd %m5h_00h_" << k
        << ", %m5h_01l_" << k << " : i32\n"
        << "                        %m5h_mc0_" << k << " = spirv.ULessThan %m5h_md0_" << k
        << ", %m5h_00h_" << k << " : i32\n"
        << "                        %m5h_mu0_" << k << " = spirv.Select %m5h_mc0_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_md1_" << k << " = spirv.IAdd %m5h_md0_" << k
        << ", %m5h_10l_" << k << " : i32\n"
        << "                        %m5h_mc1_" << k << " = spirv.ULessThan %m5h_md1_" << k
        << ", %m5h_md0_" << k << " : i32\n"
        << "                        %m5h_mu1_" << k << " = spirv.Select %m5h_mc1_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_c64_" << k << " = spirv.IAdd %m5h_mu0_" << k
        << ", %m5h_mu1_" << k << " : i32\n"
        << "                        %m5h_s0_" << k << " = spirv.IAdd %m5h_01h_" << k
        << ", %m5h_10h_" << k << " : i32\n"
        << "                        %m5h_sc0_" << k << " = spirv.ULessThan %m5h_s0_" << k
        << ", %m5h_01h_" << k << " : i32\n"
        << "                        %m5h_su0_" << k << " = spirv.Select %m5h_sc0_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_s1_" << k << " = spirv.IAdd %m5h_s0_" << k
        << ", %m5h_11l_" << k << " : i32\n"
        << "                        %m5h_sc1_" << k << " = spirv.ULessThan %m5h_s1_" << k
        << ", %m5h_s0_" << k << " : i32\n"
        << "                        %m5h_su1_" << k << " = spirv.Select %m5h_sc1_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_ol_" << k << " = spirv.IAdd %m5h_s1_" << k
        << ", %m5h_c64_" << k << " : i32\n"
        << "                        %m5h_sc2_" << k << " = spirv.ULessThan %m5h_ol_" << k
        << ", %m5h_s1_" << k << " : i32\n"
        << "                        %m5h_su2_" << k << " = spirv.Select %m5h_sc2_" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_oh0_" << k << " = spirv.IAdd %m5h_11h_" << k
        << ", %m5h_su0_" << k << " : i32\n"
        << "                        %m5h_oh1_" << k << " = spirv.IAdd %m5h_oh0_" << k
        << ", %m5h_su1_" << k << " : i32\n"
        << "                        %m5h_oh_" << k << " = spirv.IAdd %m5h_oh1_" << k
        << ", %m5h_su2_" << k << " : i32\n"
        << "                        %m5h_rl" << k << " = spirv.IAdd %p0, %m5h_ol_" << k << " : i32\n"
        << "                        %m5h_ac" << k << " = spirv.ULessThan %m5h_rl" << k
        << ", %p0 : i32\n"
        << "                        %m5h_cu" << k << " = spirv.Select %m5h_ac" << k
        << ", %c1, %c0 : i1, i32\n"
        << "                        %m5h_rh0_" << k << " = spirv.IAdd %p1, %m5h_oh_" << k
        << " : i32\n"
        << "                        %m5h_rh" << k << " = spirv.IAdd %m5h_rh0_" << k << ", %m5h_cu"
        << k << " : i32\n";
  }
  emit_m5_store64("h", "%m5h_rl", "%m5h_rh");
  out << "                        spirv.Branch ^m5_i64d\n"
      << "                      ^m5_i64d:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^m5_dtd\n"
      << "                    ^m5_dtd:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^m56_d\n"
      // Mode 6: exponential(lambd = p0)
      << "                  ^mode6:\n"
      << "                    %m6_lam = spirv.Bitcast %p0 : i32 to f32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                    %m6_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m6_uf" << k << " = spirv.ConvertUToF %m6_sh" << k
        << " : i32 to f32\n"
        << "                    %m6_u" << k << " = spirv.FMul %m6_uf" << k << ", %inv24_f : f32\n"
        << "                    %m6_omu" << k << " = spirv.FSub %one_f, %m6_u" << k << " : f32\n"
        << "                    %m6_up0_" << k << " = spirv.GL.FMax %m6_omu" << k
        << ", %eps23_f : f32\n"
        << "                    %m6_up" << k << " = spirv.GL.FMin %m6_up0_" << k
        << ", %umax_f : f32\n"
        << "                    %m6_lg" << k << " = spirv.GL.Log %m6_up" << k << " : f32\n"
        << "                    %m6_nlg" << k << " = spirv.FNegate %m6_lg" << k << " : f32\n"
        << "                    %m6_ov" << k << " = spirv.FDiv %m6_nlg" << k << ", %m6_lam : f32\n";
  }
  emit_store4_buf("m6", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m6_ov0", "%m6_ov1", "%m6_ov2", "%m6_ov3");
  out << "                    spirv.Branch ^m56_d\n"
      << "                  ^m56_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m58_d\n"
      << "                ^m78:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_m7, ^mode7_gumbel, ^mode8_rrelu\n"
      // Mode 7 (`is_replacement == 0`): Vectorized 4-elem/thread Gumbel-max keys -> f32 16B v4f!
      << "                  ^mode7_gumbel:\n";
  emit_load4_src("m7g", "%m7g_p0", "%m7g_p1", "%m7g_p2", "%m7g_p3");
  for (int k = 0; k < 4; ++k) {
    out << "                    %m7g_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m7g_uf" << k << " = spirv.ConvertUToF %m7g_sh" << k
        << " : i32 to f32\n"
        << "                    %m7g_u" << k << " = spirv.GL.Fma %m7g_uf" << k
        << ", %inv24_f, %inv25_f : f32\n"
        << "                    %m7g_uc0_" << k << " = spirv.GL.FMax %m7g_u" << k
        << ", %gmin_f : f32\n"
        << "                    %m7g_uc" << k << " = spirv.GL.FMin %m7g_uc0_" << k
        << ", %gmax_f : f32\n"
        << "                    %m7g_pos" << k << " = spirv.FOrdGreaterThan %m7g_p" << k
        << ", %z_f : f32\n"
        << "                    %m7g_ps" << k << " = spirv.Select %m7g_pos" << k << ", %m7g_p" << k
        << ", %one_f : i1, f32\n"
        << "                    %m7g_lp" << k << " = spirv.GL.Log %m7g_ps" << k << " : f32\n"
        << "                    %m7g_lu" << k << " = spirv.GL.Log %m7g_uc" << k << " : f32\n"
        << "                    %m7g_nlu" << k << " = spirv.FNegate %m7g_lu" << k << " : f32\n"
        << "                    %m7g_lnlu" << k << " = spirv.GL.Log %m7g_nlu" << k << " : f32\n"
        << "                    %m7g_gk" << k << " = spirv.FSub %m7g_lp" << k << ", %m7g_lnlu" << k
        << " : f32\n"
        << "                    %m7g_ov" << k << " = spirv.Select %m7g_pos" << k << ", %m7g_gk" << k
        << ", %neg_fltmax : i1, f32\n";
  }
  out << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %all4, ^m7gv, ^m7gt\n"
      << "                    ^m7gv:\n"
      << "                      %m7gv_v = spirv.CompositeConstruct %m7g_ov0, %m7g_ov1, %m7g_ov2, %m7g_ov3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                      %m7gv_p = spirv.AccessChain %b0_v4f[%c0, %blk] : " << b215::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                      spirv.Store \"StorageBuffer\" %m7gv_p, %m7gv_v : vector<4xf32>\n"
      << "                      spirv.Branch ^m7gd\n"
      << "                    ^m7gt:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string idx = (k == 0) ? "%base4" : ("%idx" + std::to_string(k));
    if (k > 0) {
      out << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %ok" << k << ", ^m7gt_g" << k
          << ", ^m7gt_d" << k << "\n"
          << "                      ^m7gt_g" << k << ":\n";
    }
    out << "                        %m7gt_p" << k << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b215::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                        spirv.Store \"StorageBuffer\" %m7gt_p" << k << ", %m7g_ov" << k
        << " : f32\n";
    if (k > 0) {
      out << "                        spirv.Branch ^m7gt_d" << k << "\n"
          << "                      ^m7gt_d" << k << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n";
    }
  }
  out << "                      spirv.Branch ^m7gd\n"
      << "                    ^m7gd:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^m78_d\n"
      // Mode 8: rrelu_with_noise (16B v4f / pack8 16B v4i!)
      << "                  ^mode8_rrelu:\n"
      << "                    %m8_lo = spirv.Bitcast %p0 : i32 to f32\n"
      << "                    %m8_hi = spirv.Bitcast %p1 : i32 to f32\n"
      << "                    %m8_sp = spirv.FSub %m8_hi, %m8_lo : f32\n";
  emit_load4_src("m8", "%m8_x0", "%m8_x1", "%m8_x2", "%m8_x3");
  for (int k = 0; k < 4; ++k) {
    out << "                    %m8_sh" << k << " = spirv.ShiftRightLogical " << rw[k]
        << ", %c8 : i32, i32\n"
        << "                    %m8_uf" << k << " = spirv.ConvertUToF %m8_sh" << k
        << " : i32 to f32\n"
        << "                    %m8_u" << k << " = spirv.FMul %m8_uf" << k << ", %inv24_f : f32\n"
        << "                    %m8_r" << k << " = spirv.GL.Fma %m8_u" << k
        << ", %m8_sp, %m8_lo : f32\n"
        << "                    %m8_lt" << k << " = spirv.FOrdLessThan %m8_x" << k
        << ", %z_f : f32\n"
        << "                    %m8_xr" << k << " = spirv.FMul %m8_x" << k << ", %m8_r" << k
        << " : f32\n"
        << "                    %m8_ov" << k << " = spirv.Select %m8_lt" << k << ", %m8_xr" << k
        << ", %m8_x" << k << " : i1, f32\n"
        << "                    %m8_nv" << k << " = spirv.Select %m8_lt" << k << ", %m8_r" << k
        << ", %one_f : i1, f32\n";
  }
  emit_store4_buf("m8o", "%b0_f32", "%b0_i16", "%b0_v4f", "%b0_v2i", "%b0_v4i", "%v_pk0", "%v_pk1",
                  "%m8_ov0", "%m8_ov1", "%m8_ov2", "%m8_ov3");
  emit_store4_buf("m8n", "%b1_f32", "%b1_i16", "%b1_v4f", "%b1_v2i", "%b1_v4i", "%v_ns0", "%v_ns1",
                  "%m8_nv0", "%m8_nv1", "%m8_nv2", "%m8_nv3");
  out << "                    spirv.Branch ^m78_d\n"
      << "                  ^m78_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^m58_d\n"
      << "                ^m58_d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^ph_done\n"
      << "              ^ph_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^modes_done\n"
      << "            ^modes_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b4_done\n"
      << "          ^b4_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %it_n = spirv.IAdd %iter, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_it, %it_n : i32\n"
      << "          spirv.Branch ^it_h\n"
      << "        ^it_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^v_done\n"
      << "      ^v_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_rng_done\n"
      << "    ^all_rng_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0, @arg0_i32, @arg0_v4f, @arg0_v2i, @arg0_v4i, "
      << "@arg1, @arg1_f32, @arg1_i16, @arg1_i32, @arg1_v4f, @arg1_v2i, @arg1_v4i, "
      << "@arg2_f32, @arg2, @arg2_v4f, @arg2_v2i, @arg2_v4i, "
      << "@arg3, @arg3_i32, @arg3_v2i";
  for (std::size_t i = 4U; i < 15U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
