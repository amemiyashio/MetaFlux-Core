// Batch 216 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE HOTPATH UPGRADES (100% ABI-Preserving):
// =============================================================================
//   A1. `build_b216_norm_spirv_mlir` -> replaces `metaflux_general_layernorm_{f32,f16,bf16}`
//       and `metaflux_general_rmsnorm_{f32,f16,bf16}` (6 live Transformer/LLM kernels!):
//         - Shrinks LDS from 16,384 B -> 8,192 B (`504 x v4i` = 8,064 B + `12 x f32` = 48 B)
//           unlocking `SG/SIMD: 8 -> 16` (2x occupancy!) and eliminates unused `Float64`
//           capability (`F64: 1 -> 0`, `0` spills, `0` atomics, `0` Int64, Wave32/64 portable!).
//         - Single-Pass Exact Parallel Chan/Welford Variance: cuts LayerNorm from 2 WG barriers
//           to 1 barrier (zero Pass-2 over LDS and zero Pass-2 over DRAM!).
//         - Uses `ds_store_b128`/`ds_load_b128` (`v4i`) in LDS path (caching up to 4,096 16b
//           elements or 2,528 f32 elements with 1 single DRAM read!).
//         - Replaces legacy scalar 3-pass `cols > 4096` streaming with 2x-pipelined 16B `v4f` /
//           `v4i` (8x16b) / `v2i` (4x16b) Single-Pass Chan/Welford Streaming (2 DRAM reads
//           instead of 3, 4x-8x fewer VMEM ops -> 2x-4x speedup on 8192/16384 LLM widths!).
//         - Preserves 100% exact 9-param ABI (incl. `out_f16`/`out_bf16` in arg6 bits[2:1]
//           and in-place `dst == x` aliasing safety).
//
//   A2. `build_b216_softmax_f32_spirv_mlir` -> replaces `metaflux_general_softmax_f32`:
//         - Shrinks LDS from 16,384 B -> 8,192 B (`508 x v4f` + `8 x f32`), unlocking
//           `SG/SIMD: 8 -> 16` (2x occupancy, `0` spills, `0` Float64, Wave32/64 portable!).
//         - Upgrades `^path_spatial` (`bit29==1`) from 3-pass scalar `GL.Exp` + `UDiv/UMod` to
//           16B `v4f` 4-pixel/thread 2-pass Online Softmax with `Exp2+Fma` and pow2 zero-UDiv!
//         - Upgrades `^wg_lds` to `ds_store_b128`/`ds_load_b128` with hoisted `is_log`.
//         - Upgrades `^wg_online` (`cols > 2544`, incl. 4096/32K/50K LLM vocab) to 2x-pipelined
//           16B `v4f` loads with `Fma(x, log2e, bias_l2) -> Exp2` (with exact `|rmax|>1024`
//           guard) at `16 SG/SIMD`!
//
//   A3. `build_b216_softmax_bwd_spirv_mlir` -> replaces `metaflux_general_softmax_bwd_{f32,f16,bf16}`
//       (3 live training kernels!):
//         - 100% eliminates `Float64` (`F64: 1 -> 0`) via exact pure-FP32 Neumaier/TwoSum
//           compensated `(hi, lo)` Wave32/64 + LDS reduction (48-bit effective mantissa!).
//         - Shrinks LDS from 16,384 B -> 8,192 B (`504 x v4i` + `8 x f32` + `12 x i32`) and
//           caps `bf16` VGPRs from `80 -> <= 64`, unlocking `SG/SIMD: 8 -> 16` across ALL 3!
//         - Upgrades `^path_spatial` (`bit29==1`) to 16B `v4f` / 8B `v2i` 4-pixel/thread
//           vectorized spatial backward with hoisted `log_b31`, `Exp2`, and pow2 zero-UDiv!
//         - Preserves 100% exact 6-param ABI (incl. zero-dy & 1-nonzero sparse-dy fast paths
//           and in-place `dx == y` safety!).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 217 W3 (`213 -> 219` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant (`core=109/109`, `corpus=20/20 = 100%`)!
// =============================================================================
//   1. build_b216_topk_lds_spirv_mlir:
//      `metaflux_general_topk_lds` (`#214`)
//      ABI: 13 params = 4 SSBO (arg0..1 W, arg2..3 R) + 9 PushConstant (36 B),
//           8,192 B LDS (`@shKey[1024 x i32]` + `@shIdx[1024 x i32]`),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64,
//           Wave32 + Wave64 portable.
//        Retires monolithic `general-topk` across `f32`/`bf16`/`f16`/`i32`/`i64`,
//        largest/smallest, sorted/unsorted, exact PyTorch tie-breaking (smaller original index
//        wins) & NaN ordering (NaN > +Inf: wins largest, loses smallest!), fast in-LDS
//        cooperative bitonic sort for N <= 1024 (512 for i64), 16B vectorized threshold-filtered
//        streaming Top-K for K <= 128, and 2-stage multi-WG Top-K for LLM 32K-152K vocab!
//        SSBOs:
//          arg0 (W): `dst_vals` (`dt`: f32/bf16/f16/i32/i64 pairs)
//          arg1 (W): `dst_idx` (`i64` pairs if `idx_is_i32==0`, else `i32`)
//          arg2 (R): `src_vals` (sub0/1: input tensor; sub2: Stage-1 `partial_vals[rows*ntiles*K]`)
//          arg3 (R): `src_idx` (sub2 only: Stage-1 `partial_idx[rows*ntiles*K]`; dummy in sub0/1)
//        PushConstants:
//          arg4:  rows (sub0/1/2: number of independent slices `outer * inner`)
//          arg5:  N (sub0/1: full slice length along topk dim >= 1; sub2: `num_tiles * K` or exact count)
//          arg6:  K (`1 <= K <= N`)
//          arg7:  flags
//                   bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64)
//                   bit 3 (0x08) = largest (1=descending/largest, 0=ascending/smallest)
//                   bit 4 (0x10) = sorted (1=sorted output, 0=unsorted allowed)
//                   bit 5 (0x20) = idx_is_i32 (0=i64 pairs, 1=i32)
//                   bits[7:6]    = sub_mode
//                                    0 = single_wg_row (grid_x = rows)
//                                    1 = stage1_tile_topk (grid = (num_tiles, rows, 1); K <= 128)
//                                    2 = stage2_merge_topk (grid_x = rows; merges Stage-1 pairs)
//                   bit 8 (0x100)= vec_ok (1 -> 16B-aligned row/tile starts & inner==1 for v4f/v4i!)
//          arg8:  inner (`>= 1`, default 1; for strided `[outer, N, inner]`)
//          arg9:  src_outer_stride (0 -> N * inner)
//          arg10: dst_outer_stride (0 -> K * inner)
//          arg11: tile_elems (sub1: elements per tile > 0; sub0/2: 0)
//          arg12: num_tiles (sub1/2: tiles per row >= 1; sub0: 0).
//        Launch Grid:
//          sub_mode 0: grid = (rows, 1, 1)
//          sub_mode 1: grid = (num_tiles, rows, 1)
//          sub_mode 2: grid = (rows, 1, 1).
//
//   2. build_b216_rnn_fused_spirv_mlir:
//      `metaflux_general_rnn_fused` (`#215`)
//      ABI: 16 params = 8 SSBO (arg0..2 W, arg3..7 R) + 8 PushConstant (32 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires monolithic `general-rnn-cell` across LSTM, GRU, RNN-tanh, and RNN-relu cells
//        (BOTH forward and backward!), `f32`/`bf16`/`f16`, exact FP32 gate math, NaN-safe BF16 RNE,
//        with 16B `v4f` (f32) / 8B `v2i` (bf16/f16) 4-element-per-thread vectorized fast path!
//        SSBOs:
//          mode 0 (`lstm_fwd`):     W: arg0=hy, arg1=cy, arg2=ws(if has_ws);
//                                   R: arg3=ig[B,4H], arg4=hg[B,4H], arg5=cx, arg6=ib, arg7=hb
//          mode 1 (`lstm_bwd`):     W: arg0=grad_gates[B,4H], arg1=grad_cx, arg2=dummy;
//                                   R: arg3=grad_hy, arg4=grad_cy, arg5=cx, arg6=cy, arg7=ws[B,4H]
//          mode 2 (`gru_fwd`):      W: arg0=hy, arg1=ws[B,5H](if has_ws), arg2=dummy;
//                                   R: arg3=ig[B,3H], arg4=hg[B,3H], arg5=hx, arg6=ib, arg7=hb
//          mode 3 (`gru_bwd`):      W: arg0=grad_ig[B,3H], arg1=grad_hg[B,3H], arg2=grad_hx;
//                                   R: arg3=grad_hy, arg4=ws[B,5H], arg5..7=dummy
//          mode 4 (`rnn_tanh_fwd`): W: arg0=hy, arg1..2=dummy;
//                                   R: arg3=ig[B,H], arg4=hg[B,H], arg5=dummy, arg6=ib, arg7=hb
//          mode 5 (`rnn_relu_fwd`): same as mode 4 with ReLU activation
//          mode 6 (`rnn_tanh_bwd`): W: arg0=grad_gates[B,H], arg1..2=dummy;
//                                   R: arg3=grad_hy[B,H], arg4=hy[B,H], arg5..7=dummy
//          mode 7 (`rnn_relu_bwd`): same as mode 6 with ReLU backward (`hy > 0 ? grad_hy : 0`)
//        PushConstants:
//          arg8:  total_items (vec4_ok==0: B * H; vec4_ok==1: (B * H) >> 2)
//          arg9:  flags
//                   bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                   bits[4:2]    = cell_mode (0..7 above)
//                   bit 5 (0x20) = has_bias (fwd modes 0/2/4/5)
//                   bit 6 (0x40) = has_ghy  (bwd modes 1/3/6/7)
//                   bit 7 (0x80) = has_gcy  (lstm_bwd mode 1)
//                   bit 8 (0x100)= has_ws   (fwd modes 0/2)
//                   bit 9 (0x200)= vec4_ok  (1 -> 16B v4f / 8B v2i; requires (H&3)==0,
//                                            all strides & 3 == 0, and aligned buffers!)
//          arg10: B, arg11: H, arg12: ig_stride0, arg13: hg_stride0, arg14: h_stride0, arg15: ws_stride0.
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   3. build_b216_lpnorm_lds_spirv_mlir:
//      `metaflux_general_lpnorm_lds` (`#216`)
//      ABI: 11 params = 2 SSBO (arg0 W dst, arg1 R src) + 9 PushConstant (36 B),
//           64 B LDS (`@shRed[16 x f32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Retires monolithic `general-lpnorm-f32` (which used global atomics & Int64!) across
//        `p = 2, 1, +inf, -inf, 0, general p` (`vector_norm` / `matrix_norm` / `p-norm`),
//        `f32`/`bf16`/`f16`, 16B `v4f`/`v4i` 2x-pipelined loads, exact NaN/Inf/empty handling,
//        row_wg + 2-stage atomic-free huge-1D multi-WG + coalesced strided_inner!
//        SSBOs:
//          arg0 (W): `dst` (`f32` or `dt` if `out_is_dt==1`; sub1 writes `f32` tile partials!)
//          arg1 (R): `src` (sub0/1/3: `dt` input; sub2: Stage-1 `f32` partials!)
//        PushConstants:
//          arg2:  rows (sub0: num_rows; sub1: total 1D N; sub2: num_tiles; sub3: outer * inner)
//          arg3:  cols (sub0/3: reduction length K >= 0; sub1: tile_elems > 0; sub2: unused)
//          arg4:  flags
//                   bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                   bits[4:2]    = p_kind (0=L2, 1=L1, 2=Linf, 3=L_neg_inf, 4=L0, 5=general_p)
//                   bits[6:5]    = sub_mode (0=row_wg, 1=multi_wg_tile, 2=multi_wg_reduce, 3=strided_inner)
//                   bit 7 (0x80) = vec_ok (1 -> 16B v4f / 16B v4i 8x16b aligned starts in sub0/1!)
//                   bit 8 (0x100)= out_is_dt (0=f32 dst, 1=cast dst to dt; sub0/2/3)
//                   bit 9 (0x200)= no_final_root (1 -> skip final sqrt / pow(inv_p), e.g. L2_sq)
//          arg5:  row_stride (sub0: 0->cols; sub3: inner >= 1; sub1/2: 0)
//          arg6:  dst_stride (sub0: 0->1; sub3: src_outer_stride 0->cols*inner; sub1/2: 0)
//          arg7:  src_offset (elems into arg1; default 0)
//          arg8:  dst_offset (elems into arg0; default 0)
//          arg9:  p_bits (IEEE-754 f32 bits of p; p_kind == 5)
//          arg10: inv_p_bits (IEEE-754 f32 bits of 1/p; p_kind == 5 && !no_final_root).
//        Launch Grid:
//          sub_mode 0: grid_x = rows
//          sub_mode 1: grid_x = ceil(N / tile_elems)
//          sub_mode 2: grid_x = 1
//          sub_mode 3: grid_x = ceil((outer * inner) / 128).
//
//   4. build_b216_cat_split_v2_spirv_mlir:
//      `metaflux_general_cat_split_v2` (`#217`)
//      ABI: 16 params = 5 SSBO (arg0..3 W/RW, arg4 R) + 11 PushConstant (44 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires remaining `general-index` cat/stack paths AND fuses multi-output split/chunk/unbind!
//        Up to 4 inputs fused into 1 launch (`is_split==0`: arg0=dst, arg1..4=src0..3) OR up to 4
//        outputs fused into 1 launch (`is_split==1`: arg0..3=dst0..3, arg4=src), raw 1B/2B/4B/8B +
//        16B `v4i` / 8B `v2i` inner-contiguous vectorization + pow2 zero-div outer indexing!
//        SSBOs:
//          is_split == 0 (`cat`/`stack`): arg0 (W)=dst, arg1..4 (R)=src0..src3 (unused parts: dummy)
//          is_split == 1 (`split`/`chunk`/`unbind`): arg0..3 (W)=dst0..dst3, arg4 (R)=src
//        PushConstants:
//          arg5:  outer (>= 1)
//          arg6:  inner (elem count if vec_mode==0; v4i count if vec_mode==1; v2i count if vec_mode==2)
//          arg7:  flags
//                   bits[1:0]    = eb_code (0=1B, 1=2B, 2=4B, 3=8B)
//                   bit 2 (0x04) = is_split (0=cat/stack, 1=split/chunk/unbind)
//                   bits[4:3]    = n_parts_m1 (0..3 -> 1..4 active parts)
//                   bits[6:5]    = vec_mode (0=scalar eb_code, 1=16B v4i, 2=8B v2i)
//          arg8:  total_dim (combined dim length >= base_dim_off + d0 + d1 + d2 + d3)
//          arg9:  base_dim_off (starting dim offset along total_dim for chunked >4-way cat/split)
//          arg10..13: d0, d1, d2, d3 (dim widths for parts 0..3; 0 allowed for empty parts!)
//          arg14: comb_outer_stride (0 -> total_dim * inner; in elem or vec units)
//          arg15: total_items (`outer * (d0 + d1 + d2 + d3) * inner`).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   5. build_b216_scatter_reduce_lds_spirv_mlir:
//      `metaflux_general_scatter_reduce_lds` (`#218`)
//      ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//           4,096 B LDS (`@shIdx[1024 x i32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires remaining `general-index` deterministic scatter_reduce (`sum`/`prod`/`mean`/`amax`/`amin`),
//        `index_reduce`, and 1-launch fused `slice_scatter`/`select_scatter`/`diagonal_scatter`
//        across `f32`/`bf16`/`f16`/`i32`/`i64` (plus 1B in view-scatter ops), zero global atomics,
//        exact `include_self` & NaN propagation, cooperative 1024-index LDS cache, and 4-elem vec4!
//        SSBOs:
//          arg0 (W): dst (in-place RW if `use_base==0` in op 0/1; pure W if `use_base==1` or op 2..4)
//          arg1 (R): src
//          arg2 (R): idx (`i64` pairs or `i32` if `idx_is_i32==1`; dummy in op 2..4)
//          arg3 (R): base (read-only `self` when `use_base==1` or op 2..4; dummy if `use_base==0`)
//        PushConstants:
//          arg4:  total_items (dst elems, or `dst_elems >> 2` if `vec4_inner==1`)
//          arg5:  flags
//                   bits[2:0]     = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64; op 2..4 also 5=u8 1B!)
//                   bits[5:3]     = op (0=scatter_reduce, 1=index_reduce,
//                                       2=slice_scatter, 3=select_scatter, 4=diagonal_scatter)
//                   bits[8:6]     = red_op (0=sum, 1=prod, 2=mean, 3=amax, 4=amin; ops 0/1)
//                   bit 9 (0x200) = include_self (ops 0/1: 1=include initial dst/base, 0=exclude if hits>0)
//                   bit 10(0x400) = idx_is_i32 (ops 0/1: 0=i64 pairs, 1=i32)
//                   bit 11(0x800) = use_base (ops 0/1: 1=read init from arg3, 0=read init from arg0)
//                   bit 12(0x1000)= idx_bcast_inner (op 0: index stride 0 along inner -> LDS cache + vec4!)
//                   bit 13(0x2000)= vec4_inner (1 -> 4-elem v4f/v2i/v4i; requires inner%4==0, dt!=i64/u8)
//          arg6:  outer (>= 1)
//          arg7:  dst_dim (op 4: H)
//          arg8:  idx_dim (op 0/1: src_dim; op 2: start; op 3: select_idx; op 4: W)
//          arg9:  inner (>= 1, ALWAYS element count!)
//          arg10: p0 (op 0/1: src_outer_stride [0->idx_dim*inner]; op 2: end; op 4: signed diag_offset)
//          arg11: p1 (op 0/1: dst_outer_stride [0->dst_dim*inner]; op 2: step [>=1]; op 4: diag_len)
//          arg12: p2 (op 0: idx_outer_stride [0->default]; op 2/3/4: dst_outer_stride [0->default])
//          arg13: src_offset (elems; default 0)
//          arg14: dst_offset (elems; default 0)
//          arg15: base_offset (elems; default 0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   6. build_b216_batchnorm_bwd_lds_spirv_mlir:
//      `metaflux_general_batchnorm_bwd_lds` (`#219`)
//      ABI: 16 params = 10 SSBO (arg0..3 W, arg4..9 R) + 6 PushConstant (24 B),
//           64 B LDS (`@shRed[16 x f32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Retires ALL 18 remaining BatchNorm call sites of monolithic `general-batchnorm` (lifting
//        the 16-bit N/C cap to full 32-bit, replacing 2-pass fwd stats with single-pass Chan/Welford,
//        and adding 2-stage multi-WG split-N reduction for small-C / huge-NS ResNet/UNet layers!).
//        SSBOs:
//          sub 0 (`bwd_red_1s`, grid=(C,1,1)):
//            W: arg0=sum_dy[C] f32, arg1=sum_dy_xmu[C] f32, arg2=dgamma[C](want_dw), arg3=dbeta[C](want_db)
//            R: arg4=x, arg5=dy, arg6=mean[C] f32, arg7=invstd[C] f32, arg8..9=dummy
//          sub 1 (`bwd_red_stage1`, grid=(num_tiles, C, 1)):
//            W: arg0=partial_sdy[C*ntiles] f32, arg1=partial_sdyx[C*ntiles] f32, arg2..3=dummy
//            R: arg4=x, arg5=dy, arg6=mean[C] f32, arg7..9=dummy
//          sub 2 (`bwd_red_stage2`, grid=(C,1,1)):
//            W: arg0=sum_dy[C], arg1=sum_dy_xmu[C], arg2=dgamma[C](want_dw), arg3=dbeta[C](want_db)
//            R: arg4=partial_sdy, arg5=partial_sdyx, arg6=dummy, arg7=invstd[C] f32, arg8..9=dummy
//          sub 3 (`bwd_dx`, grid=(ceil(total_items/128),1,1)):
//            W: arg0=dx[N,C,S]; R(via slots): arg1=sum_dy[C], arg2=sum_dy_xmu[C], arg3=dummy,
//            arg4=x, arg5=dy, arg6=mean[C], arg7=invstd[C], arg8=gamma[C](has_w), arg9=dummy
//          sub 4 (`fwd_stats_1s`, grid=(C,1,1)):
//            W: arg0=save_mean[C] f32, arg1=save_invstd_or_var[C] f32,
//               arg2=running_mean[C] f32 (RMW if update_running), arg3=running_var[C] f32 (RMW if update_running)
//            R: arg4=x, arg5..9=dummy
//          sub 5 (`fwd_stats_stage1`, grid=(num_tiles, C, 1)):
//            W: arg0=partial_mean[C*ntiles] f32, arg1=partial_m2[C*ntiles] f32, arg2=partial_cnt[C*ntiles] f32, arg3=dummy
//            R: arg4=x, arg5..9=dummy
//          sub 6 (`fwd_stats_stage2`, grid=(C,1,1)):
//            W: arg0=save_mean[C], arg1=save_invstd_or_var[C], arg2=running_mean[C], arg3=running_var[C]
//            R: arg4=partial_mean, arg5=partial_m2, arg6=partial_cnt, arg7..9=dummy
//          sub 7 (`fwd_transform`, grid=(ceil(total_items/128),1,1)):
//            W: arg0=y[N,C,S], arg1..3=dummy;
//            R: arg4=x, arg5=dummy, arg6=mean[C] f32, arg7=invstd_or_var[C] f32, arg8=gamma[C](has_w), arg9=beta[C](has_b)
//        PushConstants:
//          arg10: flags
//                   bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//                   bits[4:2]     = sub_mode (0..7 above)
//                   bit 5 (0x20)  = has_w / want_dw (sub0/2: write arg2 dgamma; sub3/7: apply gamma)
//                   bit 6 (0x40)  = has_b / want_db (sub0/2: write arg3 dbeta; sub7: apply beta)
//                   bit 7 (0x80)  = affine_f32 (1 -> gamma/beta/dgamma/dbeta are f32 even when dt!=0)
//                   bit 8 (0x100) = is_train_or_var (sub3: 1=train, 0=eval; sub4/6: 1=write var in arg1, 0=invstd;
//                                                    sub7: 1=arg7 is invstd, 0=arg7 is var [applies rsqrt(v+eps)])
//                   bit 9 (0x200) = update_running (sub4/6: RMW running_mean/running_var with momentum)
//                   bit 10(0x400) = vec4_ok (1 -> 16B v4f [f32] or 8B v2i [16b]; requires (S&3)==0 & aligned)
//                   bit 11(0x800) = vec8_ok (1 -> 16B v4i [8x16b] when dt!=0; requires (S&7)==0 & aligned)
//                   bit 12(0x1000)= want_sdy (sub0/2: 1=write arg0 sum_dy & arg1 sum_dy_xmu; 0=skip)
//          arg11: N (32-bit >= 1)
//          arg12: C (32-bit >= 1)
//          arg13: S (32-bit >= 1)
//          arg14: eps_bits (sub4/6/7: IEEE-754 f32 eps; sub0/1/2/3/5: 0)
//          arg15: momentum_bits (sub4/6: IEEE-754 f32 momentum; sub1/5: tile_n [batches per tile];
//                                sub0/2/3/7: 0; sub1/2/5/6 encode num_tiles in flags bits[27:16]).

namespace b216 {

constexpr const char* kSbI8 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i8, stride=1> [0])>, StorageBuffer>";
constexpr const char* kSbI16 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
constexpr const char* kSbF16 =
    "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f16, stride=2> [0])>, StorageBuffer>";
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
constexpr const char* kSbScalarF32 = "!spirv.ptr<!spirv.struct<(f32 [0])>, StorageBuffer>";
constexpr const char* kPWgI32 = "!spirv.ptr<i32, Workgroup>";
constexpr const char* kPWgF32 = "!spirv.ptr<f32, Workgroup>";
constexpr const char* kPWgV4I = "!spirv.ptr<vector<4xi32>, Workgroup>";
constexpr const char* kPWgV4F = "!spirv.ptr<vector<4xf32>, Workgroup>";

// Exact IEEE RNE f32 -> bf16 (i16, NaN-preserving) or f16 (i16, hardware FConvert).
// Requires %c1, %c16, %c_7fff (32767), %c_bfnan (32704 : i16).
inline void emit_f32_to_i16(std::ostringstream& out, const std::string& t, int dt,
                            const std::string& fv, const std::string& out_i16) {
  if (dt == 1) {
    out << "            %b_" << t << " = spirv.Bitcast " << fv << " : f32 to i32\n"
        << "            %nan_" << t << " = spirv.FUnordNotEqual " << fv << ", " << fv << " : f32\n"
        << "            %lb_" << t << " = spirv.BitFieldUExtract %b_" << t
        << ", %c16, %c1 : i32, i32, i32\n"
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

// Pack 2 f32 -> 1 packed i32 word (dt=1 bf16 RNE NaN-safe, dt=2 f16).
// Requires %c1, %c16, %c_7fff, %c_hi16 (0xFFFF0000), %c_00400000 (4194304).
inline void emit_pack_2f_i32(std::ostringstream& out, const std::string& t, int dt,
                             const std::string& f0, const std::string& f1,
                             const std::string& out_w) {
  if (dt == 1) {
    const std::string fs[2] = {f0, f1};
    for (int h = 0; h < 2; ++h) {
      const std::string hp = t + "_" + std::to_string(h);
      out << "            %pb_" << hp << " = spirv.Bitcast " << fs[h] << " : f32 to i32\n"
          << "            %pn_" << hp << " = spirv.FUnordNotEqual " << fs[h] << ", " << fs[h]
          << " : f32\n"
          << "            %pl_" << hp << " = spirv.BitFieldUExtract %pb_" << hp
          << ", %c16, %c1 : i32, i32, i32\n"
          << "            %pr_" << hp << " = spirv.IAdd %pb_" << hp << ", %c_7fff : i32\n"
          << "            %ps_" << hp << " = spirv.IAdd %pr_" << hp << ", %pl_" << hp << " : i32\n"
          << "            %pq_" << hp << " = spirv.BitwiseOr %pb_" << hp
          << ", %c_00400000 : i32\n"
          << "            %ph_" << hp << " = spirv.Select %pn_" << hp << ", %pq_" << hp << ", %ps_"
          << hp << " : i1, i32\n";
    }
    out << "            %plo_" << t << " = spirv.ShiftRightLogical %ph_" << t
        << "_0, %c16 : i32, i32\n"
        << "            %phi_" << t << " = spirv.BitwiseAnd %ph_" << t << "_1, %c_hi16 : i32\n"
        << "            " << out_w << " = spirv.BitwiseOr %plo_" << t << ", %phi_" << t
        << " : i32\n";
  } else {
    out << "            %fv_" << t << " = spirv.CompositeConstruct " << f0 << ", " << f1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %hv_" << t << " = spirv.FConvert %fv_" << t
        << " : vector<2xf32> to vector<2xf16>\n"
        << "            " << out_w << " = spirv.Bitcast %hv_" << t << " : vector<2xf16> to i32\n";
  }
}

// Unpack 1 packed i32 word (dt=1 bf16, dt=2 f16) -> 2 f32s. Requires %c16, %c_hi16.
inline void emit_unpack_i32_2f(std::ostringstream& out, const std::string& t, int dt,
                               const std::string& w, const std::string& f0,
                               const std::string& f1) {
  if (dt == 1) {
    out << "            %ul_" << t << " = spirv.ShiftLeftLogical " << w << ", %c16 : i32, i32\n"
        << "            %uh_" << t << " = spirv.BitwiseAnd " << w << ", %c_hi16 : i32\n"
        << "            " << f0 << " = spirv.Bitcast %ul_" << t << " : i32 to f32\n"
        << "            " << f1 << " = spirv.Bitcast %uh_" << t << " : i32 to f32\n";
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

// Pow2-fast unsigned div/mod: q = val / d, r = val % d (d >= 1). Requires %c0, %c1, %v_q, %v_r.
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

// Exact NaN-propagating f32 max (NaN wins over everything).
inline void emit_nan_max(std::ostringstream& out, const std::string& t, const std::string& a,
                         const std::string& b, const std::string& res) {
  out << "            %nm_an_" << t << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
      << "            %nm_gt_" << t << " = spirv.FOrdGreaterThan " << a << ", " << b << " : f32\n"
      << "            %nm_tk_" << t << " = spirv.LogicalOr %nm_an_" << t << ", %nm_gt_" << t
      << " : i1\n"
      << "            " << res << " = spirv.Select %nm_tk_" << t << ", " << a << ", " << b
      << " : i1, f32\n";
}

// Exact NaN-propagating f32 min (NaN wins over everything).
inline void emit_nan_min(std::ostringstream& out, const std::string& t, const std::string& a,
                         const std::string& b, const std::string& res) {
  out << "            %nn_an_" << t << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
      << "            %nn_lt_" << t << " = spirv.FOrdLessThan " << a << ", " << b << " : f32\n"
      << "            %nn_tk_" << t << " = spirv.LogicalOr %nn_an_" << t << ", %nn_lt_" << t
      << " : i1\n"
      << "            " << res << " = spirv.Select %nn_tk_" << t << ", " << a << ", " << b
      << " : i1, f32\n";
}

// Exact Chan's parallel Welford merge of (nA, mA, M2A) and (nB, mB, M2B) in FP32.
// Safe for nA == 0, nB == 0, Inf, NaN, and large constant offsets.
// Requires %z_f, %one_f.
inline void emit_chan_merge(std::ostringstream& out, const std::string& t, const std::string& nA,
                            const std::string& mA, const std::string& vA, const std::string& nB,
                            const std::string& mB, const std::string& vB, const std::string& out_n,
                            const std::string& out_m, const std::string& out_v) {
  out << "            " << out_n << " = spirv.FAdd " << nA << ", " << nB << " : f32\n"
      << "            %caz_" << t << " = spirv.FOrdEqual " << nA << ", %z_f : f32\n"
      << "            %cbz_" << t << " = spirv.FOrdEqual " << nB << ", %z_f : f32\n"
      << "            %ctz_" << t << " = spirv.FOrdEqual " << out_n << ", %z_f : f32\n"
      << "            %cden_" << t << " = spirv.Select %ctz_" << t << ", %one_f, " << out_n
      << " : i1, f32\n"
      << "            %cinv_" << t << " = spirv.FDiv %one_f, %cden_" << t << " : f32\n"
      << "            %cdm_" << t << " = spirv.FSub " << mB << ", " << mA << " : f32\n"
      << "            %cwB_" << t << " = spirv.FMul " << nB << ", %cinv_" << t << " : f32\n"
      << "            %cm0_" << t << " = spirv.GL.Fma %cdm_" << t << ", %cwB_" << t << ", " << mA
      << " : f32\n"
      << "            %cm1_" << t << " = spirv.Select %cbz_" << t << ", " << mA << ", %cm0_" << t
      << " : i1, f32\n"
      << "            " << out_m << " = spirv.Select %caz_" << t << ", " << mB << ", %cm1_" << t
      << " : i1, f32\n"
      << "            %cdm2_" << t << " = spirv.FMul %cdm_" << t << ", %cdm_" << t << " : f32\n"
      << "            %cnaB_" << t << " = spirv.FMul " << nA << ", %cwB_" << t << " : f32\n"
      << "            %cv0_" << t << " = spirv.FAdd " << vA << ", " << vB << " : f32\n"
      << "            %cv1_" << t << " = spirv.GL.Fma %cdm2_" << t << ", %cnaB_" << t << ", %cv0_"
      << t << " : f32\n"
      << "            %cv2_" << t << " = spirv.Select %cbz_" << t << ", " << vA << ", %cv1_" << t
      << " : i1, f32\n"
      << "            " << out_v << " = spirv.Select %caz_" << t << ", " << vB << ", %cv2_" << t
      << " : i1, f32\n";
}

// Exact FP32 Neumaier/TwoSum merge of compensated pairs (sA, cA) and (sB, cB).
// Requires %pinf_f.
inline void emit_twosum_merge(std::ostringstream& out, const std::string& t,
                              const std::string& sA, const std::string& cA,
                              const std::string& sB, const std::string& cB,
                              const std::string& out_s, const std::string& out_c) {
  out << "            " << out_s << " = spirv.FAdd " << sA << ", " << sB << " : f32\n"
      << "            %tsa_" << t << " = spirv.GL.FAbs " << sA << " : f32\n"
      << "            %tsb_" << t << " = spirv.GL.FAbs " << sB << " : f32\n"
      << "            %tsg_" << t << " = spirv.FOrdGreaterThanEqual %tsa_" << t << ", %tsb_" << t
      << " : f32\n"
      << "            %td1a_" << t << " = spirv.FSub " << sA << ", " << out_s << " : f32\n"
      << "            %td1_" << t << " = spirv.FAdd %td1a_" << t << ", " << sB << " : f32\n"
      << "            %td2a_" << t << " = spirv.FSub " << sB << ", " << out_s << " : f32\n"
      << "            %td2_" << t << " = spirv.FAdd %td2a_" << t << ", " << sA << " : f32\n"
      << "            %tdf_" << t << " = spirv.Select %tsg_" << t << ", %td1_" << t << ", %td2_"
      << t << " : i1, f32\n"
      << "            %tat_" << t << " = spirv.GL.FAbs " << out_s << " : f32\n"
      << "            %tfin_" << t << " = spirv.FOrdLessThan %tat_" << t << ", %pinf_f : f32\n"
      << "            %tcs_" << t << " = spirv.FAdd " << cA << ", " << cB << " : f32\n"
      << "            %tcn_" << t << " = spirv.FAdd %tcs_" << t << ", %tdf_" << t << " : f32\n"
      << "            " << out_c << " = spirv.Select %tfin_" << t << ", %tcn_" << t << ", %tcs_"
      << t << " : i1, f32\n";
}

// Wave32/64 portable WG sum of a single f32 using @shRed[slot_base..slot_base+3].
// Requires %is64, %ln0, %wp, %c0..%c4, %c8, %c16, %c32, %shRed, %z_f.
inline void emit_wg_sum_f32_p(std::ostringstream& out, const std::string& t,
                              const std::string& in_val, const char* wgRedTy,
                              const std::string& out_val, int slot_base = 0) {
  out << "            %m32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %w64s_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_val
      << ", %m32_" << t << " : f32, i32\n"
      << "            %w64a_" << t << " = spirv.FAdd " << in_val << ", %w64s_" << t << " : f32\n"
      << "            %w0_" << t << " = spirv.Select %is64, %w64a_" << t << ", " << in_val
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cur = "%w0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string nxt = "%" + sp + "_nx";
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.FAdd " << cur << ", %" << sp << "_sh : f32\n";
    cur = nxt;
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^ws_" << t << ", ^we_" << t << "\n"
      << "            ^ws_" << t << ":\n";
  if (slot_base == 0) {
    out << "              %wp_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRedTy
        << ", i32 -> " << kPWgF32 << "\n";
  } else {
    out << "              %wsb_" << t << " = spirv.Constant " << slot_base << " : i32\n"
        << "              %wsi_" << t << " = spirv.IAdd %wp, %wsb_" << t << " : i32\n"
        << "              %wp_" << t << " = spirv.AccessChain %shRed[%wsi_" << t << "] : " << wgRedTy
        << ", i32 -> " << kPWgF32 << "\n";
  }
  out << "              spirv.Store \"Workgroup\" %wp_" << t << ", " << cur << " : f32\n"
      << "              spirv.Branch ^we_" << t << "\n"
      << "            ^we_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %rc" << w << "_" << t << " = spirv.Constant " << (slot_base + w)
        << " : i32\n"
        << "            %rp" << w << "_" << t << " = spirv.AccessChain %shRed[%rc" << w << "_" << t
        << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %rv" << w << "_" << t << " = spirv.Load \"Workgroup\" %rp" << w << "_" << t
        << " : f32\n";
  }
  out << "            %r01_" << t << " = spirv.FAdd %rv0_" << t << ", %rv1_" << t << " : f32\n"
      << "            %r23_" << t << " = spirv.FAdd %rv2_" << t << ", %rv3_" << t << " : f32\n"
      << "            %r03_" << t << " = spirv.FAdd %r01_" << t << ", %r23_" << t << " : f32\n"
      << "            " << out_val << " = spirv.Select %is64, %r01_" << t << ", %r03_" << t
      << " : i1, f32\n";
}

// Wave32/64 portable WG Chan/Welford merge of (n, m, M2) using @shRed[12 x f32]
// (slots [0..3]=n, [4..7]=m, [8..11]=M2). 1 SINGLE BARRIER!
inline void emit_wg_chan_merge_p(std::ostringstream& out, const std::string& t,
                                 const std::string& in_n, const std::string& in_m,
                                 const std::string& in_v, const char* wgRedTy,
                                 const std::string& out_n, const std::string& out_m,
                                 const std::string& out_v) {
  out << "            %cm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %c64n_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_n
      << ", %cm32_" << t << " : f32, i32\n"
      << "            %c64m_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_m
      << ", %cm32_" << t << " : f32, i32\n"
      << "            %c64v_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_v
      << ", %cm32_" << t << " : f32, i32\n";
  emit_chan_merge(out, t + "_64", in_n, in_m, in_v, "%c64n_" + t, "%c64m_" + t, "%c64v_" + t,
                  "%c64on_" + t, "%c64om_" + t, "%c64ov_" + t);
  out << "            %cn0_" << t << " = spirv.Select %is64, %c64on_" << t << ", " << in_n
      << " : i1, f32\n"
      << "            %cm0_" << t << " = spirv.Select %is64, %c64om_" << t << ", " << in_m
      << " : i1, f32\n"
      << "            %cv0_" << t << " = spirv.Select %is64, %c64ov_" << t << ", " << in_v
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cn = "%cn0_" + t, cm = "%cm0_" + t, cv = "%cv0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_on = spirv.GroupNonUniformShuffleXor <Subgroup> " << cn << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_om = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_ov = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n";
    emit_chan_merge(out, sp, cn, cm, cv, "%" + sp + "_on", "%" + sp + "_om", "%" + sp + "_ov",
                    "%" + sp + "_nn", "%" + sp + "_nm", "%" + sp + "_nv");
    cn = "%" + sp + "_nn";
    cm = "%" + sp + "_nm";
    cv = "%" + sp + "_nv";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^cws_" << t << ", ^cwe_" << t << "\n"
      << "            ^cws_" << t << ":\n"
      << "              %cwpn_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRedTy
      << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %cwpn_" << t << ", " << cn << " : f32\n"
      << "              %cwmi_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
      << "              %cwpm_" << t << " = spirv.AccessChain %shRed[%cwmi_" << t << "] : "
      << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %cwpm_" << t << ", " << cm << " : f32\n"
      << "              %cwvi_" << t << " = spirv.IAdd %wp, %c8 : i32\n"
      << "              %cwpv_" << t << " = spirv.AccessChain %shRed[%cwvi_" << t << "] : "
      << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %cwpv_" << t << ", " << cv << " : f32\n"
      << "              spirv.Branch ^cwe_" << t << "\n"
      << "            ^cwe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %cn_c" << w << "_" << t << " = spirv.Constant " << w << " : i32\n"
        << "            %cm_c" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "            %cv_c" << w << "_" << t << " = spirv.Constant " << (8 + w) << " : i32\n"
        << "            %cnp" << w << "_" << t << " = spirv.AccessChain %shRed[%cn_c" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %cmp" << w << "_" << t << " = spirv.AccessChain %shRed[%cm_c" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %cvp" << w << "_" << t << " = spirv.AccessChain %shRed[%cv_c" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %cnv" << w << "_" << t << " = spirv.Load \"Workgroup\" %cnp" << w << "_"
        << t << " : f32\n"
        << "            %cmv" << w << "_" << t << " = spirv.Load \"Workgroup\" %cmp" << w << "_"
        << t << " : f32\n"
        << "            %cvv" << w << "_" << t << " = spirv.Load \"Workgroup\" %cvp" << w << "_"
        << t << " : f32\n";
  }
  emit_chan_merge(out, t + "_01", "%cnv0_" + t, "%cmv0_" + t, "%cvv0_" + t, "%cnv1_" + t,
                  "%cmv1_" + t, "%cvv1_" + t, "%cn01_" + t, "%cm01_" + t, "%cv01_" + t);
  emit_chan_merge(out, t + "_23", "%cnv2_" + t, "%cmv2_" + t, "%cvv2_" + t, "%cnv3_" + t,
                  "%cmv3_" + t, "%cvv3_" + t, "%cn23_" + t, "%cm23_" + t, "%cv23_" + t);
  emit_chan_merge(out, t + "_03", "%cn01_" + t, "%cm01_" + t, "%cv01_" + t, "%cn23_" + t,
                  "%cm23_" + t, "%cv23_" + t, "%cn03_" + t, "%cm03_" + t, "%cv03_" + t);
  out << "            " << out_n << " = spirv.Select %is64, %cn01_" << t << ", %cn03_" << t
      << " : i1, f32\n"
      << "            " << out_m << " = spirv.Select %is64, %cm01_" << t << ", %cm03_" << t
      << " : i1, f32\n"
      << "            " << out_v << " = spirv.Select %is64, %cv01_" << t << ", %cv03_" << t
      << " : i1, f32\n";
}

// Zero-FDiv Wave32/64 portable equal-count Chan/Welford merge using @shRed[0..3]=m, [4..7]=m2.
// Precondition: ALL 128 threads in the WG have identical non-zero count `in_n` (e.g. cols % 1024 == 0).
// Uses `%half_f` = 0.5f. Zero FDiv instructions -> ~2x faster WG reduction on 1024/2048/4096 widths!
inline void emit_wg_chan_eq_p(std::ostringstream& out, const std::string& t,
                              const std::string& in_n, const std::string& in_m,
                              const std::string& in_v, const char* wgRedTy,
                              const std::string& out_m, const std::string& out_v) {
  auto merge_eq = [&](const std::string& s, const std::string& na, const std::string& ma,
                      const std::string& va, const std::string& mb, const std::string& vb,
                      const std::string& nn, const std::string& nm, const std::string& nv) {
    out << "            " << nn << " = spirv.FAdd " << na << ", " << na << " : f32\n"
        << "            %em_s_" << s << " = spirv.FAdd " << ma << ", " << mb << " : f32\n"
        << "            " << nm << " = spirv.FMul %em_s_" << s << ", %half_f : f32\n"
        << "            %em_d_" << s << " = spirv.FSub " << mb << ", " << ma << " : f32\n"
        << "            %em_hn_" << s << " = spirv.FMul " << na << ", %half_f : f32\n"
        << "            %em_d2_" << s << " = spirv.FMul %em_d_" << s << ", %em_d_" << s << " : f32\n"
        << "            %em_vs_" << s << " = spirv.FAdd " << va << ", " << vb << " : f32\n"
        << "            " << nv << " = spirv.GL.Fma %em_hn_" << s << ", %em_d2_" << s
        << ", %em_vs_" << s << " : f32\n";
  };
  out << "            %eqm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %eq64m_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_m
      << ", %eqm32_" << t << " : f32, i32\n"
      << "            %eq64v_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_v
      << ", %eqm32_" << t << " : f32, i32\n";
  merge_eq(t + "_64", in_n, in_m, in_v, "%eq64m_" + t, "%eq64v_" + t, "%eq64on_" + t,
           "%eq64om_" + t, "%eq64ov_" + t);
  out << "            %eqn0_" << t << " = spirv.Select %is64, %eq64on_" << t << ", " << in_n
      << " : i1, f32\n"
      << "            %eqm0_" << t << " = spirv.Select %is64, %eq64om_" << t << ", " << in_m
      << " : i1, f32\n"
      << "            %eqv0_" << t << " = spirv.Select %is64, %eq64ov_" << t << ", " << in_v
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cn = "%eqn0_" + t, cm = "%eqm0_" + t, cv = "%eqv0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_om = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_ov = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n";
    merge_eq(sp, cn, cm, cv, "%" + sp + "_om", "%" + sp + "_ov", "%" + sp + "_nn", "%" + sp + "_nm",
             "%" + sp + "_nv");
    cn = "%" + sp + "_nn";
    cm = "%" + sp + "_nm";
    cv = "%" + sp + "_nv";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^eqws_" << t << ", ^eqwe_" << t << "\n"
      << "            ^eqws_" << t << ":\n"
      << "              %eqwpm_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRedTy
      << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %eqwpm_" << t << ", " << cm << " : f32\n"
      << "              %eqwvi_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
      << "              %eqwpv_" << t << " = spirv.AccessChain %shRed[%eqwvi_" << t << "] : "
      << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %eqwpv_" << t << ", " << cv << " : f32\n"
      << "              spirv.Branch ^eqwe_" << t << "\n"
      << "            ^eqwe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %eqmc" << w << "_" << t << " = spirv.Constant " << w << " : i32\n"
        << "            %eqvc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "            %eqmp" << w << "_" << t << " = spirv.AccessChain %shRed[%eqmc" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %eqvp" << w << "_" << t << " = spirv.AccessChain %shRed[%eqvc" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %eqmv" << w << "_" << t << " = spirv.Load \"Workgroup\" %eqmp" << w << "_"
        << t << " : f32\n"
        << "            %eqvv" << w << "_" << t << " = spirv.Load \"Workgroup\" %eqvp" << w << "_"
        << t << " : f32\n";
  }
  merge_eq(t + "_01", cn, "%eqmv0_" + t, "%eqvv0_" + t, "%eqmv1_" + t, "%eqvv1_" + t,
           "%eqn01_" + t, "%eqm01_" + t, "%eqv01_" + t);
  merge_eq(t + "_23", cn, "%eqmv2_" + t, "%eqvv2_" + t, "%eqmv3_" + t, "%eqvv3_" + t,
           "%eqn23_" + t, "%eqm23_" + t, "%eqv23_" + t);
  merge_eq(t + "_03", "%eqn01_" + t, "%eqm01_" + t, "%eqv01_" + t, "%eqm23_" + t, "%eqv23_" + t,
           "%eqn03_" + t, "%eqm03_" + t, "%eqv03_" + t);
  out << "            " << out_m << " = spirv.Select %is64, %eqm01_" << t << ", %eqm03_" << t
      << " : i1, f32\n"
      << "            " << out_v << " = spirv.Select %is64, %eqv01_" << t << ", %eqv03_" << t
      << " : i1, f32\n";
}

// Wave32/64 portable WG TwoSum compensated sum using @shRed[8 x f32] (slots [0..3]=s, [4..7]=c).
inline void emit_wg_twosum_p(std::ostringstream& out, const std::string& t,
                             const std::string& in_s, const std::string& in_c,
                             const char* wgRedTy, const std::string& out_sum) {
  out << "            %tm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %t64s_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_s
      << ", %tm32_" << t << " : f32, i32\n"
      << "            %t64c_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_c
      << ", %tm32_" << t << " : f32, i32\n";
  emit_twosum_merge(out, t + "_64", in_s, in_c, "%t64s_" + t, "%t64c_" + t, "%t64os_" + t,
                    "%t64oc_" + t);
  out << "            %ts0_" << t << " = spirv.Select %is64, %t64os_" << t << ", " << in_s
      << " : i1, f32\n"
      << "            %tc0_" << t << " = spirv.Select %is64, %t64oc_" << t << ", " << in_c
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cs = "%ts0_" + t, cc = "%tc0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_os = spirv.GroupNonUniformShuffleXor <Subgroup> " << cs << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_oc = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc << ", "
        << masks[s] << " : f32, i32\n";
    emit_twosum_merge(out, sp, cs, cc, "%" + sp + "_os", "%" + sp + "_oc", "%" + sp + "_ns",
                      "%" + sp + "_nc");
    cs = "%" + sp + "_ns";
    cc = "%" + sp + "_nc";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^tws_" << t << ", ^twe_" << t << "\n"
      << "            ^tws_" << t << ":\n"
      << "              %twps_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRedTy
      << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %twps_" << t << ", " << cs << " : f32\n"
      << "              %twci_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
      << "              %twpc_" << t << " = spirv.AccessChain %shRed[%twci_" << t << "] : "
      << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %twpc_" << t << ", " << cc << " : f32\n"
      << "              spirv.Branch ^twe_" << t << "\n"
      << "            ^twe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %tsc" << w << "_" << t << " = spirv.Constant " << w << " : i32\n"
        << "            %tcc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "            %tsp" << w << "_" << t << " = spirv.AccessChain %shRed[%tsc" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %tcp" << w << "_" << t << " = spirv.AccessChain %shRed[%tcc" << w << "_"
        << t << "] : " << wgRedTy << ", i32 -> " << kPWgF32 << "\n"
        << "            %tsv" << w << "_" << t << " = spirv.Load \"Workgroup\" %tsp" << w << "_"
        << t << " : f32\n"
        << "            %tcv" << w << "_" << t << " = spirv.Load \"Workgroup\" %tcp" << w << "_"
        << t << " : f32\n";
  }
  emit_twosum_merge(out, t + "_01", "%tsv0_" + t, "%tcv0_" + t, "%tsv1_" + t, "%tcv1_" + t,
                    "%ts01_" + t, "%tc01_" + t);
  emit_twosum_merge(out, t + "_23", "%tsv2_" + t, "%tcv2_" + t, "%tsv3_" + t, "%tcv3_" + t,
                    "%ts23_" + t, "%tc23_" + t);
  emit_twosum_merge(out, t + "_03", "%ts01_" + t, "%tc01_" + t, "%ts23_" + t, "%tc23_" + t,
                    "%ts03_" + t, "%tc03_" + t);
  out << "            %tsf_" << t << " = spirv.Select %is64, %ts01_" << t << ", %ts03_" << t
      << " : i1, f32\n"
      << "            %tcf_" << t << " = spirv.Select %is64, %tc01_" << t << ", %tc03_" << t
      << " : i1, f32\n"
      << "            " << out_sum << " = spirv.FAdd %tsf_" << t << ", %tcf_" << t << " : f32\n";
}

}  // namespace b216


// =============================================================================
// PART A1: Upgraded Zero-Driver-Change Live Hotpath — LayerNorm & RMSNorm
//   Replaces `metaflux_general_layernorm_{f32,f16,bf16}` and
//            `metaflux_general_rmsnorm_{f32,f16,bf16}` (6 live kernels!)
//   100% ABI-preserving (9 params, in-place dst==x safe, out_f16/out_bf16).
//   6,192 B LDS (`384 x v4i` + `12 x f32`), 16 SG/SIMD, 0 spills, 0 Float64,
//   0 Int64, 0 atomics, Wave32 + Wave64 portable, 1-barrier Chan/Welford!
// =============================================================================
std::string build_b216_norm_spirv_mlir(const compiler::Kernel& kernel, bool is_rms,
                                       bool is_f16, bool is_bf16) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt = is_bf16 ? 1 : (is_f16 ? 2 : 0);
  const int kE = is_16bit ? 8 : 4;
  const int kSh = is_16bit ? 3 : 2;
  const int kMask = kE - 1;
  const int kMaxCachedVecs = 1024;  // 640 in regs (5/thr) + 384 in LDS = 4096 f32 or 8192 16b!
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbElem = is_bf16 ? b216::kSbI16 : (is_f16 ? b216::kSbF16 : b216::kSbF32);
  const char* const sbVec = is_16bit ? b216::kSbV4I32 : b216::kSbV4F32;
  const char* const vecTy = is_16bit ? "vector<4xi32>" : "vector<4xf32>";
  const char* const wgX = is_16bit ? "!spirv.ptr<!spirv.array<384 x vector<4xi32>>, Workgroup>"
                                   : "!spirv.ptr<!spirv.array<384 x vector<4xf32>>, Workgroup>";
  const char* const pWgV = is_16bit ? b216::kPWgV4I : b216::kPWgV4F;
  const char* const wgRed = "!spirv.ptr<!spirv.array<12 x f32>, Workgroup>";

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
      << "  spirv.GlobalVariable @shX : " << wgX << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n";
  // Preserve exact binding decorations: arg0..1 unannotated (in-place dst==x safe),
  // arg2..3 {non_writable}, arg4..8 {non_writable, restrict}.
  for (std::size_t i = 0U; i < 4U; ++i) {
    const char* const nw = (i >= 2U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : " << sbElem << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v bind(0, " << i << ")" << nw << " : " << sbVec << "\n";
    if (!is_16bit && i == 0U) {
      out << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
          << "  spirv.GlobalVariable @arg0_u2 bind(0, 0) : " << b216::kSbV2I32 << "\n";
    }
  }
  out << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << b216::kSbScalarF32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg8 bind(0, 8) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wm = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wm2 = spirv.Variable : !spirv.ptr<f32, Function>\n";
  for (int r = 0; r < 5; ++r) {
    out << "    %v_r" << r << " = spirv.Variable : !spirv.ptr<" << vecTy << ", Function>\n";
  }
  for (int k = 0; k < kE; ++k) {
    out << "    %v_g" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_b" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c_maxv = spirv.Constant " << kMaxCachedVecs << " : i32\n"
      << "    %c_sh = spirv.Constant " << kSh << " : i32\n"
      << "    %c_mk = spirv.Constant " << kMask << " : i32\n"
      << "    %c_kE = spirv.Constant " << kE << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shX = spirv.mlir.addressof @shX : " << wgX << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %row = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << "    %b" << i << " = spirv.mlir.addressof @arg" << i << " : " << sbElem << "\n"
        << "    %b" << i << "_v = spirv.mlir.addressof @arg" << i << "_v : " << sbVec << "\n";
  }
  if (!is_16bit) {
    out << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
        << "    %b0_u2 = spirv.mlir.addressof @arg0_u2 : " << b216::kSbV2I32 << "\n";
  }
  out << "    %p4 = spirv.mlir.addressof @arg4 : " << b216::kSbI32 << "\n"
      << "    %p4_0 = spirv.AccessChain %p4[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %cols = spirv.Load \"StorageBuffer\" %p4_0 : i32\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << b216::kSbScalarF32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << b216::kSbScalarF32 << ", i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "    %eps_f = spirv.Load \"StorageBuffer\" %p5_0 : f32\n"
      << "    %p6 = spirv.mlir.addressof @arg6 : " << b216::kSbI32 << "\n"
      << "    %p6_0 = spirv.AccessChain %p6[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %flags = spirv.Load \"StorageBuffer\" %p6_0 : i32\n"
      << "    %p7 = spirv.mlir.addressof @arg7 : " << b216::kSbI32 << "\n"
      << "    %p7_0 = spirv.AccessChain %p7[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %hb_i = spirv.Load \"StorageBuffer\" %p7_0 : i32\n"
      << "    %p8 = spirv.mlir.addressof @arg8 : " << b216::kSbI32 << "\n"
      << "    %p8_0 = spirv.AccessChain %p8[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %rows = spirv.Load \"StorageBuffer\" %p8_0 : i32\n"
      << "    %hg_b = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %has_g = spirv.INotEqual %hg_b, %c0 : i32\n"
      << "    %has_b = spirv.INotEqual %hb_i, %c0 : i32\n"
      << "    %o16_m = spirv.BitwiseAnd %flags, %c6 : i32\n"
      << "    %out_16b = spirv.INotEqual %o16_m, %c0 : i32\n"
      << "    %obf_m = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %out_bf16 = spirv.INotEqual %obf_m, %c0 : i32\n"
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %go_ok = spirv.LogicalAnd %row_ok, %cols_nz : i1\n";

  // Helper lambdas for unpacking/packing 16B vecs and accumulating stats
  auto emit_unpack_vec = [&](const std::string& t, const std::string& v_ssa, std::string e[8]) {
    for (int k = 0; k < kE; ++k) e[k] = "%" + t + "_e" + std::to_string(k);
    if (is_16bit) {
      for (int w = 0; w < 4; ++w) {
        out << "            %w" << w << "_" << t << " = spirv.CompositeExtract " << v_ssa << "[" << w
            << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, t + "_u" + std::to_string(w), dt,
                                 "%w" + std::to_string(w) + "_" + t, e[w * 2], e[w * 2 + 1]);
      }
    } else {
      for (int k = 0; k < 4; ++k) {
        out << "            " << e[k] << " = spirv.CompositeExtract " << v_ssa << "[" << k
            << " : i32] : vector<4xf32>\n";
      }
    }
  };

  auto emit_accum_vec = [&](const std::string& t, const std::string e[8], bool set_x0) {
    if (is_rms) {
      out << "            %sq0_" << t << " = spirv.Load \"Function\" %v_s2 : f32\n";
      std::string cur = "%sq0_" + t;
      for (int k = 0; k < kE; ++k) {
        const std::string nxt = "%sqn" + std::to_string(k) + "_" + t;
        out << "            " << nxt << " = spirv.GL.Fma " << e[k] << ", " << e[k] << ", " << cur
            << " : f32\n";
        cur = nxt;
      }
      out << "            spirv.Store \"Function\" %v_s2, " << cur << " : f32\n";
    } else {
      if (set_x0) {
        out << "            spirv.Store \"Function\" %v_x0, " << e[0] << " : f32\n";
      }
      const std::string x0 = set_x0 ? e[0] : ("%ax0_" + t);
      if (!set_x0) {
        out << "            " << x0 << " = spirv.Load \"Function\" %v_x0 : f32\n";
      }
      out << "            %as1_" << t << " = spirv.Load \"Function\" %v_s1 : f32\n"
          << "            %as2_" << t << " = spirv.Load \"Function\" %v_s2 : f32\n"
          << "            %ac0_" << t << " = spirv.Load \"Function\" %v_cnt : i32\n";
      std::string s1 = "%as1_" + t, s2 = "%as2_" + t;
      for (int k = 0; k < kE; ++k) {
        const std::string dk = "%ad" + std::to_string(k) + "_" + t;
        const std::string ns1 = "%as1n" + std::to_string(k) + "_" + t;
        const std::string ns2 = "%as2n" + std::to_string(k) + "_" + t;
        out << "            " << dk << " = spirv.FSub " << e[k] << ", " << x0 << " : f32\n"
            << "            " << ns1 << " = spirv.FAdd " << s1 << ", " << dk << " : f32\n"
            << "            " << ns2 << " = spirv.GL.Fma " << dk << ", " << dk << ", " << s2
            << " : f32\n";
        s1 = ns1;
        s2 = ns2;
      }
      out << "            %acn_" << t << " = spirv.IAdd %ac0_" << t << ", %c_kE : i32\n"
          << "            spirv.Store \"Function\" %v_s1, " << s1 << " : f32\n"
          << "            spirv.Store \"Function\" %v_s2, " << s2 << " : f32\n"
          << "            spirv.Store \"Function\" %v_cnt, %acn_" << t << " : i32\n";
    }
  };

  auto emit_store_vec_out = [&](const std::string& t, const std::string& vidx,
                                const std::string o[8]) {
    if (is_16bit) {
      for (int w = 0; w < 4; ++w) {
        b216::emit_pack_2f_i32(out, t + "_p" + std::to_string(w), dt, o[w * 2], o[w * 2 + 1],
                               "%pw" + std::to_string(w) + "_" + t);
      }
      out << "            %pk_" << t << " = spirv.CompositeConstruct %pw0_" << t << ", %pw1_" << t
          << ", %pw2_" << t << ", %pw3_" << t << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %dp_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx << "] : "
          << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %dp_" << t << ", %pk_" << t
          << " : vector<4xi32>\n";
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %out_16b, ^sv16_" << t << ", ^sv32_" << t << "\n"
          << "            ^sv16_" << t << ":\n"
          << "              %dpu_" << t << " = spirv.AccessChain %b0_u2[%c0, " << vidx << "] : "
          << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %out_bf16, ^svbf_" << t << ", ^svf16_" << t << "\n"
          << "              ^svbf_" << t << ":\n";
      b216::emit_pack_2f_i32(out, t + "_b0", 1, o[0], o[1], "%bw0_" + t);
      b216::emit_pack_2f_i32(out, t + "_b1", 1, o[2], o[3], "%bw1_" + t);
      out << "                %bpk_" << t << " = spirv.CompositeConstruct %bw0_" << t << ", %bw1_"
          << t << " : (i32, i32) -> vector<2xi32>\n"
          << "                spirv.Store \"StorageBuffer\" %dpu_" << t << ", %bpk_" << t
          << " : vector<2xi32>\n"
          << "                spirv.Branch ^sv16d_" << t << "\n"
          << "              ^svf16_" << t << ":\n";
      b216::emit_pack_2f_i32(out, t + "_h0", 2, o[0], o[1], "%hw0_" + t);
      b216::emit_pack_2f_i32(out, t + "_h1", 2, o[2], o[3], "%hw1_" + t);
      out << "                %hpk_" << t << " = spirv.CompositeConstruct %hw0_" << t << ", %hw1_"
          << t << " : (i32, i32) -> vector<2xi32>\n"
          << "                spirv.Store \"StorageBuffer\" %dpu_" << t << ", %hpk_" << t
          << " : vector<2xi32>\n"
          << "                spirv.Branch ^sv16d_" << t << "\n"
          << "              ^sv16d_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^svd_" << t << "\n"
          << "            ^sv32_" << t << ":\n"
          << "              %vf_" << t << " = spirv.CompositeConstruct " << o[0] << ", " << o[1]
          << ", " << o[2] << ", " << o[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              %dp_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx << "] : "
          << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %dp_" << t << ", %vf_" << t
          << " : vector<4xf32>\n"
          << "              spirv.Branch ^svd_" << t << "\n"
          << "            ^svd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
  };

  auto emit_apply_and_store_vec = [&](const std::string& t, const std::string& col_vidx,
                                      const std::string& dst_vidx, const std::string& x_vec,
                                      const std::string& mean_s, const std::string& rstd_s) {
    std::string xe[8], ge[8], be[8], oe[8];
    emit_unpack_vec(t + "_x", x_vec, xe);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_g, ^lg1_" << t << ", ^lg0_" << t << "\n"
        << "            ^lg1_" << t << ":\n"
        << "              %gp_" << t << " = spirv.AccessChain %b2_v[%c0, " << col_vidx << "] : "
        << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "              %gv_" << t << " = spirv.Load \"StorageBuffer\" %gp_" << t << " : "
        << vecTy << "\n";
    emit_unpack_vec(t + "_g", "%gv_" + t, ge);
    for (int k = 0; k < kE; ++k) {
      out << "              spirv.Store \"Function\" %v_g" << k << ", " << ge[k] << " : f32\n";
    }
    out << "              spirv.Branch ^lgd_" << t << "\n"
        << "            ^lg0_" << t << ":\n";
    for (int k = 0; k < kE; ++k) {
      out << "              spirv.Store \"Function\" %v_g" << k << ", %one_f : f32\n";
    }
    out << "              spirv.Branch ^lgd_" << t << "\n"
        << "            ^lgd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_b, ^lb1_" << t << ", ^lb0_" << t << "\n"
        << "            ^lb1_" << t << ":\n"
        << "              %bp_" << t << " = spirv.AccessChain %b3_v[%c0, " << col_vidx << "] : "
        << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "              %bv_" << t << " = spirv.Load \"StorageBuffer\" %bp_" << t << " : "
        << vecTy << "\n";
    emit_unpack_vec(t + "_b", "%bv_" + t, be);
    for (int k = 0; k < kE; ++k) {
      out << "              spirv.Store \"Function\" %v_b" << k << ", " << be[k] << " : f32\n";
    }
    out << "              spirv.Branch ^lbd_" << t << "\n"
        << "            ^lb0_" << t << ":\n";
    for (int k = 0; k < kE; ++k) {
      out << "              spirv.Store \"Function\" %v_b" << k << ", %z_f : f32\n";
    }
    out << "              spirv.Branch ^lbd_" << t << "\n"
        << "            ^lbd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    for (int k = 0; k < kE; ++k) {
      const std::string ks = std::to_string(k);
      oe[k] = "%yo" + ks + "_" + t;
      out << "            %gl" << ks << "_" << t << " = spirv.Load \"Function\" %v_g" << ks << " : f32\n"
          << "            %bl" << ks << "_" << t << " = spirv.Load \"Function\" %v_b" << ks << " : f32\n";
      if (is_rms) {
        out << "            %nm" << ks << "_" << t << " = spirv.FMul " << xe[k] << ", " << rstd_s
            << " : f32\n";
      } else {
        out << "            %df" << ks << "_" << t << " = spirv.FSub " << xe[k] << ", " << mean_s
            << " : f32\n"
            << "            %nm" << ks << "_" << t << " = spirv.FMul %df" << ks << "_" << t << ", "
            << rstd_s << " : f32\n";
      }
      out << "            " << oe[k] << " = spirv.GL.Fma %nm" << ks << "_" << t << ", %gl" << ks
          << "_" << t << ", %bl" << ks << "_" << t << " : f32\n";
    }
    emit_store_vec_out(t + "_st", dst_vidx, oe);
  };

  // Emit WG stats reduction (1 barrier!) producing %mean_<t> and %rstd_<t>
  auto emit_wg_finalize_stats = [&](const std::string& t, std::string& out_mean,
                                    std::string& out_rstd) {
    out_mean = "%mean_" + t;
    out_rstd = "%rstd_" + t;
    out << "            %nf_" << t << " = spirv.ConvertUToF %cols : i32 to f32\n";
    if (is_rms) {
      out << "            %tsq_" << t << " = spirv.Load \"Function\" %v_s2 : f32\n";
      b216::emit_wg_sum_f32_p(out, t + "_rms", "%tsq_" + t, wgRed, "%wsq_" + t);
      out << "            %msq_" << t << " = spirv.FDiv %wsq_" << t << ", %nf_" << t << " : f32\n"
          << "            %me_" << t << " = spirv.FAdd %msq_" << t << ", %eps_f : f32\n"
          << "            %sd_" << t << " = spirv.GL.Sqrt %me_" << t << " : f32\n"
          << "            " << out_rstd << " = spirv.FDiv %one_f, %sd_" << t << " : f32\n"
          << "            " << out_mean << " = spirv.FAdd %z_f, %z_f : f32\n";
    } else {
      out << "            %ci_" << t << " = spirv.Load \"Function\" %v_cnt : i32\n"
          << "            %cz_" << t << " = spirv.IEqual %ci_" << t << ", %c0 : i32\n"
          << "            %cn_" << t << " = spirv.ConvertUToF %ci_" << t << " : i32 to f32\n"
          << "            %cd_" << t << " = spirv.Select %cz_" << t << ", %one_f, %cn_" << t
          << " : i1, f32\n"
          << "            %cs1_" << t << " = spirv.Load \"Function\" %v_s1 : f32\n"
          << "            %cs2_" << t << " = spirv.Load \"Function\" %v_s2 : f32\n"
          << "            %cx0_" << t << " = spirv.Load \"Function\" %v_x0 : f32\n"
          << "            %cmd_" << t << " = spirv.FDiv %cs1_" << t << ", %cd_" << t << " : f32\n"
          << "            %cm0_" << t << " = spirv.FAdd %cx0_" << t << ", %cmd_" << t << " : f32\n"
          << "            %cm_" << t << " = spirv.Select %cz_" << t << ", %z_f, %cm0_" << t
          << " : i1, f32\n"
          << "            %cs1d_" << t << " = spirv.FMul %cs1_" << t << ", %cmd_" << t << " : f32\n"
          << "            %cv0_" << t << " = spirv.FSub %cs2_" << t << ", %cs1d_" << t << " : f32\n"
          << "            %cvneg_" << t << " = spirv.FOrdLessThan %cv0_" << t << ", %z_f : f32\n"
          << "            %cv1_" << t << " = spirv.Select %cvneg_" << t << ", %z_f, %cv0_" << t
          << " : i1, f32\n"
          << "            %cv_" << t << " = spirv.Select %cz_" << t << ", %z_f, %cv1_" << t
          << " : i1, f32\n"
          << "            %eqm_" << t << " = spirv.BitwiseAnd %nV, %c127 : i32\n"
          << "            %eqz_" << t << " = spirv.IEqual %eqm_" << t << ", %c0 : i32\n"
          << "            %eqnz_" << t << " = spirv.INotEqual %nV, %c0 : i32\n"
          << "            %eq0_" << t << " = spirv.LogicalAnd %is_vec, %eqz_" << t << " : i1\n"
          << "            %eqok_" << t << " = spirv.LogicalAnd %eq0_" << t << ", %eqnz_" << t << " : i1\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %eqok_" << t << ", ^cheq_" << t << ", ^chgn_" << t << "\n"
          << "            ^cheq_" << t << ":\n";
      b216::emit_wg_chan_eq_p(out, t + "_eq", "%cn_" + t, "%cm_" + t, "%cv_" + t, wgRed,
                              "%eq_m_" + t, "%eq_v_" + t);
      out << "              spirv.Store \"Function\" %v_wm, %eq_m_" << t << " : f32\n"
          << "              spirv.Store \"Function\" %v_wm2, %eq_v_" << t << " : f32\n"
          << "              spirv.Branch ^chd_" << t << "\n"
          << "            ^chgn_" << t << ":\n";
      b216::emit_wg_chan_merge_p(out, t + "_ch", "%cn_" + t, "%cm_" + t, "%cv_" + t, wgRed,
                                 "%wn_" + t, "%gn_m_" + t, "%gn_v_" + t);
      out << "              spirv.Store \"Function\" %v_wm, %gn_m_" << t << " : f32\n"
          << "              spirv.Store \"Function\" %v_wm2, %gn_v_" << t << " : f32\n"
          << "              spirv.Branch ^chd_" << t << "\n"
          << "            ^chd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            " << out_mean << " = spirv.Load \"Function\" %v_wm : f32\n"
          << "            %wm2_" << t << " = spirv.Load \"Function\" %v_wm2 : f32\n"
          << "            %var_" << t << " = spirv.FDiv %wm2_" << t << ", %nf_" << t << " : f32\n"
          << "            %ve_" << t << " = spirv.FAdd %var_" << t << ", %eps_f : f32\n"
          << "            %sd_" << t << " = spirv.GL.Sqrt %ve_" << t << " : f32\n"
          << "            " << out_rstd << " = spirv.FDiv %one_f, %sd_" << t << " : f32\n";
    }
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %rbase = spirv.IMul %row, %cols : i32\n"
      << "      %cmk = spirv.BitwiseAnd %cols, %c_mk : i32\n"
      << "      %is_vec = spirv.IEqual %cmk, %c0 : i32\n"
      << "      %nV = spirv.ShiftRightLogical %cols, %c_sh : i32, i32\n"
      << "      %rbaseV = spirv.IMul %row, %nV : i32\n"
      << "      %le_cached = spirv.ULessThanEqual %nV, %c_maxv : i32\n"
      << "      %use_cached = spirv.LogicalAnd %is_vec, %le_cached : i1\n"
      << "      spirv.Store \"Function\" %v_s1, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_s2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_x0, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %use_cached, ^path_cached, ^path_other\n"
      // =========================================================================
      // PATH 1: 1-DRAM-read Register+LDS Cached (cols <= 4096 f32 / 8192 16b!)
      //   0 LDS traffic for cols <= 2560 f32 / 5120 16b; ds_store/load_b128 above!
      // =========================================================================
      << "      ^path_cached:\n";
  // Pass 1: 5 unrolled register slots + LDS loop
  const char* const off_c[5] = {"%c0", "%c128", "%c256", "%c384", "%c512"};
  for (int r = 0; r < 5; ++r) {
    const std::string rs = std::to_string(r);
    const std::string jv = (r == 0) ? "%tid" : ("%c1j_" + rs);
    if (r > 0) {
      out << "        " << jv << " = spirv.IAdd %tid, " << off_c[r] << " : i32\n";
    }
    out << "        %c1ok_" << rs << " = spirv.ULessThan " << jv << ", %nV : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %c1ok_" << rs << ", ^c1r" << rs << ", ^c1d" << rs << "\n"
        << "        ^c1r" << rs << ":\n"
        << "          %c1gi_" << rs << " = spirv.IAdd %rbaseV, " << jv << " : i32\n"
        << "          %c1xp_" << rs << " = spirv.AccessChain %b1_v[%c0, %c1gi_" << rs << "] : "
        << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "          %c1xv_" << rs << " = spirv.Load \"StorageBuffer\" %c1xp_" << rs << " : "
        << vecTy << "\n"
        << "          spirv.Store \"Function\" %v_r" << rs << ", %c1xv_" << rs << " : " << vecTy << "\n";
    std::string xe[8];
    emit_unpack_vec("c1r" + rs, "%c1xv_" + rs, xe);
    emit_accum_vec("c1r" + rs, xe, r == 0);
    out << "          spirv.Branch ^c1d" << rs << "\n"
        << "        ^c1d" << rs << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }
  out << "        %c1_j0 = spirv.IAdd %tid, %c640 : i32\n"
      << "        spirv.Store \"Function\" %v_j, %c1_j0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^c1lh\n"
      << "        ^c1lh:\n"
      << "          %c1lj = spirv.Load \"Function\" %v_j : i32\n"
      << "          %c1llt = spirv.ULessThan %c1lj, %nV : i32\n"
      << "          spirv.BranchConditional %c1llt, ^c1lb, ^c1le\n"
      << "        ^c1lb:\n"
      << "          %c1lgi = spirv.IAdd %rbaseV, %c1lj : i32\n"
      << "          %c1lxp = spirv.AccessChain %b1_v[%c0, %c1lgi] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "          %c1lxv = spirv.Load \"StorageBuffer\" %c1lxp : " << vecTy << "\n"
      << "          %c1lsi = spirv.ISub %c1lj, %c640 : i32\n"
      << "          %c1lsp = spirv.AccessChain %shX[%c1lsi] : " << wgX << ", i32 -> " << pWgV << "\n"
      << "          spirv.Store \"Workgroup\" %c1lsp, %c1lxv : " << vecTy << "\n";
  {
    std::string xe[8];
    emit_unpack_vec("c1l", "%c1lxv", xe);
    emit_accum_vec("c1l", xe, false);
  }
  out << "          spirv.Branch ^c1lc\n"
      << "        ^c1lc:\n"
      << "          %c1ljn = spirv.IAdd %c1lj, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %c1ljn : i32\n"
      << "          spirv.Branch ^c1lh\n"
      << "        ^c1le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  std::string c_mean, c_rstd;
  emit_wg_finalize_stats("ca", c_mean, c_rstd);
  // Pass 2: normalize & write from registers + LDS
  for (int r = 0; r < 5; ++r) {
    const std::string rs = std::to_string(r);
    const std::string jv = (r == 0) ? "%tid" : ("%c2j_" + rs);
    if (r > 0) {
      out << "        " << jv << " = spirv.IAdd %tid, " << off_c[r] << " : i32\n";
    }
    out << "        %c2ok_" << rs << " = spirv.ULessThan " << jv << ", %nV : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %c2ok_" << rs << ", ^c2r" << rs << ", ^c2d" << rs << "\n"
        << "        ^c2r" << rs << ":\n"
        << "          %c2xv_" << rs << " = spirv.Load \"Function\" %v_r" << rs << " : " << vecTy << "\n"
        << "          %c2gi_" << rs << " = spirv.IAdd %rbaseV, " << jv << " : i32\n";
    emit_apply_and_store_vec("c2r" + rs, jv, "%c2gi_" + rs, "%c2xv_" + rs, c_mean, c_rstd);
    out << "          spirv.Branch ^c2d" << rs << "\n"
        << "        ^c2d" << rs << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }
  out << "        spirv.Store \"Function\" %v_j, %c1_j0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^c2lh\n"
      << "        ^c2lh:\n"
      << "          %c2lj = spirv.Load \"Function\" %v_j : i32\n"
      << "          %c2llt = spirv.ULessThan %c2lj, %nV : i32\n"
      << "          spirv.BranchConditional %c2llt, ^c2lb, ^c2le\n"
      << "        ^c2lb:\n"
      << "          %c2lsi = spirv.ISub %c2lj, %c640 : i32\n"
      << "          %c2lsp = spirv.AccessChain %shX[%c2lsi] : " << wgX << ", i32 -> " << pWgV << "\n"
      << "          %c2lxv = spirv.Load \"Workgroup\" %c2lsp : " << vecTy << "\n"
      << "          %c2lgi = spirv.IAdd %rbaseV, %c2lj : i32\n";
  emit_apply_and_store_vec("c2l", "%c2lj", "%c2lgi", "%c2lxv", c_mean, c_rstd);
  out << "          spirv.Branch ^c2lc\n"
      << "        ^c2lc:\n"
      << "          %c2ljn = spirv.IAdd %c2lj, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %c2ljn : i32\n"
      << "          spirv.Branch ^c2lh\n"
      << "        ^c2le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_done\n"
      // =========================================================================
      // PATH 2 & 3: 2x-Pipelined 16B Vectorized Streaming (cols > 4096/8192)
      //             OR Scalar 1-Barrier Chan/Welford Fallback (odd cols)
      // =========================================================================
      << "      ^path_other:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_vec, ^stream_vec, ^stream_sc\n"
      << "        ^stream_vec:\n"
      // Peel first iter (j = tid < nV guaranteed since nV > 1024 > 128!) to set %v_x0 branchlessly!
      << "          %sv1_g0 = spirv.IAdd %rbaseV, %tid : i32\n"
      << "          %sv1_p0 = spirv.AccessChain %b1_v[%c0, %sv1_g0] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "          %sv1_v0 = spirv.Load \"StorageBuffer\" %sv1_p0 : " << vecTy << "\n";
  {
    std::string xe[8];
    emit_unpack_vec("sv1p0", "%sv1_v0", xe);
    emit_accum_vec("sv1p0", xe, true);
  }
  out << "          %sv_j1 = spirv.IAdd %tid, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %sv_j1 : i32\n"
      << "          %sv_nv_m128 = spirv.ISub %nV, %c128 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^sv1q_h\n"
      << "          ^sv1q_h:\n"
      << "            %sv1q_j = spirv.Load \"Function\" %v_j : i32\n"
      << "            %sv1q_lt = spirv.ULessThan %sv1q_j, %sv_nv_m128 : i32\n"
      << "            spirv.BranchConditional %sv1q_lt, ^sv1q_b, ^sv1q_e\n"
      << "          ^sv1q_b:\n"
      << "            %sv1q_j1 = spirv.IAdd %sv1q_j, %c128 : i32\n"
      << "            %sv1q_g0 = spirv.IAdd %rbaseV, %sv1q_j : i32\n"
      << "            %sv1q_g1 = spirv.IAdd %rbaseV, %sv1q_j1 : i32\n"
      << "            %sv1q_p0 = spirv.AccessChain %b1_v[%c0, %sv1q_g0] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv1q_p1 = spirv.AccessChain %b1_v[%c0, %sv1q_g1] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv1q_v0 = spirv.Load \"StorageBuffer\" %sv1q_p0 : " << vecTy << "\n"
      << "            %sv1q_v1 = spirv.Load \"StorageBuffer\" %sv1q_p1 : " << vecTy << "\n";
  {
    std::string xe0[8], xe1[8];
    emit_unpack_vec("sv1q0", "%sv1q_v0", xe0);
    emit_accum_vec("sv1q0", xe0, false);
    emit_unpack_vec("sv1q1", "%sv1q_v1", xe1);
    emit_accum_vec("sv1q1", xe1, false);
  }
  out << "            spirv.Branch ^sv1q_c\n"
      << "          ^sv1q_c:\n"
      << "            %sv1q_jn = spirv.IAdd %sv1q_j, %c256 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sv1q_jn : i32\n"
      << "            spirv.Branch ^sv1q_h\n"
      << "          ^sv1q_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Tail single vector if remaining
      << "          %sv1t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "          %sv1t_lt = spirv.ULessThan %sv1t_j, %nV : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sv1t_lt, ^sv1t_b, ^sv1t_e\n"
      << "          ^sv1t_b:\n"
      << "            %sv1t_g = spirv.IAdd %rbaseV, %sv1t_j : i32\n"
      << "            %sv1t_p = spirv.AccessChain %b1_v[%c0, %sv1t_g] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv1t_v = spirv.Load \"StorageBuffer\" %sv1t_p : " << vecTy << "\n";
  {
    std::string xe[8];
    emit_unpack_vec("sv1t", "%sv1t_v", xe);
    emit_accum_vec("sv1t", xe, false);
  }
  out << "            spirv.Branch ^sv1t_e\n"
      << "          ^sv1t_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  std::string sv_mean, sv_rstd;
  emit_wg_finalize_stats("sv", sv_mean, sv_rstd);
  // Pass 2: 2x-pipelined streaming normalize + store
  out << "          spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^sv2q_h\n"
      << "          ^sv2q_h:\n"
      << "            %sv2q_j = spirv.Load \"Function\" %v_j : i32\n"
      << "            %sv2q_lt = spirv.ULessThan %sv2q_j, %sv_nv_m128 : i32\n"
      << "            spirv.BranchConditional %sv2q_lt, ^sv2q_b, ^sv2q_e\n"
      << "          ^sv2q_b:\n"
      << "            %sv2q_j1 = spirv.IAdd %sv2q_j, %c128 : i32\n"
      << "            %sv2q_g0 = spirv.IAdd %rbaseV, %sv2q_j : i32\n"
      << "            %sv2q_g1 = spirv.IAdd %rbaseV, %sv2q_j1 : i32\n"
      << "            %sv2q_p0 = spirv.AccessChain %b1_v[%c0, %sv2q_g0] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv2q_p1 = spirv.AccessChain %b1_v[%c0, %sv2q_g1] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv2q_v0 = spirv.Load \"StorageBuffer\" %sv2q_p0 : " << vecTy << "\n"
      << "            %sv2q_v1 = spirv.Load \"StorageBuffer\" %sv2q_p1 : " << vecTy << "\n";
  emit_apply_and_store_vec("sv2q0", "%sv2q_j", "%sv2q_g0", "%sv2q_v0", sv_mean, sv_rstd);
  emit_apply_and_store_vec("sv2q1", "%sv2q_j1", "%sv2q_g1", "%sv2q_v1", sv_mean, sv_rstd);
  out << "            spirv.Branch ^sv2q_c\n"
      << "          ^sv2q_c:\n"
      << "            %sv2q_jn = spirv.IAdd %sv2q_j, %c256 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sv2q_jn : i32\n"
      << "            spirv.Branch ^sv2q_h\n"
      << "          ^sv2q_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %sv2t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "          %sv2t_lt = spirv.ULessThan %sv2t_j, %nV : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sv2t_lt, ^sv2t_b, ^sv2t_e\n"
      << "          ^sv2t_b:\n"
      << "            %sv2t_g = spirv.IAdd %rbaseV, %sv2t_j : i32\n"
      << "            %sv2t_p = spirv.AccessChain %b1_v[%c0, %sv2t_g] : " << sbVec
      << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "            %sv2t_v = spirv.Load \"StorageBuffer\" %sv2t_p : " << vecTy << "\n";
  emit_apply_and_store_vec("sv2t", "%sv2t_j", "%sv2t_g", "%sv2t_v", sv_mean, sv_rstd);
  out << "            spirv.Branch ^sv2t_e\n"
      << "          ^sv2t_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^other_done\n"
      // Scalar 1-barrier Chan/Welford fallback for arbitrary odd cols
      << "        ^stream_sc:\n"
      << "          spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^sc1_h\n"
      << "          ^sc1_h:\n"
      << "            %sc1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "            %sc1_lt = spirv.ULessThan %sc1_j, %cols : i32\n"
      << "            spirv.BranchConditional %sc1_lt, ^sc1_b, ^sc1_e\n"
      << "          ^sc1_b:\n"
      << "            %sc1_gi = spirv.IAdd %rbase, %sc1_j : i32\n";
  if (is_f16) {
    out << "            %sc1_p = spirv.AccessChain %b1[%c0, %sc1_gi] : " << b216::kSbF16
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "            %sc1_h = spirv.Load \"StorageBuffer\" %sc1_p : f16\n"
        << "            %sc1_x = spirv.FConvert %sc1_h : f16 to f32\n";
  } else {
    b216::emit_load_f32_dt(out, "sc1x", dt, "%b1", "%b1", "%sc1_gi", "%sc1_x");
  }
  if (is_rms) {
    out << "            %sc1_sq0 = spirv.Load \"Function\" %v_s2 : f32\n"
        << "            %sc1_sqn = spirv.GL.Fma %sc1_x, %sc1_x, %sc1_sq0 : f32\n"
        << "            spirv.Store \"Function\" %v_s2, %sc1_sqn : f32\n";
  } else {
    out << "            %sc1_c0 = spirv.Load \"Function\" %v_cnt : i32\n"
        << "            %sc1_f = spirv.IEqual %sc1_c0, %c0 : i32\n"
        << "            %sc1_x0p = spirv.Load \"Function\" %v_x0 : f32\n"
        << "            %sc1_x0 = spirv.Select %sc1_f, %sc1_x, %sc1_x0p : i1, f32\n"
        << "            spirv.Store \"Function\" %v_x0, %sc1_x0 : f32\n"
        << "            %sc1_d = spirv.FSub %sc1_x, %sc1_x0 : f32\n"
        << "            %sc1_s1p = spirv.Load \"Function\" %v_s1 : f32\n"
        << "            %sc1_s2p = spirv.Load \"Function\" %v_s2 : f32\n"
        << "            %sc1_s1n = spirv.FAdd %sc1_s1p, %sc1_d : f32\n"
        << "            %sc1_s2n = spirv.GL.Fma %sc1_d, %sc1_d, %sc1_s2p : f32\n"
        << "            %sc1_cn = spirv.IAdd %sc1_c0, %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_s1, %sc1_s1n : f32\n"
        << "            spirv.Store \"Function\" %v_s2, %sc1_s2n : f32\n"
        << "            spirv.Store \"Function\" %v_cnt, %sc1_cn : i32\n";
  }
  out << "            spirv.Branch ^sc1_c\n"
      << "          ^sc1_c:\n"
      << "            %sc1_jn = spirv.IAdd %sc1_j, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sc1_jn : i32\n"
      << "            spirv.Branch ^sc1_h\n"
      << "          ^sc1_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  std::string sc_mean, sc_rstd;
  emit_wg_finalize_stats("sc", sc_mean, sc_rstd);
  out << "          spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^sc2_h\n"
      << "          ^sc2_h:\n"
      << "            %sc2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "            %sc2_lt = spirv.ULessThan %sc2_j, %cols : i32\n"
      << "            spirv.BranchConditional %sc2_lt, ^sc2_b, ^sc2_e\n"
      << "          ^sc2_b:\n"
      << "            %sc2_gi = spirv.IAdd %rbase, %sc2_j : i32\n";
  if (is_f16) {
    out << "            %sc2_xp = spirv.AccessChain %b1[%c0, %sc2_gi] : " << b216::kSbF16
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "            %sc2_xh = spirv.Load \"StorageBuffer\" %sc2_xp : f16\n"
        << "            %sc2_x = spirv.FConvert %sc2_xh : f16 to f32\n";
  } else {
    b216::emit_load_f32_dt(out, "sc2x", dt, "%b1", "%b1", "%sc2_gi", "%sc2_x");
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_g, ^sc2g1, ^sc2g0\n"
      << "            ^sc2g1:\n";
  if (is_f16) {
    out << "              %sc2_gp = spirv.AccessChain %b2[%c0, %sc2_j] : " << b216::kSbF16
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "              %sc2_gh = spirv.Load \"StorageBuffer\" %sc2_gp : f16\n"
        << "              %sc2_gv = spirv.FConvert %sc2_gh : f16 to f32\n";
  } else {
    b216::emit_load_f32_dt(out, "sc2g", dt, "%b2", "%b2", "%sc2_j", "%sc2_gv");
  }
  out << "              spirv.Store \"Function\" %v_g0, %sc2_gv : f32\n"
      << "              spirv.Branch ^sc2gd\n"
      << "            ^sc2g0:\n"
      << "              spirv.Store \"Function\" %v_g0, %one_f : f32\n"
      << "              spirv.Branch ^sc2gd\n"
      << "            ^sc2gd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_b, ^sc2b1, ^sc2b0\n"
      << "            ^sc2b1:\n";
  if (is_f16) {
    out << "              %sc2_bp = spirv.AccessChain %b3[%c0, %sc2_j] : " << b216::kSbF16
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "              %sc2_bh = spirv.Load \"StorageBuffer\" %sc2_bp : f16\n"
        << "              %sc2_bv = spirv.FConvert %sc2_bh : f16 to f32\n";
  } else {
    b216::emit_load_f32_dt(out, "sc2b", dt, "%b3", "%b3", "%sc2_j", "%sc2_bv");
  }
  out << "              spirv.Store \"Function\" %v_b0, %sc2_bv : f32\n"
      << "              spirv.Branch ^sc2bd\n"
      << "            ^sc2b0:\n"
      << "              spirv.Store \"Function\" %v_b0, %z_f : f32\n"
      << "              spirv.Branch ^sc2bd\n"
      << "            ^sc2bd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sc2_gl = spirv.Load \"Function\" %v_g0 : f32\n"
      << "            %sc2_bl = spirv.Load \"Function\" %v_b0 : f32\n";
  if (is_rms) {
    out << "            %sc2_nm = spirv.FMul %sc2_x, " << sc_rstd << " : f32\n";
  } else {
    out << "            %sc2_df = spirv.FSub %sc2_x, " << sc_mean << " : f32\n"
        << "            %sc2_nm = spirv.FMul %sc2_df, " << sc_rstd << " : f32\n";
  }
  out << "            %sc2_o = spirv.GL.Fma %sc2_nm, %sc2_gl, %sc2_bl : f32\n";
  if (is_f16) {
    out << "            %sc2_oh = spirv.FConvert %sc2_o : f32 to f16\n"
        << "            %sc2_dp = spirv.AccessChain %b0[%c0, %sc2_gi] : " << b216::kSbF16
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sc2_dp, %sc2_oh : f16\n";
  } else if (is_bf16) {
    b216::emit_store_f32_dt(out, "sc2o", 1, "%b0", "%b0", "%sc2_gi", "%sc2_o");
  } else {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %out_16b, ^sc2o16, ^sc2o32\n"
        << "            ^sc2o16:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %out_bf16, ^sc2obf, ^sc2of16\n"
        << "              ^sc2obf:\n";
    b216::emit_store_f32_dt(out, "sc2bf", 1, "%b0", "%b0_i16", "%sc2_gi", "%sc2_o");
    out << "                spirv.Branch ^sc2o16d\n"
        << "              ^sc2of16:\n";
    b216::emit_store_f32_dt(out, "sc2f16", 2, "%b0", "%b0_i16", "%sc2_gi", "%sc2_o");
    out << "                spirv.Branch ^sc2o16d\n"
        << "              ^sc2o16d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sc2od\n"
        << "            ^sc2o32:\n";
    b216::emit_store_f32_dt(out, "sc2f32", 0, "%b0", "%b0_i16", "%sc2_gi", "%sc2_o");
    out << "              spirv.Branch ^sc2od\n"
        << "            ^sc2od:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            spirv.Branch ^sc2_c\n"
      << "          ^sc2_c:\n"
      << "            %sc2_jn = spirv.IAdd %sc2_j, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sc2_jn : i32\n"
      << "            spirv.Branch ^sc2_h\n"
      << "          ^sc2_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^other_done\n"
      << "        ^other_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_done\n"
      << "      ^path_done:\n"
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
      << "@__builtin_var_SubgroupSize__, @shX, @shRed";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_v";
  }
  if (!is_16bit) {
    out << ", @arg0_i16, @arg0_u2";
  }
  out << ", @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART A2: Upgraded Zero-Driver-Change Live Hotpath — Softmax & LogSoftmax F32
//   Replaces `metaflux_general_softmax_f32` (100% exact 5-param ABI).
//   6,176 B LDS (`384 x v4f` + `8 x f32`), 16 SG/SIMD, 0 spills, 0 Float64,
//   0 Int64, 0 atomics, Wave32 + Wave64 portable!
//   - Spatial (`bit29==1`): 16B `v4f` 4-pixel/thread 2-pass Online Softmax
//     (pow2 zero-UDiv + Exp2 + hoisted is_log) + scalar 2-pass Online fallback!
//   - Warp (`bit30==1 && cols<=256`): Wave32/64 portable, hoisted is_log!
//   - WG Cached (`cols<=4096 && cols%4==0`): 5 v4f/thread in regs + 384 v4f in LDS
//     (`ds_store_b128`/`ds_load_b128`), 1 DRAM read, 1 Exp2, 0 LDS for cols<=2560!
//   - WG Online (`cols>4096` or odd cols): 2x-pipelined 16B `v4f` Online Softmax
//     (1 barrier!) + hoisted is_log + safe Fma+Exp2!
// =============================================================================
std::string build_b216_softmax_f32_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgX = "!spirv.ptr<!spirv.array<384 x vector<4xf32>>, Workgroup>";
  const char* const wgRed = "!spirv.ptr<!spirv.array<8 x f32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shX : " << wgX << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_v bind(0, 1) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_d = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_d4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  for (int r = 0; r < 5; ++r) {
    out << "    %v_r" << r << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  }
  out << "    %v_reg = spirv.Variable : !spirv.ptr<!spirv.array<8 x f32>, Function>\n"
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
      << "    %c29 = spirv.Constant 29 : i32\n"
      << "    %c30 = spirv.Constant 30 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_spmask = spirv.Constant 536870911 : i32\n"
      << "    %c_rowmask = spirv.Constant 1073741823 : i32\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %lim_f = spirv.Constant 1.024000e+03 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %ninf_v4 = spirv.CompositeConstruct %ninf_f, %ninf_f, %ninf_f, %ninf_f : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shX = spirv.mlir.addressof @shX : " << wgX << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n"
      << "    %w32 = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %l32 = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_v = spirv.mlir.addressof @arg0_v : " << b216::kSbV4F32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_v = spirv.mlir.addressof @arg1_v : " << b216::kSbV4F32 << "\n"
      << "    %p2 = spirv.mlir.addressof @arg2 : " << b216::kSbI32 << "\n"
      << "    %p2_0 = spirv.AccessChain %p2[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %rf = spirv.Load \"StorageBuffer\" %p2_0 : i32\n"
      << "    %p3 = spirv.mlir.addressof @arg3 : " << b216::kSbI32 << "\n"
      << "    %p3_0 = spirv.AccessChain %p3[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %cols = spirv.Load \"StorageBuffer\" %p3_0 : i32\n"
      << "    %p4 = spirv.mlir.addressof @arg4 : " << b216::kSbI32 << "\n"
      << "    %p4_0 = spirv.AccessChain %p4[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %sp_S = spirv.Load \"StorageBuffer\" %p4_0 : i32\n"
      << "    %rows = spirv.BitwiseAnd %rf, %c_rowmask : i32\n"
      << "    %sp_outer = spirv.BitwiseAnd %rf, %c_spmask : i32\n"
      << "    %sp_sh = spirv.ShiftRightLogical %rf, %c29 : i32, i32\n"
      << "    %sp_b = spirv.BitwiseAnd %sp_sh, %c1 : i32\n"
      << "    %is_spatial = spirv.INotEqual %sp_b, %c0 : i32\n"
      << "    %lb = spirv.ShiftRightLogical %rf, %c31 : i32, i32\n"
      << "    %is_log = spirv.INotEqual %lb, %c0 : i32\n"
      << "    %wb0 = spirv.ShiftRightLogical %rf, %c30 : i32, i32\n"
      << "    %wb = spirv.BitwiseAnd %wb0, %c1 : i32\n"
      << "    %wflag = spirv.INotEqual %wb, %c0 : i32\n"
      << "    %cle256 = spirv.ULessThanEqual %cols, %c256 : i32\n"
      << "    %use_warp = spirv.LogicalAnd %wflag, %cle256 : i1\n"
      << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n";

  // Helper: WG NaN-preserving max (Wave32/64 portable, uses @shRed[0..3])
  auto emit_wg_max_p = [&](const std::string& t, const std::string& in_v,
                           const std::string& out_v) {
    out << "            %xm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
        << "            %x64s_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_v
        << ", %xm32_" << t << " : f32, i32\n";
    b216::emit_nan_max(out, t + "_64", in_v, "%x64s_" + t, "%x64m_" + t);
    out << "            %xm0_" << t << " = spirv.Select %is64, %x64m_" << t << ", " << in_v
        << " : i1, f32\n";
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cur = "%xm0_" + t;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = t + "_s" + std::to_string(s);
      out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
          << ", " << masks[s] << " : f32, i32\n";
      b216::emit_nan_max(out, sp, cur, "%" + sp + "_sh", "%" + sp + "_nx");
      cur = "%" + sp + "_nx";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ln0, ^xws_" << t << ", ^xwe_" << t << "\n"
        << "            ^xws_" << t << ":\n"
        << "              %xwp_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed
        << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %xwp_" << t << ", " << cur << " : f32\n"
        << "              spirv.Branch ^xwe_" << t << "\n"
        << "            ^xwe_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %xrp" << w << "_" << t << " = spirv.AccessChain %shRed[%c" << w << "] : "
          << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %xrv" << w << "_" << t << " = spirv.Load \"Workgroup\" %xrp" << w << "_"
          << t << " : f32\n";
    }
    b216::emit_nan_max(out, t + "_01", "%xrv0_" + t, "%xrv1_" + t, "%xr01_" + t);
    b216::emit_nan_max(out, t + "_23", "%xrv2_" + t, "%xrv3_" + t, "%xr23_" + t);
    b216::emit_nan_max(out, t + "_03", "%xr01_" + t, "%xr23_" + t, "%xr03_" + t);
    out << "            " << out_v << " = spirv.Select %is64, %xr01_" << t << ", %xr03_" << t
        << " : i1, f32\n";
  };

  // Helper: online merge of (m1, d1) and (m2, d2)
  auto emit_online_merge = [&](const std::string& t, const std::string& m1, const std::string& d1,
                               const std::string& m2, const std::string& d2,
                               const std::string& om, const std::string& od) {
    b216::emit_nan_max(out, t, m1, m2, om);
    out << "            %oni_" << t << " = spirv.FOrdEqual " << om << ", %ninf_f : f32\n"
        << "            %os1a_" << t << " = spirv.FSub " << m1 << ", " << om << " : f32\n"
        << "            %os1b_" << t << " = spirv.FMul %os1a_" << t << ", %log2e_f : f32\n"
        << "            %os1e_" << t << " = spirv.GL.Exp2 %os1b_" << t << " : f32\n"
        << "            %os1_" << t << " = spirv.Select %oni_" << t << ", %z_f, %os1e_" << t
        << " : i1, f32\n"
        << "            %os2a_" << t << " = spirv.FSub " << m2 << ", " << om << " : f32\n"
        << "            %os2b_" << t << " = spirv.FMul %os2a_" << t << ", %log2e_f : f32\n"
        << "            %os2e_" << t << " = spirv.GL.Exp2 %os2b_" << t << " : f32\n"
        << "            %os2_" << t << " = spirv.Select %oni_" << t << ", %z_f, %os2e_" << t
        << " : i1, f32\n"
        << "            %op1_" << t << " = spirv.FMul " << d1 << ", %os1_" << t << " : f32\n"
        << "            " << od << " = spirv.GL.Fma " << d2 << ", %os2_" << t << ", %op1_" << t
        << " : f32\n";
  };

  // Helper: WG online merge (1 barrier!, Wave32/64 portable, @shRed[0..3]=m, [4..7]=d)
  auto emit_wg_online_p = [&](const std::string& t, const std::string& im, const std::string& id,
                              const std::string& om, const std::string& od) {
    out << "            %om32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
        << "            %o64m_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << im
        << ", %om32_" << t << " : f32, i32\n"
        << "            %o64d_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << id
        << ", %om32_" << t << " : f32, i32\n";
    emit_online_merge(t + "_64", im, id, "%o64m_" + t, "%o64d_" + t, "%o64om_" + t, "%o64od_" + t);
    out << "            %om0_" << t << " = spirv.Select %is64, %o64om_" << t << ", " << im
        << " : i1, f32\n"
        << "            %od0_" << t << " = spirv.Select %is64, %o64od_" << t << ", " << id
        << " : i1, f32\n";
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cm = "%om0_" + t, cd = "%od0_" + t;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = t + "_s" + std::to_string(s);
      out << "            %" << sp << "_m = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
          << masks[s] << " : f32, i32\n"
          << "            %" << sp << "_d = spirv.GroupNonUniformShuffleXor <Subgroup> " << cd << ", "
          << masks[s] << " : f32, i32\n";
      emit_online_merge(sp, cm, cd, "%" + sp + "_m", "%" + sp + "_d", "%" + sp + "_nm",
                        "%" + sp + "_nd");
      cm = "%" + sp + "_nm";
      cd = "%" + sp + "_nd";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ln0, ^ows_" << t << ", ^owe_" << t << "\n"
        << "            ^ows_" << t << ":\n"
        << "              %owpm_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed
        << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %owpm_" << t << ", " << cm << " : f32\n"
        << "              %owdi_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
        << "              %owpd_" << t << " = spirv.AccessChain %shRed[%owdi_" << t << "] : "
        << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %owpd_" << t << ", " << cd << " : f32\n"
        << "              spirv.Branch ^owe_" << t << "\n"
        << "            ^owe_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %odc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
          << "            %omp" << w << "_" << t << " = spirv.AccessChain %shRed[%c" << w << "] : "
          << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %odp" << w << "_" << t << " = spirv.AccessChain %shRed[%odc" << w << "_"
          << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %omv" << w << "_" << t << " = spirv.Load \"Workgroup\" %omp" << w << "_"
          << t << " : f32\n"
          << "            %odv" << w << "_" << t << " = spirv.Load \"Workgroup\" %odp" << w << "_"
          << t << " : f32\n";
    }
    emit_online_merge(t + "_01", "%omv0_" + t, "%odv0_" + t, "%omv1_" + t, "%odv1_" + t,
                      "%om01_" + t, "%od01_" + t);
    emit_online_merge(t + "_23", "%omv2_" + t, "%odv2_" + t, "%omv3_" + t, "%odv3_" + t,
                      "%om23_" + t, "%od23_" + t);
    emit_online_merge(t + "_03", "%om01_" + t, "%od01_" + t, "%om23_" + t, "%od23_" + t,
                      "%om03_" + t, "%od03_" + t);
    out << "            " << om << " = spirv.Select %is64, %om01_" << t << ", %om03_" << t
        << " : i1, f32\n"
        << "            " << od << " = spirv.Select %is64, %od01_" << t << ", %od03_" << t
        << " : i1, f32\n";
  };

  // Helper: online update of (%v_m, %v_d) with a loaded vector<4xf32>
  auto emit_online_v4 = [&](const std::string& t, const std::string& vf) {
    for (int k = 0; k < 4; ++k) {
      out << "            %oe" << k << "_" << t << " = spirv.CompositeExtract " << vf << "[" << k
          << " : i32] : vector<4xf32>\n";
    }
    b216::emit_nan_max(out, t + "_01", "%oe0_" + t, "%oe1_" + t, "%om01_" + t);
    b216::emit_nan_max(out, t + "_23", "%oe2_" + t, "%oe3_" + t, "%om23_" + t);
    b216::emit_nan_max(out, t + "_vm", "%om01_" + t, "%om23_" + t, "%ovm_" + t);
    out << "            %omc_" << t << " = spirv.Load \"Function\" %v_m : f32\n"
        << "            %odc_" << t << " = spirv.Load \"Function\" %v_d : f32\n";
    b216::emit_nan_max(out, t + "_nm", "%omc_" + t, "%ovm_" + t, "%onm_" + t);
    out << "            %oni_" << t << " = spirv.FOrdEqual %onm_" << t << ", %ninf_f : f32\n"
        << "            %osc_a_" << t << " = spirv.FSub %omc_" << t << ", %onm_" << t << " : f32\n"
        << "            %osc_b_" << t << " = spirv.FMul %osc_a_" << t << ", %log2e_f : f32\n"
        << "            %osc_e_" << t << " = spirv.GL.Exp2 %osc_b_" << t << " : f32\n"
        << "            %osc_" << t << " = spirv.Select %oni_" << t << ", %z_f, %osc_e_" << t
        << " : i1, f32\n"
        << "            %od_s_" << t << " = spirv.FMul %odc_" << t << ", %osc_" << t << " : f32\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %oxd" << k << "_" << t << " = spirv.FSub %oe" << k << "_" << t
          << ", %onm_" << t << " : f32\n"
          << "            %oxl" << k << "_" << t << " = spirv.FMul %oxd" << k << "_" << t
          << ", %log2e_f : f32\n"
          << "            %oxe" << k << "_" << t << " = spirv.GL.Exp2 %oxl" << k << "_" << t
          << " : f32\n"
          << "            %oxv" << k << "_" << t << " = spirv.Select %oni_" << t << ", %z_f, %oxe"
          << k << "_" << t << " : i1, f32\n";
    }
    out << "            %os01_" << t << " = spirv.FAdd %oxv0_" << t << ", %oxv1_" << t << " : f32\n"
        << "            %os23_" << t << " = spirv.FAdd %oxv2_" << t << ", %oxv3_" << t << " : f32\n"
        << "            %os03_" << t << " = spirv.FAdd %os01_" << t << ", %os23_" << t << " : f32\n"
        << "            %odn_" << t << " = spirv.FAdd %od_s_" << t << ", %os03_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_m, %onm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_d, %odn_" << t << " : f32\n";
  };

  // Helper: transform v4f by (rmax, inv_d, lse, bias_l2, fma_ok) with hoisted is_log
  auto emit_sm_out_v4 = [&](const std::string& t, const std::string& vf, const std::string& dst_vi,
                            bool do_log, const std::string& rmax, const std::string& inv_d,
                            const std::string& lse_m, const std::string& bias_l2,
                            const std::string& fma_ok) {
    std::string o[4];
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "            %xe" << ks << "_" << t << " = spirv.CompositeExtract " << vf << "[" << k
          << " : i32] : vector<4xf32>\n";
      o[k] = "%yo" + ks + "_" + t;
      if (do_log) {
        out << "            " << o[k] << " = spirv.FSub %xe" << ks << "_" << t << ", " << lse_m
            << " : f32\n";
      } else {
        out << "            %df" << ks << "_" << t << " = spirv.FSub %xe" << ks << "_" << t << ", "
            << rmax << " : f32\n"
            << "            %l2s" << ks << "_" << t << " = spirv.FMul %df" << ks << "_" << t
            << ", %log2e_f : f32\n"
            << "            %l2f" << ks << "_" << t << " = spirv.GL.Fma %xe" << ks << "_" << t
            << ", %log2e_f, " << bias_l2 << " : f32\n"
            << "            %l2" << ks << "_" << t << " = spirv.Select " << fma_ok << ", %l2f"
            << ks << "_" << t << ", %l2s" << ks << "_" << t << " : i1, f32\n"
            << "            %ep" << ks << "_" << t << " = spirv.GL.Exp2 %l2" << ks << "_" << t
            << " : f32\n"
            << "            " << o[k] << " = spirv.FMul %ep" << ks << "_" << t << ", " << inv_d
            << " : f32\n";
      }
    }
    out << "            %ov_" << t << " = spirv.CompositeConstruct " << o[0] << ", " << o[1] << ", "
        << o[2] << ", " << o[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %dp_" << t << " = spirv.AccessChain %b0_v[%c0, " << dst_vi << "] : "
        << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp_" << t << ", %ov_" << t
        << " : vector<4xf32>\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %cols_nz, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_spatial, ^path_spatial, ^path_nonspatial\n"
      // =========================================================================
      // PATH S: Spatial Softmax / LogSoftmax (bit 29 = 1) — 2-Pass Online + 16B v4f!
      // =========================================================================
      << "      ^path_spatial:\n"
      << "        %sp_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "        %sp_gidx = spirv.IAdd %sp_wb, %tid : i32\n"
      << "        %sp_snz = spirv.INotEqual %sp_S, %c0 : i32\n"
      << "        %sp_sm4 = spirv.BitwiseAnd %sp_S, %c3 : i32\n"
      << "        %sp_s4ok = spirv.IEqual %sp_sm4, %c0 : i32\n"
      << "        %sp_vok = spirv.LogicalAnd %sp_snz, %sp_s4ok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sp_vok, ^sp_vec, ^sp_sc\n"
      // 16B v4f Spatial 2-Pass Online Softmax (4 adjacent pixels/thread!)
      << "        ^sp_vec:\n"
      << "          %spv_S4 = spirv.ShiftRightLogical %sp_S, %c2 : i32, i32\n"
      << "          %spv_tot = spirv.IMul %sp_outer, %spv_S4 : i32\n"
      << "          %spv_ok = spirv.ULessThan %sp_gidx, %spv_tot : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %spv_ok, ^spv_w, ^spv_d\n"
      << "          ^spv_w:\n";
  b216::emit_divmod_fast(out, "spv", "%sp_gidx", "%spv_S4", "%spv_n", "%spv_s4");
  out << "            %spv_cs = spirv.IMul %cols, %spv_S4 : i32\n"
      << "            %spv_nc = spirv.IMul %spv_n, %spv_cs : i32\n"
      << "            %spv_base = spirv.IAdd %spv_nc, %spv_s4 : i32\n"
      << "            spirv.Store \"Function\" %v_m4, %ninf_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_d4, %z_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^spv1_h\n"
      << "            ^spv1_h:\n"
      << "              %spv1_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %spv1_lt = spirv.ULessThan %spv1_c, %cols : i32\n"
      << "              spirv.BranchConditional %spv1_lt, ^spv1_b, ^spv1_e\n"
      << "            ^spv1_b:\n"
      << "              %spv1_o = spirv.IMul %spv1_c, %spv_S4 : i32\n"
      << "              %spv1_idx = spirv.IAdd %spv_base, %spv1_o : i32\n"
      << "              %spv1_p = spirv.AccessChain %b1_v[%c0, %spv1_idx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %spv1_xv = spirv.Load \"StorageBuffer\" %spv1_p : vector<4xf32>\n"
      << "              %spv1_mv = spirv.Load \"Function\" %v_m4 : vector<4xf32>\n"
      << "              %spv1_dv = spirv.Load \"Function\" %v_d4 : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %spv1_x" << ks << " = spirv.CompositeExtract %spv1_xv[" << k << " : i32] : vector<4xf32>\n"
        << "              %spv1_m" << ks << " = spirv.CompositeExtract %spv1_mv[" << k << " : i32] : vector<4xf32>\n"
        << "              %spv1_d" << ks << " = spirv.CompositeExtract %spv1_dv[" << k << " : i32] : vector<4xf32>\n";
    b216::emit_nan_max(out, "spv1_" + ks, "%spv1_m" + ks, "%spv1_x" + ks, "%spv1_nm" + ks);
    out << "              %spv1_ni" << ks << " = spirv.FOrdEqual %spv1_nm" << ks << ", %ninf_f : f32\n"
        << "              %spv1_dm" << ks << " = spirv.FSub %spv1_m" << ks << ", %spv1_nm" << ks << " : f32\n"
        << "              %spv1_dl" << ks << " = spirv.FMul %spv1_dm" << ks << ", %log2e_f : f32\n"
        << "              %spv1_de" << ks << " = spirv.GL.Exp2 %spv1_dl" << ks << " : f32\n"
        << "              %spv1_sc" << ks << " = spirv.Select %spv1_ni" << ks << ", %z_f, %spv1_de" << ks << " : i1, f32\n"
        << "              %spv1_dx" << ks << " = spirv.FSub %spv1_x" << ks << ", %spv1_nm" << ks << " : f32\n"
        << "              %spv1_xl" << ks << " = spirv.FMul %spv1_dx" << ks << ", %log2e_f : f32\n"
        << "              %spv1_xe" << ks << " = spirv.GL.Exp2 %spv1_xl" << ks << " : f32\n"
        << "              %spv1_xv" << ks << " = spirv.Select %spv1_ni" << ks << ", %z_f, %spv1_xe" << ks << " : i1, f32\n"
        << "              %spv1_nd" << ks << " = spirv.GL.Fma %spv1_d" << ks << ", %spv1_sc" << ks
        << ", %spv1_xv" << ks << " : f32\n";
  }
  out << "              %spv1_nmv = spirv.CompositeConstruct %spv1_nm0, %spv1_nm1, %spv1_nm2, %spv1_nm3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %spv1_ndv = spirv.CompositeConstruct %spv1_nd0, %spv1_nd1, %spv1_nd2, %spv1_nd3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_m4, %spv1_nmv : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_d4, %spv1_ndv : vector<4xf32>\n"
      << "              spirv.Branch ^spv1_c\n"
      << "            ^spv1_c:\n"
      << "              %spv1_cn = spirv.IAdd %spv1_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %spv1_cn : i32\n"
      << "              spirv.Branch ^spv1_h\n"
      << "            ^spv1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %spv_mv = spirv.Load \"Function\" %v_m4 : vector<4xf32>\n"
      << "            %spv_dv = spirv.Load \"Function\" %v_d4 : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "            %spv_m" << ks << " = spirv.CompositeExtract %spv_mv[" << k << " : i32] : vector<4xf32>\n"
        << "            %spv_d" << ks << " = spirv.CompositeExtract %spv_dv[" << k << " : i32] : vector<4xf32>\n"
        << "            %spv_inv" << ks << " = spirv.FDiv %one_f, %spv_d" << ks << " : f32\n"
        << "            %spv_lg" << ks << " = spirv.GL.Log %spv_d" << ks << " : f32\n"
        << "            %spv_lm" << ks << " = spirv.FAdd %spv_m" << ks << ", %spv_lg" << ks << " : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_log, ^spv2_lg, ^spv2_sm\n"
      << "            ^spv2_lg:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^spv2l_h\n"
      << "              ^spv2l_h:\n"
      << "                %spv2l_c = spirv.Load \"Function\" %v_j : i32\n"
      << "                %spv2l_lt = spirv.ULessThan %spv2l_c, %cols : i32\n"
      << "                spirv.BranchConditional %spv2l_lt, ^spv2l_b, ^spv2l_e\n"
      << "              ^spv2l_b:\n"
      << "                %spv2l_o = spirv.IMul %spv2l_c, %spv_S4 : i32\n"
      << "                %spv2l_idx = spirv.IAdd %spv_base, %spv2l_o : i32\n"
      << "                %spv2l_p = spirv.AccessChain %b1_v[%c0, %spv2l_idx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %spv2l_xv = spirv.Load \"StorageBuffer\" %spv2l_p : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %spv2l_x" << ks << " = spirv.CompositeExtract %spv2l_xv[" << k << " : i32] : vector<4xf32>\n"
        << "                %spv2l_y" << ks << " = spirv.FSub %spv2l_x" << ks << ", %spv_lm" << ks << " : f32\n";
  }
  out << "                %spv2l_ov = spirv.CompositeConstruct %spv2l_y0, %spv2l_y1, %spv2l_y2, %spv2l_y3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                %spv2l_dp = spirv.AccessChain %b0_v[%c0, %spv2l_idx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %spv2l_dp, %spv2l_ov : vector<4xf32>\n"
      << "                spirv.Branch ^spv2l_c\n"
      << "              ^spv2l_c:\n"
      << "                %spv2l_cn = spirv.IAdd %spv2l_c, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %spv2l_cn : i32\n"
      << "                spirv.Branch ^spv2l_h\n"
      << "              ^spv2l_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^spv2_d\n"
      << "            ^spv2_sm:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^spv2s_h\n"
      << "              ^spv2s_h:\n"
      << "                %spv2s_c = spirv.Load \"Function\" %v_j : i32\n"
      << "                %spv2s_lt = spirv.ULessThan %spv2s_c, %cols : i32\n"
      << "                spirv.BranchConditional %spv2s_lt, ^spv2s_b, ^spv2s_e\n"
      << "              ^spv2s_b:\n"
      << "                %spv2s_o = spirv.IMul %spv2s_c, %spv_S4 : i32\n"
      << "                %spv2s_idx = spirv.IAdd %spv_base, %spv2s_o : i32\n"
      << "                %spv2s_p = spirv.AccessChain %b1_v[%c0, %spv2s_idx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %spv2s_xv = spirv.Load \"StorageBuffer\" %spv2s_p : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %spv2s_x" << ks << " = spirv.CompositeExtract %spv2s_xv[" << k << " : i32] : vector<4xf32>\n"
        << "                %spv2s_d" << ks << " = spirv.FSub %spv2s_x" << ks << ", %spv_m" << ks << " : f32\n"
        << "                %spv2s_l" << ks << " = spirv.FMul %spv2s_d" << ks << ", %log2e_f : f32\n"
        << "                %spv2s_e" << ks << " = spirv.GL.Exp2 %spv2s_l" << ks << " : f32\n"
        << "                %spv2s_y" << ks << " = spirv.FMul %spv2s_e" << ks << ", %spv_inv" << ks << " : f32\n";
  }
  out << "                %spv2s_ov = spirv.CompositeConstruct %spv2s_y0, %spv2s_y1, %spv2s_y2, %spv2s_y3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                %spv2s_dp = spirv.AccessChain %b0_v[%c0, %spv2s_idx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %spv2s_dp, %spv2s_ov : vector<4xf32>\n"
      << "                spirv.Branch ^spv2s_c\n"
      << "              ^spv2s_c:\n"
      << "                %spv2s_cn = spirv.IAdd %spv2s_c, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %spv2s_cn : i32\n"
      << "                spirv.Branch ^spv2s_h\n"
      << "              ^spv2s_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^spv2_d\n"
      << "            ^spv2_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^spv_d\n"
      << "          ^spv_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sp_done\n"
      // Scalar Spatial 2-Pass Online Softmax (odd S)
      << "        ^sp_sc:\n"
      << "          %sps_tot = spirv.IMul %sp_outer, %sp_S : i32\n"
      << "          %sps_lt = spirv.ULessThan %sp_gidx, %sps_tot : i32\n"
      << "          %sps_ok = spirv.LogicalAnd %sps_lt, %sp_snz : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sps_ok, ^sps_w, ^sps_d\n"
      << "          ^sps_w:\n"
      << "            %sps_Ss = spirv.Select %sp_snz, %sp_S, %c1 : i1, i32\n";
  b216::emit_divmod_fast(out, "sps", "%sp_gidx", "%sps_Ss", "%sps_n", "%sps_s");
  out << "            %sps_cs = spirv.IMul %cols, %sp_S : i32\n"
      << "            %sps_nc = spirv.IMul %sps_n, %sps_cs : i32\n"
      << "            %sps_base = spirv.IAdd %sps_nc, %sps_s : i32\n"
      << "            spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_d, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sps1_h\n"
      << "            ^sps1_h:\n"
      << "              %sps1_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sps1_lt = spirv.ULessThan %sps1_c, %cols : i32\n"
      << "              spirv.BranchConditional %sps1_lt, ^sps1_b, ^sps1_e\n"
      << "            ^sps1_b:\n"
      << "              %sps1_o = spirv.IMul %sps1_c, %sp_S : i32\n"
      << "              %sps1_idx = spirv.IAdd %sps_base, %sps1_o : i32\n"
      << "              %sps1_p = spirv.AccessChain %b1[%c0, %sps1_idx] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %sps1_x = spirv.Load \"StorageBuffer\" %sps1_p : f32\n"
      << "              %sps1_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "              %sps1_dc = spirv.Load \"Function\" %v_d : f32\n";
  b216::emit_nan_max(out, "sps1", "%sps1_mc", "%sps1_x", "%sps1_nm");
  out << "              %sps1_ni = spirv.FOrdEqual %sps1_nm, %ninf_f : f32\n"
      << "              %sps1_dm = spirv.FSub %sps1_mc, %sps1_nm : f32\n"
      << "              %sps1_dl = spirv.FMul %sps1_dm, %log2e_f : f32\n"
      << "              %sps1_de = spirv.GL.Exp2 %sps1_dl : f32\n"
      << "              %sps1_sc = spirv.Select %sps1_ni, %z_f, %sps1_de : i1, f32\n"
      << "              %sps1_dx = spirv.FSub %sps1_x, %sps1_nm : f32\n"
      << "              %sps1_xl = spirv.FMul %sps1_dx, %log2e_f : f32\n"
      << "              %sps1_xe = spirv.GL.Exp2 %sps1_xl : f32\n"
      << "              %sps1_xv = spirv.Select %sps1_ni, %z_f, %sps1_xe : i1, f32\n"
      << "              %sps1_nd = spirv.GL.Fma %sps1_dc, %sps1_sc, %sps1_xv : f32\n"
      << "              spirv.Store \"Function\" %v_m, %sps1_nm : f32\n"
      << "              spirv.Store \"Function\" %v_d, %sps1_nd : f32\n"
      << "              spirv.Branch ^sps1_c\n"
      << "            ^sps1_c:\n"
      << "              %sps1_cn = spirv.IAdd %sps1_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sps1_cn : i32\n"
      << "              spirv.Branch ^sps1_h\n"
      << "            ^sps1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sps_m = spirv.Load \"Function\" %v_m : f32\n"
      << "            %sps_d = spirv.Load \"Function\" %v_d : f32\n"
      << "            %sps_inv = spirv.FDiv %one_f, %sps_d : f32\n"
      << "            %sps_lg = spirv.GL.Log %sps_d : f32\n"
      << "            %sps_lm = spirv.FAdd %sps_m, %sps_lg : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sps2_h\n"
      << "            ^sps2_h:\n"
      << "              %sps2_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sps2_lt = spirv.ULessThan %sps2_c, %cols : i32\n"
      << "              spirv.BranchConditional %sps2_lt, ^sps2_b, ^sps2_e\n"
      << "            ^sps2_b:\n"
      << "              %sps2_o = spirv.IMul %sps2_c, %sp_S : i32\n"
      << "              %sps2_idx = spirv.IAdd %sps_base, %sps2_o : i32\n"
      << "              %sps2_p = spirv.AccessChain %b1[%c0, %sps2_idx] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %sps2_x = spirv.Load \"StorageBuffer\" %sps2_p : f32\n"
      << "              %sps2_ol = spirv.FSub %sps2_x, %sps_lm : f32\n"
      << "              %sps2_dx = spirv.FSub %sps2_x, %sps_m : f32\n"
      << "              %sps2_xl = spirv.FMul %sps2_dx, %log2e_f : f32\n"
      << "              %sps2_ev = spirv.GL.Exp2 %sps2_xl : f32\n"
      << "              %sps2_op = spirv.FMul %sps2_ev, %sps_inv : f32\n"
      << "              %sps2_ov = spirv.Select %is_log, %sps2_ol, %sps2_op : i1, f32\n"
      << "              %sps2_dp = spirv.AccessChain %b0[%c0, %sps2_idx] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %sps2_dp, %sps2_ov : f32\n"
      << "              spirv.Branch ^sps2_c\n"
      << "            ^sps2_c:\n"
      << "              %sps2_cn = spirv.IAdd %sps2_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sps2_cn : i32\n"
      << "              spirv.Branch ^sps2_h\n"
      << "            ^sps2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sps_d\n"
      << "          ^sps_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sp_done\n"
      << "        ^sp_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_done\n"
      // =========================================================================
      // Non-Spatial Softmax / LogSoftmax (bit 29 = 0)
      // =========================================================================
      << "      ^path_nonspatial:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_warp, ^path_warp, ^path_wg\n"
      // PATH A: 32-lane sub-warp per row (cols <= 256, 0 barriers, Wave32 & Wave64 safe!)
      << "        ^path_warp:\n"
      << "          %wrow0 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "          %wrow = spirv.IAdd %wrow0, %w32 : i32\n"
      << "          %wrow_ok = spirv.ULessThan %wrow, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wrow_ok, ^w_work, ^w_done\n"
      << "          ^w_work:\n"
      << "            %w_rb = spirv.IMul %wrow, %cols : i32\n"
      << "            spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^wp1_h\n"
      << "            ^wp1_h:\n"
      << "              %wp1_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %wp1_lt = spirv.ULessThan %wp1_k, %c8 : i32\n"
      << "              spirv.BranchConditional %wp1_lt, ^wp1_b, ^wp1_e\n"
      << "            ^wp1_b:\n"
      << "              %wp1_c0 = spirv.ShiftLeftLogical %wp1_k, %c5 : i32, i32\n"
      << "              %wp1_c = spirv.IAdd %wp1_c0, %l32 : i32\n"
      << "              %wp1_ok = spirv.ULessThan %wp1_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wp1_ok, ^wp1_ld, ^wp1_sk\n"
      << "              ^wp1_ld:\n"
      << "                %wp1_gi = spirv.IAdd %w_rb, %wp1_c : i32\n"
      << "                %wp1_p = spirv.AccessChain %b1[%c0, %wp1_gi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %wp1_x = spirv.Load \"StorageBuffer\" %wp1_p : f32\n"
      << "                %wp1_rp = spirv.AccessChain %v_reg[%wp1_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                spirv.Store \"Function\" %wp1_rp, %wp1_x : f32\n"
      << "                %wp1_mc = spirv.Load \"Function\" %v_m : f32\n";
  b216::emit_nan_max(out, "wp1", "%wp1_mc", "%wp1_x", "%wp1_mn");
  out << "                spirv.Store \"Function\" %v_m, %wp1_mn : f32\n"
      << "                spirv.Branch ^wp1_sk\n"
      << "              ^wp1_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wp1_c\n"
      << "            ^wp1_c:\n"
      << "              %wp1_kn = spirv.IAdd %wp1_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %wp1_kn : i32\n"
      << "              spirv.Branch ^wp1_h\n"
      << "            ^wp1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %w_tm = spirv.Load \"Function\" %v_m : f32\n";
  // 32-lane sub-warp max (masks 16..1 work identically in Wave32 & Wave64!)
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cur = "%w_tm";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "wm" + std::to_string(s);
      const std::string nxt = (s == 4) ? "%w_rmax" : ("%" + sp + "_nx");
      out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
          << ", " << masks[s] << " : f32, i32\n";
      b216::emit_nan_max(out, sp, cur, "%" + sp + "_sh", nxt);
      cur = nxt;
    }
  }
  out << "            spirv.Store \"Function\" %v_d, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^wp2_h\n"
      << "            ^wp2_h:\n"
      << "              %wp2_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %wp2_lt = spirv.ULessThan %wp2_k, %c8 : i32\n"
      << "              spirv.BranchConditional %wp2_lt, ^wp2_b, ^wp2_e\n"
      << "            ^wp2_b:\n"
      << "              %wp2_c0 = spirv.ShiftLeftLogical %wp2_k, %c5 : i32, i32\n"
      << "              %wp2_c = spirv.IAdd %wp2_c0, %l32 : i32\n"
      << "              %wp2_ok = spirv.ULessThan %wp2_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wp2_ok, ^wp2_ex, ^wp2_sk\n"
      << "              ^wp2_ex:\n"
      << "                %wp2_rp = spirv.AccessChain %v_reg[%wp2_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                %wp2_x = spirv.Load \"Function\" %wp2_rp : f32\n"
      << "                %wp2_dx = spirv.FSub %wp2_x, %w_rmax : f32\n"
      << "                %wp2_l2 = spirv.FMul %wp2_dx, %log2e_f : f32\n"
      << "                %wp2_ev = spirv.GL.Exp2 %wp2_l2 : f32\n"
      << "                %wp2_sv = spirv.Select %is_log, %wp2_dx, %wp2_ev : i1, f32\n"
      << "                spirv.Store \"Function\" %wp2_rp, %wp2_sv : f32\n"
      << "                %wp2_dc = spirv.Load \"Function\" %v_d : f32\n"
      << "                %wp2_dn = spirv.FAdd %wp2_dc, %wp2_ev : f32\n"
      << "                spirv.Store \"Function\" %v_d, %wp2_dn : f32\n"
      << "                spirv.Branch ^wp2_sk\n"
      << "              ^wp2_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wp2_c\n"
      << "            ^wp2_c:\n"
      << "              %wp2_kn = spirv.IAdd %wp2_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %wp2_kn : i32\n"
      << "              spirv.Branch ^wp2_h\n"
      << "            ^wp2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %w_td = spirv.Load \"Function\" %v_d : f32\n";
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cur = "%w_td";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "wa" + std::to_string(s);
      const std::string nxt = (s == 4) ? "%w_rsum" : ("%" + sp + "_nx");
      out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
          << ", " << masks[s] << " : f32, i32\n"
          << "            " << nxt << " = spirv.FAdd " << cur << ", %" << sp << "_sh : f32\n";
      cur = nxt;
    }
  }
  out << "            %w_inv = spirv.FDiv %one_f, %w_rsum : f32\n"
      << "            %w_lse = spirv.GL.Log %w_rsum : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^wp3_h\n"
      << "            ^wp3_h:\n"
      << "              %wp3_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %wp3_lt = spirv.ULessThan %wp3_k, %c8 : i32\n"
      << "              spirv.BranchConditional %wp3_lt, ^wp3_b, ^wp3_e\n"
      << "            ^wp3_b:\n"
      << "              %wp3_c0 = spirv.ShiftLeftLogical %wp3_k, %c5 : i32, i32\n"
      << "              %wp3_c = spirv.IAdd %wp3_c0, %l32 : i32\n"
      << "              %wp3_ok = spirv.ULessThan %wp3_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wp3_ok, ^wp3_st, ^wp3_sk\n"
      << "              ^wp3_st:\n"
      << "                %wp3_rp = spirv.AccessChain %v_reg[%wp3_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                %wp3_v = spirv.Load \"Function\" %wp3_rp : f32\n"
      << "                %wp3_ol = spirv.FSub %wp3_v, %w_lse : f32\n"
      << "                %wp3_op = spirv.FMul %wp3_v, %w_inv : f32\n"
      << "                %wp3_o = spirv.Select %is_log, %wp3_ol, %wp3_op : i1, f32\n"
      << "                %wp3_gi = spirv.IAdd %w_rb, %wp3_c : i32\n"
      << "                %wp3_dp = spirv.AccessChain %b0[%c0, %wp3_gi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %wp3_dp, %wp3_o : f32\n"
      << "                spirv.Branch ^wp3_sk\n"
      << "              ^wp3_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wp3_c\n"
      << "            ^wp3_c:\n"
      << "              %wp3_kn = spirv.IAdd %wp3_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %wp3_kn : i32\n"
      << "              spirv.Branch ^wp3_h\n"
      << "            ^wp3_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^w_done\n"
      << "          ^w_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ns_done\n"
      // =========================================================================
      // PATH B & C: 1 WG per row (wid < rows)
      // =========================================================================
      << "        ^path_wg:\n"
      << "          %wg_ok = spirv.ULessThan %wid, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wg_ok, ^wg_work, ^wg_done\n"
      << "          ^wg_work:\n"
      << "            %rbase = spirv.IMul %wid, %cols : i32\n"
      << "            %cm4 = spirv.BitwiseAnd %cols, %c3 : i32\n"
      << "            %is_v4 = spirv.IEqual %cm4, %c0 : i32\n"
      << "            %n4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
      << "            %rbase4 = spirv.IMul %wid, %n4 : i32\n"
      << "            %le_ca = spirv.ULessThanEqual %n4, %c1024 : i32\n"
      << "            %use_ca = spirv.LogicalAnd %is_v4, %le_ca : i1\n"
      << "            spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_d, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_ca, ^wg_cached, ^wg_online\n"
      // PATH B: 1-DRAM-Read Reg+LDS Cached (cols <= 4096 && cols%4==0; 0 LDS for cols<=2560!)
      << "            ^wg_cached:\n";
  const char* const off_c[5] = {"%c0", "%c128", "%c256", "%c384", "%c512"};
  // Pass 1: Load into regs + LDS & find max
  for (int r = 0; r < 5; ++r) {
    const std::string rs = std::to_string(r);
    const std::string jv = (r == 0) ? "%tid" : ("%sm1j_" + rs);
    if (r > 0) out << "              " << jv << " = spirv.IAdd %tid, " << off_c[r] << " : i32\n";
    out << "              %sm1ok_" << rs << " = spirv.ULessThan " << jv << ", %n4 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sm1ok_" << rs << ", ^sm1r" << rs << ", ^sm1d" << rs << "\n"
        << "              ^sm1r" << rs << ":\n"
        << "                %sm1gi_" << rs << " = spirv.IAdd %rbase4, " << jv << " : i32\n"
        << "                %sm1p_" << rs << " = spirv.AccessChain %b1_v[%c0, %sm1gi_" << rs << "] : "
        << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %sm1v_" << rs << " = spirv.Load \"StorageBuffer\" %sm1p_" << rs << " : vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_r" << rs << ", %sm1v_" << rs << " : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                %sm1e" << k << "_" << rs << " = spirv.CompositeExtract %sm1v_" << rs
          << "[" << k << " : i32] : vector<4xf32>\n";
    }
    b216::emit_nan_max(out, "sm1a_" + rs, "%sm1e0_" + rs, "%sm1e1_" + rs, "%sm1m01_" + rs);
    b216::emit_nan_max(out, "sm1b_" + rs, "%sm1e2_" + rs, "%sm1e3_" + rs, "%sm1m23_" + rs);
    b216::emit_nan_max(out, "sm1c_" + rs, "%sm1m01_" + rs, "%sm1m23_" + rs, "%sm1m03_" + rs);
    out << "                %sm1mc_" << rs << " = spirv.Load \"Function\" %v_m : f32\n";
    b216::emit_nan_max(out, "sm1u_" + rs, "%sm1mc_" + rs, "%sm1m03_" + rs, "%sm1mn_" + rs);
    out << "                spirv.Store \"Function\" %v_m, %sm1mn_" << rs << " : f32\n"
        << "                spirv.Branch ^sm1d" << rs << "\n"
        << "              ^sm1d" << rs << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              %sm_j640 = spirv.IAdd %tid, %c640 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sm_j640 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^sm1lh\n"
      << "              ^sm1lh:\n"
      << "                %sm1lj = spirv.Load \"Function\" %v_j : i32\n"
      << "                %sm1llt = spirv.ULessThan %sm1lj, %n4 : i32\n"
      << "                spirv.BranchConditional %sm1llt, ^sm1lb, ^sm1le\n"
      << "              ^sm1lb:\n"
      << "                %sm1lgi = spirv.IAdd %rbase4, %sm1lj : i32\n"
      << "                %sm1lp = spirv.AccessChain %b1_v[%c0, %sm1lgi] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %sm1lv = spirv.Load \"StorageBuffer\" %sm1lp : vector<4xf32>\n"
      << "                %sm1lsi = spirv.ISub %sm1lj, %c640 : i32\n"
      << "                %sm1lsp = spirv.AccessChain %shX[%sm1lsi] : " << wgX << ", i32 -> " << b216::kPWgV4F << "\n"
      << "                spirv.Store \"Workgroup\" %sm1lsp, %sm1lv : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    out << "                %sm1le" << k << " = spirv.CompositeExtract %sm1lv[" << k << " : i32] : vector<4xf32>\n";
  }
  b216::emit_nan_max(out, "sm1la", "%sm1le0", "%sm1le1", "%sm1lm01");
  b216::emit_nan_max(out, "sm1lb", "%sm1le2", "%sm1le3", "%sm1lm23");
  b216::emit_nan_max(out, "sm1lc", "%sm1lm01", "%sm1lm23", "%sm1lm03");
  out << "                %sm1lmc = spirv.Load \"Function\" %v_m : f32\n";
  b216::emit_nan_max(out, "sm1lu", "%sm1lmc", "%sm1lm03", "%sm1lmn");
  out << "                spirv.Store \"Function\" %v_m, %sm1lmn : f32\n"
      << "                spirv.Branch ^sm1lc\n"
      << "              ^sm1lc:\n"
      << "                %sm1ljn = spirv.IAdd %sm1lj, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sm1ljn : i32\n"
      << "                spirv.Branch ^sm1lh\n"
      << "              ^sm1le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ca_tm = spirv.Load \"Function\" %v_m : f32\n";
  emit_wg_max_p("cam", "%ca_tm", "%ca_rmax");
  out << "              %ca_am = spirv.GL.FAbs %ca_rmax : f32\n"
      << "              %ca_fok = spirv.FOrdLessThanEqual %ca_am, %lim_f : f32\n"
      << "              %ca_nrm = spirv.FNegate %ca_rmax : f32\n"
      << "              %ca_bl2 = spirv.FMul %ca_nrm, %log2e_f : f32\n";
  // Pass 2: compute exp2 once -> store exp2 (if !is_log) or dx (if is_log) back into reg/LDS, sum!
  auto emit_ca_exp_v4 = [&](const std::string& t, const std::string& in_v,
                            const std::string& out_v) {
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                %ce" << ks << "_" << t << " = spirv.CompositeExtract " << in_v << "["
          << k << " : i32] : vector<4xf32>\n"
          << "                %cd" << ks << "_" << t << " = spirv.FSub %ce" << ks << "_" << t
          << ", %ca_rmax : f32\n"
          << "                %cl2s" << ks << "_" << t << " = spirv.FMul %cd" << ks << "_" << t
          << ", %log2e_f : f32\n"
          << "                %cl2f" << ks << "_" << t << " = spirv.GL.Fma %ce" << ks << "_" << t
          << ", %log2e_f, %ca_bl2 : f32\n"
          << "                %cl2" << ks << "_" << t << " = spirv.Select %ca_fok, %cl2f" << ks
          << "_" << t << ", %cl2s" << ks << "_" << t << " : i1, f32\n"
          << "                %cx" << ks << "_" << t << " = spirv.GL.Exp2 %cl2" << ks << "_" << t
          << " : f32\n"
          << "                %cs" << ks << "_" << t << " = spirv.Select %is_log, %cd" << ks << "_"
          << t << ", %cx" << ks << "_" << t << " : i1, f32\n";
    }
    out << "                " << out_v << " = spirv.CompositeConstruct %cs0_" << t << ", %cs1_" << t
        << ", %cs2_" << t << ", %cs3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %cs01_" << t << " = spirv.FAdd %cx0_" << t << ", %cx1_" << t << " : f32\n"
        << "                %cs23_" << t << " = spirv.FAdd %cx2_" << t << ", %cx3_" << t << " : f32\n"
        << "                %cs03_" << t << " = spirv.FAdd %cs01_" << t << ", %cs23_" << t << " : f32\n"
        << "                %cdc_" << t << " = spirv.Load \"Function\" %v_d : f32\n"
        << "                %cdn_" << t << " = spirv.FAdd %cdc_" << t << ", %cs03_" << t << " : f32\n"
        << "                spirv.Store \"Function\" %v_d, %cdn_" << t << " : f32\n";
  };
  for (int r = 0; r < 5; ++r) {
    const std::string rs = std::to_string(r);
    const std::string jv = (r == 0) ? "%tid" : ("%sm1j_" + rs);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sm1ok_" << rs << ", ^sm2r" << rs << ", ^sm2d" << rs << "\n"
        << "              ^sm2r" << rs << ":\n"
        << "                %sm2v_" << rs << " = spirv.Load \"Function\" %v_r" << rs << " : vector<4xf32>\n";
    emit_ca_exp_v4("r" + rs, "%sm2v_" + rs, "%sm2o_" + rs);
    out << "                spirv.Store \"Function\" %v_r" << rs << ", %sm2o_" << rs << " : vector<4xf32>\n"
        << "                spirv.Branch ^sm2d" << rs << "\n"
        << "              ^sm2d" << rs << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              spirv.Store \"Function\" %v_j, %sm_j640 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^sm2lh\n"
      << "              ^sm2lh:\n"
      << "                %sm2lj = spirv.Load \"Function\" %v_j : i32\n"
      << "                %sm2llt = spirv.ULessThan %sm2lj, %n4 : i32\n"
      << "                spirv.BranchConditional %sm2llt, ^sm2lb, ^sm2le\n"
      << "              ^sm2lb:\n"
      << "                %sm2lsi = spirv.ISub %sm2lj, %c640 : i32\n"
      << "                %sm2lsp = spirv.AccessChain %shX[%sm2lsi] : " << wgX << ", i32 -> " << b216::kPWgV4F << "\n"
      << "                %sm2lv = spirv.Load \"Workgroup\" %sm2lsp : vector<4xf32>\n";
  emit_ca_exp_v4("l", "%sm2lv", "%sm2lo");
  out << "                spirv.Store \"Workgroup\" %sm2lsp, %sm2lo : vector<4xf32>\n"
      << "                spirv.Branch ^sm2lc\n"
      << "              ^sm2lc:\n"
      << "                %sm2ljn = spirv.IAdd %sm2lj, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sm2ljn : i32\n"
      << "                spirv.Branch ^sm2lh\n"
      << "              ^sm2le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ca_td = spirv.Load \"Function\" %v_d : f32\n";
  b216::emit_wg_sum_f32_p(out, "cad", "%ca_td", wgRed, "%ca_rsum", 4);
  out << "              %ca_inv = spirv.FDiv %one_f, %ca_rsum : f32\n"
      << "              %ca_lse = spirv.GL.Log %ca_rsum : f32\n"
      << "              %ca_inv4 = spirv.CompositeConstruct %ca_inv, %ca_inv, %ca_inv, %ca_inv : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %ca_lse4 = spirv.CompositeConstruct %ca_lse, %ca_lse, %ca_lse, %ca_lse : (f32, f32, f32, f32) -> vector<4xf32>\n"
      // Pass 3: Hoisted is_log -> single FSub or FMul vector<4xf32> store!
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_log, ^sm3_lg, ^sm3_sm\n";
  for (int lg = 0; lg < 2; ++lg) {
    const std::string lt = (lg == 0) ? "lg" : "sm";
    const char* const op = (lg == 0) ? "spirv.FSub" : "spirv.FMul";
    const char* const rhs = (lg == 0) ? "%ca_lse4" : "%ca_inv4";
    out << "              ^sm3_" << lt << ":\n";
    for (int r = 0; r < 5; ++r) {
      const std::string rs = std::to_string(r);
      const std::string jv = (r == 0) ? "%tid" : ("%sm1j_" + rs);
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %sm1ok_" << rs << ", ^sm3" << lt << "r" << rs
          << ", ^sm3" << lt << "d" << rs << "\n"
          << "                ^sm3" << lt << "r" << rs << ":\n"
          << "                  %sm3" << lt << "v_" << rs << " = spirv.Load \"Function\" %v_r" << rs << " : vector<4xf32>\n"
          << "                  %sm3" << lt << "o_" << rs << " = " << op << " %sm3" << lt << "v_" << rs << ", " << rhs << " : vector<4xf32>\n"
          << "                  %sm3" << lt << "gi_" << rs << " = spirv.IAdd %rbase4, " << jv << " : i32\n"
          << "                  %sm3" << lt << "dp_" << rs << " = spirv.AccessChain %b0_v[%c0, %sm3" << lt << "gi_" << rs << "] : "
          << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %sm3" << lt << "dp_" << rs << ", %sm3" << lt << "o_" << rs << " : vector<4xf32>\n"
          << "                  spirv.Branch ^sm3" << lt << "d" << rs << "\n"
          << "                ^sm3" << lt << "d" << rs << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Store \"Function\" %v_j, %sm_j640 : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^sm3" << lt << "lh\n"
        << "                ^sm3" << lt << "lh:\n"
        << "                  %sm3" << lt << "lj = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %sm3" << lt << "llt = spirv.ULessThan %sm3" << lt << "lj, %n4 : i32\n"
        << "                  spirv.BranchConditional %sm3" << lt << "llt, ^sm3" << lt << "lb, ^sm3" << lt << "le\n"
        << "                ^sm3" << lt << "lb:\n"
        << "                  %sm3" << lt << "lsi = spirv.ISub %sm3" << lt << "lj, %c640 : i32\n"
        << "                  %sm3" << lt << "lsp = spirv.AccessChain %shX[%sm3" << lt << "lsi] : " << wgX << ", i32 -> " << b216::kPWgV4F << "\n"
        << "                  %sm3" << lt << "lv = spirv.Load \"Workgroup\" %sm3" << lt << "lsp : vector<4xf32>\n"
        << "                  %sm3" << lt << "lo = " << op << " %sm3" << lt << "lv, " << rhs << " : vector<4xf32>\n"
        << "                  %sm3" << lt << "lgi = spirv.IAdd %rbase4, %sm3" << lt << "lj : i32\n"
        << "                  %sm3" << lt << "ldp = spirv.AccessChain %b0_v[%c0, %sm3" << lt << "lgi] : "
        << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %sm3" << lt << "ldp, %sm3" << lt << "lo : vector<4xf32>\n"
        << "                  spirv.Branch ^sm3" << lt << "lc\n"
        << "                ^sm3" << lt << "lc:\n"
        << "                  %sm3" << lt << "ljn = spirv.IAdd %sm3" << lt << "lj, %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %sm3" << lt << "ljn : i32\n"
        << "                  spirv.Branch ^sm3" << lt << "lh\n"
        << "                ^sm3" << lt << "le:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^sm3_done\n";
  }
  out << "              ^sm3_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_p_done\n"
      // =========================================================================
      // PATH C: Online Softmax (cols > 4096 or odd cols) — 1 Barrier, 2x-pipelined 16B v4f!
      // =========================================================================
      << "            ^wg_online:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_v4, ^on_v4, ^on_sc\n"
      << "              ^on_v4:\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                %on_gt128 = spirv.UGreaterThan %n4, %c128 : i32\n"
      << "                %on_nm128 = spirv.ISub %n4, %c128 : i32\n"
      << "                %on_lim2 = spirv.Select %on_gt128, %on_nm128, %c0 : i1, i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^on1q_h\n"
      << "                ^on1q_h:\n"
      << "                  %on1q_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %on1q_lt = spirv.ULessThan %on1q_j, %on_lim2 : i32\n"
      << "                  spirv.BranchConditional %on1q_lt, ^on1q_b, ^on1q_e\n"
      << "                ^on1q_b:\n"
      << "                  %on1q_j1 = spirv.IAdd %on1q_j, %c128 : i32\n"
      << "                  %on1q_g0 = spirv.IAdd %rbase4, %on1q_j : i32\n"
      << "                  %on1q_g1 = spirv.IAdd %rbase4, %on1q_j1 : i32\n"
      << "                  %on1q_p0 = spirv.AccessChain %b1_v[%c0, %on1q_g0] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %on1q_p1 = spirv.AccessChain %b1_v[%c0, %on1q_g1] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %on1q_v0 = spirv.Load \"StorageBuffer\" %on1q_p0 : vector<4xf32>\n"
      << "                  %on1q_v1 = spirv.Load \"StorageBuffer\" %on1q_p1 : vector<4xf32>\n";
  emit_online_v4("on1q0", "%on1q_v0");
  emit_online_v4("on1q1", "%on1q_v1");
  out << "                  spirv.Branch ^on1q_c\n"
      << "                ^on1q_c:\n"
      << "                  %on1q_jn = spirv.IAdd %on1q_j, %c256 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %on1q_jn : i32\n"
      << "                  spirv.Branch ^on1q_h\n"
      << "                ^on1q_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %on1t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %on1t_lt = spirv.ULessThan %on1t_j, %n4 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %on1t_lt, ^on1t_b, ^on1t_e\n"
      << "                ^on1t_b:\n"
      << "                  %on1t_g = spirv.IAdd %rbase4, %on1t_j : i32\n"
      << "                  %on1t_p = spirv.AccessChain %b1_v[%c0, %on1t_g] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %on1t_v = spirv.Load \"StorageBuffer\" %on1t_p : vector<4xf32>\n";
  emit_online_v4("on1t", "%on1t_v");
  out << "                  spirv.Branch ^on1t_e\n"
      << "                ^on1t_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %onv_tm = spirv.Load \"Function\" %v_m : f32\n"
      << "                %onv_td = spirv.Load \"Function\" %v_d : f32\n";
  emit_wg_online_p("onv", "%onv_tm", "%onv_td", "%onv_rmax", "%onv_rsum");
  out << "                %onv_inv = spirv.FDiv %one_f, %onv_rsum : f32\n"
      << "                %onv_lg = spirv.GL.Log %onv_rsum : f32\n"
      << "                %onv_lsem = spirv.FAdd %onv_rmax, %onv_lg : f32\n"
      << "                %onv_am = spirv.GL.FAbs %onv_rmax : f32\n"
      << "                %onv_fok = spirv.FOrdLessThanEqual %onv_am, %lim_f : f32\n"
      << "                %onv_nrm = spirv.FNegate %onv_rmax : f32\n"
      << "                %onv_bl2 = spirv.FMul %onv_nrm, %log2e_f : f32\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_log, ^on2_lg, ^on2_sm\n";
  for (int lg = 0; lg < 2; ++lg) {
    const std::string lt = (lg == 0) ? "lg" : "sm";
    out << "                ^on2_" << lt << ":\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^on2" << lt << "q_h\n"
        << "                  ^on2" << lt << "q_h:\n"
        << "                    %on2" << lt << "q_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %on2" << lt << "q_lt = spirv.ULessThan %on2" << lt << "q_j, %on_lim2 : i32\n"
        << "                    spirv.BranchConditional %on2" << lt << "q_lt, ^on2" << lt << "q_b, ^on2" << lt << "q_e\n"
        << "                  ^on2" << lt << "q_b:\n"
        << "                    %on2" << lt << "q_j1 = spirv.IAdd %on2" << lt << "q_j, %c128 : i32\n"
        << "                    %on2" << lt << "q_g0 = spirv.IAdd %rbase4, %on2" << lt << "q_j : i32\n"
        << "                    %on2" << lt << "q_g1 = spirv.IAdd %rbase4, %on2" << lt << "q_j1 : i32\n"
        << "                    %on2" << lt << "q_p0 = spirv.AccessChain %b1_v[%c0, %on2" << lt << "q_g0] : " << b216::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    %on2" << lt << "q_p1 = spirv.AccessChain %b1_v[%c0, %on2" << lt << "q_g1] : " << b216::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    %on2" << lt << "q_v0 = spirv.Load \"StorageBuffer\" %on2" << lt << "q_p0 : vector<4xf32>\n"
        << "                    %on2" << lt << "q_v1 = spirv.Load \"StorageBuffer\" %on2" << lt << "q_p1 : vector<4xf32>\n";
    emit_sm_out_v4("on2" + lt + "0", "%on2" + lt + "q_v0", "%on2" + lt + "q_g0", lg == 0,
                   "%onv_rmax", "%onv_inv", "%onv_lsem", "%onv_bl2", "%onv_fok");
    emit_sm_out_v4("on2" + lt + "1", "%on2" + lt + "q_v1", "%on2" + lt + "q_g1", lg == 0,
                   "%onv_rmax", "%onv_inv", "%onv_lsem", "%onv_bl2", "%onv_fok");
    out << "                    spirv.Branch ^on2" << lt << "q_c\n"
        << "                  ^on2" << lt << "q_c:\n"
        << "                    %on2" << lt << "q_jn = spirv.IAdd %on2" << lt << "q_j, %c256 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %on2" << lt << "q_jn : i32\n"
        << "                    spirv.Branch ^on2" << lt << "q_h\n"
        << "                  ^on2" << lt << "q_e:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %on2" << lt << "t_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %on2" << lt << "t_lt = spirv.ULessThan %on2" << lt << "t_j, %n4 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %on2" << lt << "t_lt, ^on2" << lt << "t_b, ^on2" << lt << "t_e\n"
        << "                  ^on2" << lt << "t_b:\n"
        << "                    %on2" << lt << "t_g = spirv.IAdd %rbase4, %on2" << lt << "t_j : i32\n"
        << "                    %on2" << lt << "t_p = spirv.AccessChain %b1_v[%c0, %on2" << lt << "t_g] : " << b216::kSbV4F32
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    %on2" << lt << "t_v = spirv.Load \"StorageBuffer\" %on2" << lt << "t_p : vector<4xf32>\n";
    emit_sm_out_v4("on2" + lt + "t", "%on2" + lt + "t_v", "%on2" + lt + "t_g", lg == 0,
                   "%onv_rmax", "%onv_inv", "%onv_lsem", "%onv_bl2", "%onv_fok");
    out << "                    spirv.Branch ^on2" << lt << "t_e\n"
        << "                  ^on2" << lt << "t_e:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^on2_done\n";
  }
  out << "                ^on2_done:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^on_done\n"
      // Scalar Online Softmax fallback (odd cols)
      << "              ^on_sc:\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^ons1_h\n"
      << "                ^ons1_h:\n"
      << "                  %ons1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %ons1_lt = spirv.ULessThan %ons1_j, %cols : i32\n"
      << "                  spirv.BranchConditional %ons1_lt, ^ons1_b, ^ons1_e\n"
      << "                ^ons1_b:\n"
      << "                  %ons1_g = spirv.IAdd %rbase, %ons1_j : i32\n"
      << "                  %ons1_p = spirv.AccessChain %b1[%c0, %ons1_g] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %ons1_x = spirv.Load \"StorageBuffer\" %ons1_p : f32\n"
      << "                  %ons1_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "                  %ons1_dc = spirv.Load \"Function\" %v_d : f32\n";
  b216::emit_nan_max(out, "ons1", "%ons1_mc", "%ons1_x", "%ons1_nm");
  out << "                  %ons1_ni = spirv.FOrdEqual %ons1_nm, %ninf_f : f32\n"
      << "                  %ons1_dm = spirv.FSub %ons1_mc, %ons1_nm : f32\n"
      << "                  %ons1_dl = spirv.FMul %ons1_dm, %log2e_f : f32\n"
      << "                  %ons1_de = spirv.GL.Exp2 %ons1_dl : f32\n"
      << "                  %ons1_sc = spirv.Select %ons1_ni, %z_f, %ons1_de : i1, f32\n"
      << "                  %ons1_dx = spirv.FSub %ons1_x, %ons1_nm : f32\n"
      << "                  %ons1_xl = spirv.FMul %ons1_dx, %log2e_f : f32\n"
      << "                  %ons1_xe = spirv.GL.Exp2 %ons1_xl : f32\n"
      << "                  %ons1_xv = spirv.Select %ons1_ni, %z_f, %ons1_xe : i1, f32\n"
      << "                  %ons1_nd = spirv.GL.Fma %ons1_dc, %ons1_sc, %ons1_xv : f32\n"
      << "                  spirv.Store \"Function\" %v_m, %ons1_nm : f32\n"
      << "                  spirv.Store \"Function\" %v_d, %ons1_nd : f32\n"
      << "                  spirv.Branch ^ons1_c\n"
      << "                ^ons1_c:\n"
      << "                  %ons1_jn = spirv.IAdd %ons1_j, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %ons1_jn : i32\n"
      << "                  spirv.Branch ^ons1_h\n"
      << "                ^ons1_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %ons_tm = spirv.Load \"Function\" %v_m : f32\n"
      << "                %ons_td = spirv.Load \"Function\" %v_d : f32\n";
  emit_wg_online_p("ons", "%ons_tm", "%ons_td", "%ons_rmax", "%ons_rsum");
  out << "                %ons_inv = spirv.FDiv %one_f, %ons_rsum : f32\n"
      << "                %ons_lg = spirv.GL.Log %ons_rsum : f32\n"
      << "                %ons_lsem = spirv.FAdd %ons_rmax, %ons_lg : f32\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^ons2_h\n"
      << "                ^ons2_h:\n"
      << "                  %ons2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %ons2_lt = spirv.ULessThan %ons2_j, %cols : i32\n"
      << "                  spirv.BranchConditional %ons2_lt, ^ons2_b, ^ons2_e\n"
      << "                ^ons2_b:\n"
      << "                  %ons2_g = spirv.IAdd %rbase, %ons2_j : i32\n"
      << "                  %ons2_p = spirv.AccessChain %b1[%c0, %ons2_g] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %ons2_x = spirv.Load \"StorageBuffer\" %ons2_p : f32\n"
      << "                  %ons2_ol = spirv.FSub %ons2_x, %ons_lsem : f32\n"
      << "                  %ons2_dx = spirv.FSub %ons2_x, %ons_rmax : f32\n"
      << "                  %ons2_xl = spirv.FMul %ons2_dx, %log2e_f : f32\n"
      << "                  %ons2_ev = spirv.GL.Exp2 %ons2_xl : f32\n"
      << "                  %ons2_op = spirv.FMul %ons2_ev, %ons_inv : f32\n"
      << "                  %ons2_o = spirv.Select %is_log, %ons2_ol, %ons2_op : i1, f32\n"
      << "                  %ons2_dp = spirv.AccessChain %b0[%c0, %ons2_g] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %ons2_dp, %ons2_o : f32\n"
      << "                  spirv.Branch ^ons2_c\n"
      << "                ^ons2_c:\n"
      << "                  %ons2_jn = spirv.IAdd %ons2_j, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %ons2_jn : i32\n"
      << "                  spirv.Branch ^ons2_h\n"
      << "                ^ons2_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^on_done\n"
      << "              ^on_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_p_done\n"
      << "            ^wg_p_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^wg_done\n"
      << "          ^wg_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ns_done\n"
      << "        ^ns_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_done\n"
      << "      ^top_done:\n"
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
      << "@__builtin_var_SubgroupSize__, @shX, @shRed, "
      << "@arg0, @arg0_v, @arg1, @arg1_v, @arg2, @arg3, @arg4\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// PART A3: Upgraded Zero-Driver-Change Live Hotpath — Softmax & LogSoftmax Bwd
//   Replaces `metaflux_general_softmax_bwd_{f32,f16,bf16}` (3 live training kernels!)
//   100% exact 6-param ABI:
//     0=dx, 1=dy, 2=y, 3=rows_and_flags (b31=log, b30=warp, b29=spatial), 4=cols, 5=leg_log_or_S
//   - 0 Float64 (F64: 1 -> 0) via pure-FP32 Neumaier/TwoSum Wave32/64 + LDS reduction!
//   - 4,176 B LDS (`256 x v4` + `8 x f32` + `12 x i32`), 16 SG/SIMD across ALL 3 dtypes!
//   - 0 ds_load_u16, 0 spills, 0 scratch, 0 atomics, Wave32 + Wave64 portable!
//   - Spatial (`b29==1`): 4-pixel/thread v4f/v2i vectorized + pow2 zero-UDiv + hoisted log_b31!
//   - WG Cached: 1 DRAM read up to 2048 f32 / 4096 16b (0 LDS up to 1536 f32 / 3072 16b!).
//   - WG Stream: 2x-pipelined 16B + bitwise zero-skip + 0-nz & 1-nz sparse-dy fast paths!
// =============================================================================
std::string build_b216_softmax_bwd_spirv_mlir(const compiler::Kernel& kernel, bool is_f16,
                                              bool is_bf16) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt = is_bf16 ? 1 : (is_f16 ? 2 : 0);
  const int kE = is_16bit ? 8 : 4;
  const int kSh = is_16bit ? 3 : 2;
  const int kMask = kE - 1;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbElem = is_bf16 ? b216::kSbI16 : (is_f16 ? b216::kSbF16 : b216::kSbF32);
  const char* const sbSpV = is_16bit ? b216::kSbV2I32 : b216::kSbV4F32;
  const char* const spVTy = is_16bit ? "vector<2xi32>" : "vector<4xf32>";
  const char* const sbV4 = is_16bit ? b216::kSbV4I32 : b216::kSbV4F32;
  const char* const v4Ty = is_16bit ? "vector<4xi32>" : "vector<4xf32>";
  const char* const wgX = is_16bit ? "!spirv.ptr<!spirv.array<384 x vector<4xi32>>, Workgroup>"
                                   : "!spirv.ptr<!spirv.array<384 x vector<4xf32>>, Workgroup>";
  const char* const pWgV = is_16bit ? b216::kPWgV4I : b216::kPWgV4F;
  const char* const wgRed = "!spirv.ptr<!spirv.array<8 x f32>, Workgroup>";
  const char* const wgNz = "!spirv.ptr<!spirv.array<12 x i32>, Workgroup>";
  const std::string mag_mask_str = is_16bit ? "2147450879" : "2147483647";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16"
      << (is_16bit ? ", StorageBuffer16BitAccess" : "")
      << ", GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class"
      << (is_16bit ? ", SPV_KHR_16bit_storage" : "")
      << ", SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shX : " << wgX << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @shNz : " << wgNz << "\n";
  for (std::size_t i = 0U; i < 3U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ") : " << sbElem << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4 bind(0, " << i << ") : " << sbV4 << "\n";
    if (is_16bit) {
      out << "  spirv.GlobalVariable @arg" << i << "_spv bind(0, " << i << ") : " << sbSpV << "\n";
    }
  }
  out << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_s4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_c4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_nzc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nzi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nzv = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ynz = spirv.Variable : !spirv.ptr<f32, Function>\n";
  for (int r = 0; r < 5; ++r) {
    out << "    %v_rdy" << r << " = spirv.Variable : !spirv.ptr<" << v4Ty << ", Function>\n";
  }
  out << "    %v_wdy = spirv.Variable : !spirv.ptr<!spirv.array<8 x f32>, Function>\n"
      << "    %v_wy = spirv.Variable : !spirv.ptr<!spirv.array<8 x f32>, Function>\n"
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
      << "    %c29 = spirv.Constant 29 : i32\n"
      << "    %c30 = spirv.Constant 30 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_sh = spirv.Constant " << kSh << " : i32\n"
      << "    %c_mk = spirv.Constant " << kMask << " : i32\n"
      << "    %c_kE = spirv.Constant " << kE << " : i32\n"
      << "    %c_spmask = spirv.Constant 536870911 : i32\n"
      << "    %c_rowmask = spirv.Constant 1073741823 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_hi16m = spirv.Constant 2147418112 : i32\n"
      << "    %c_mm = spirv.Constant " << mag_mask_str << " : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_pinf_bits = spirv.Constant 2139095040 : i32\n"
      << "    %pinf_f = spirv.Bitcast %c_pinf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %sc_z4 = spirv.Constant dense<"
      << (is_16bit ? "0> : vector<4xi32>" : "0.000000e+00> : vector<4xf32>") << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shX = spirv.mlir.addressof @shX : " << wgX << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %shNz = spirv.mlir.addressof @shNz : " << wgNz << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n"
      << "    %w32 = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %l32 = spirv.BitwiseAnd %tid, %c31 : i32\n";
  for (std::size_t i = 0U; i < 3U; ++i) {
    out << "    %b" << i << " = spirv.mlir.addressof @arg" << i << " : " << sbElem << "\n"
        << "    %b" << i << "_v4 = spirv.mlir.addressof @arg" << i << "_v4 : " << sbV4 << "\n";
    if (is_16bit) {
      out << "    %b" << i << "_spv = spirv.mlir.addressof @arg" << i << "_spv : " << sbSpV << "\n";
    }
  }
  out << "    %p3 = spirv.mlir.addressof @arg3 : " << b216::kSbI32 << "\n"
      << "    %p3_0 = spirv.AccessChain %p3[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %rf = spirv.Load \"StorageBuffer\" %p3_0 : i32\n"
      << "    %p4 = spirv.mlir.addressof @arg4 : " << b216::kSbI32 << "\n"
      << "    %p4_0 = spirv.AccessChain %p4[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %cols = spirv.Load \"StorageBuffer\" %p4_0 : i32\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << b216::kSbI32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %leg_log = spirv.Load \"StorageBuffer\" %p5_0 : i32\n"
      << "    %rows = spirv.BitwiseAnd %rf, %c_rowmask : i32\n"
      << "    %sp_outer = spirv.BitwiseAnd %rf, %c_spmask : i32\n"
      << "    %sp_sh = spirv.ShiftRightLogical %rf, %c29 : i32, i32\n"
      << "    %sp_b = spirv.BitwiseAnd %sp_sh, %c1 : i32\n"
      << "    %is_spatial = spirv.INotEqual %sp_b, %c0 : i32\n"
      << "    %lb = spirv.ShiftRightLogical %rf, %c31 : i32, i32\n"
      << "    %log_b31 = spirv.INotEqual %lb, %c0 : i32\n"
      << "    %log_leg = spirv.INotEqual %leg_log, %c0 : i32\n"
      << "    %is_log = spirv.LogicalOr %log_b31, %log_leg : i1\n"
      << "    %wb0 = spirv.ShiftRightLogical %rf, %c30 : i32, i32\n"
      << "    %wb = spirv.BitwiseAnd %wb0, %c1 : i32\n"
      << "    %wflag = spirv.INotEqual %wb, %c0 : i32\n"
      << "    %cle256 = spirv.ULessThanEqual %cols, %c256 : i32\n"
      << "    %use_warp = spirv.LogicalAnd %wflag, %cle256 : i1\n"
      << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n";

  // Helper lambdas
  auto emit_load_s = [&](const std::string& t, const char* buf, const std::string& idx,
                         const std::string& out_f) {
    if (is_f16) {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << b216::kSbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : f16\n"
          << "            " << out_f << " = spirv.FConvert %lh_" << t << " : f16 to f32\n";
    } else {
      b216::emit_load_f32_dt(out, t, dt, buf, buf, idx, out_f);
    }
  };
  auto emit_store_s = [&](const std::string& t, const char* buf, const std::string& idx,
                          const std::string& fv) {
    if (is_f16) {
      out << "            %sh_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
          << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << b216::kSbF16 << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %sh_" << t << " : f16\n";
    } else {
      b216::emit_store_f32_dt(out, t, dt, buf, buf, idx, fv);
    }
  };
  auto emit_load_sp4 = [&](const std::string& t, const char* bufv, const std::string& vidx,
                           std::string e[4]) {
    for (int k = 0; k < 4; ++k) e[k] = "%" + t + "_e" + std::to_string(k);
    out << "            %sp4p_" << t << " = spirv.AccessChain " << bufv << "[%c0, " << vidx
        << "] : " << sbSpV << ", i32, i32 -> !spirv.ptr<" << spVTy << ", StorageBuffer>\n"
        << "            %sp4v_" << t << " = spirv.Load \"StorageBuffer\" %sp4p_" << t << " : "
        << spVTy << "\n";
    if (is_16bit) {
      out << "            %sp4w0_" << t << " = spirv.CompositeExtract %sp4v_" << t
          << "[0 : i32] : vector<2xi32>\n"
          << "            %sp4w1_" << t << " = spirv.CompositeExtract %sp4v_" << t
          << "[1 : i32] : vector<2xi32>\n";
      b216::emit_unpack_i32_2f(out, t + "_0", dt, "%sp4w0_" + t, e[0], e[1]);
      b216::emit_unpack_i32_2f(out, t + "_1", dt, "%sp4w1_" + t, e[2], e[3]);
    } else {
      for (int k = 0; k < 4; ++k) {
        out << "            " << e[k] << " = spirv.CompositeExtract %sp4v_" << t << "[" << k
            << " : i32] : vector<4xf32>\n";
      }
    }
  };
  auto emit_store_sp4 = [&](const std::string& t, const char* bufv, const std::string& vidx,
                            const std::string o[4]) {
    if (is_16bit) {
      b216::emit_pack_2f_i32(out, t + "_0", dt, o[0], o[1], "%sp4w0_" + t);
      b216::emit_pack_2f_i32(out, t + "_1", dt, o[2], o[3], "%sp4w1_" + t);
      out << "            %sp4pk_" << t << " = spirv.CompositeConstruct %sp4w0_" << t << ", %sp4w1_"
          << t << " : (i32, i32) -> vector<2xi32>\n"
          << "            %sp4dp_" << t << " = spirv.AccessChain " << bufv << "[%c0, " << vidx
          << "] : " << sbSpV << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp4dp_" << t << ", %sp4pk_" << t
          << " : vector<2xi32>\n";
    } else {
      out << "            %sp4pk_" << t << " = spirv.CompositeConstruct " << o[0] << ", " << o[1]
          << ", " << o[2] << ", " << o[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %sp4dp_" << t << " = spirv.AccessChain " << bufv << "[%c0, " << vidx
          << "] : " << sbSpV << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp4dp_" << t << ", %sp4pk_" << t
          << " : vector<4xf32>\n";
    }
  };
  auto emit_unpack_16b = [&](const std::string& t, const std::string& v4, std::string e[8]) {
    for (int k = 0; k < kE; ++k) e[k] = "%" + t + "_e" + std::to_string(k);
    if (is_16bit) {
      for (int w = 0; w < 4; ++w) {
        out << "            %u4w" << w << "_" << t << " = spirv.CompositeExtract " << v4 << "[" << w
            << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, t + "_" + std::to_string(w), dt,
                                 "%u4w" + std::to_string(w) + "_" + t, e[w * 2], e[w * 2 + 1]);
      }
    } else {
      for (int k = 0; k < 4; ++k) {
        out << "            " << e[k] << " = spirv.CompositeExtract " << v4 << "[" << k
            << " : i32] : vector<4xf32>\n";
      }
    }
  };
  auto emit_store_16b = [&](const std::string& t, const std::string& vidx,
                            const std::string o[8]) {
    if (is_16bit) {
      for (int w = 0; w < 4; ++w) {
        b216::emit_pack_2f_i32(out, t + "_p" + std::to_string(w), dt, o[w * 2], o[w * 2 + 1],
                               "%p4w" + std::to_string(w) + "_" + t);
      }
      out << "            %p4pk_" << t << " = spirv.CompositeConstruct %p4w0_" << t << ", %p4w1_"
          << t << ", %p4w2_" << t << ", %p4w3_" << t << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "            %p4dp_" << t << " = spirv.AccessChain %b0_v4[%c0, " << vidx << "] : "
          << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %p4dp_" << t << ", %p4pk_" << t
          << " : vector<4xi32>\n";
    } else {
      out << "            %p4pk_" << t << " = spirv.CompositeConstruct " << o[0] << ", " << o[1]
          << ", " << o[2] << ", " << o[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %p4dp_" << t << " = spirv.AccessChain %b0_v4[%c0, " << vidx << "] : "
          << sbV4 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %p4dp_" << t << ", %p4pk_" << t
          << " : vector<4xf32>\n";
    }
  };
  auto emit_neumaier_add = [&](const std::string& t, const std::string& x_ssa) {
    out << "            %ns0_" << t << " = spirv.Load \"Function\" %v_sf : f32\n"
        << "            %nc0_" << t << " = spirv.Load \"Function\" %v_cf : f32\n";
    b216::emit_twosum_merge(out, t, "%ns0_" + t, "%nc0_" + t, x_ssa, "%z_f", "%nsn_" + t,
                            "%ncn_" + t);
    out << "            spirv.Store \"Function\" %v_sf, %nsn_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_cf, %ncn_" << t << " : f32\n";
  };
  auto emit_neumaier_vec = [&](const std::string& t, const std::string e[8]) {
    if (is_16bit) {
      out << "            %nv01_" << t << " = spirv.FAdd " << e[0] << ", " << e[1] << " : f32\n"
          << "            %nv23_" << t << " = spirv.FAdd " << e[2] << ", " << e[3] << " : f32\n"
          << "            %nv45_" << t << " = spirv.FAdd " << e[4] << ", " << e[5] << " : f32\n"
          << "            %nv67_" << t << " = spirv.FAdd " << e[6] << ", " << e[7] << " : f32\n"
          << "            %nv03_" << t << " = spirv.FAdd %nv01_" << t << ", %nv23_" << t << " : f32\n"
          << "            %nv47_" << t << " = spirv.FAdd %nv45_" << t << ", %nv67_" << t << " : f32\n"
          << "            %nv07_" << t << " = spirv.FAdd %nv03_" << t << ", %nv47_" << t << " : f32\n";
      emit_neumaier_add(t, "%nv07_" + t);
    } else {
      out << "            %nv01_" << t << " = spirv.FAdd " << e[0] << ", " << e[1] << " : f32\n"
          << "            %nv23_" << t << " = spirv.FAdd " << e[2] << ", " << e[3] << " : f32\n"
          << "            %nv03_" << t << " = spirv.FAdd %nv01_" << t << ", %nv23_" << t << " : f32\n";
      emit_neumaier_add(t, "%nv03_" + t);
    }
  };
  auto emit_nz_track_s = [&](const std::string& t, const std::string& idx_ssa,
                             const std::string& val_ssa) {
    out << "            %nz_ok_" << t << " = spirv.FUnordNotEqual " << val_ssa << ", %z_f : f32\n"
        << "            %nz_c0_" << t << " = spirv.Load \"Function\" %v_nzc : i32\n"
        << "            %nz_i0_" << t << " = spirv.Load \"Function\" %v_nzi : i32\n"
        << "            %nz_v0_" << t << " = spirv.Load \"Function\" %v_nzv : f32\n"
        << "            %nz_inc_" << t << " = spirv.Select %nz_ok_" << t << ", %c1, %c0 : i1, i32\n"
        << "            %nz_cs_" << t << " = spirv.IAdd %nz_c0_" << t << ", %nz_inc_" << t << " : i32\n"
        << "            %nz_cm_" << t << " = spirv.GL.SMin %nz_cs_" << t << ", %c2 : i32\n"
        << "            %nz_cz_" << t << " = spirv.IEqual %nz_c0_" << t << ", %c0 : i32\n"
        << "            %nz_tk_" << t << " = spirv.LogicalAnd %nz_ok_" << t << ", %nz_cz_" << t << " : i1\n"
        << "            %nz_in_" << t << " = spirv.Select %nz_tk_" << t << ", " << idx_ssa << ", %nz_i0_" << t << " : i1, i32\n"
        << "            %nz_vn_" << t << " = spirv.Select %nz_tk_" << t << ", " << val_ssa << ", %nz_v0_" << t << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_nzc, %nz_cm_" << t << " : i32\n"
        << "            spirv.Store \"Function\" %v_nzi, %nz_in_" << t << " : i32\n"
        << "            spirv.Store \"Function\" %v_nzv, %nz_vn_" << t << " : f32\n";
  };
  auto emit_nz_track_16b = [&](const std::string& t, const std::string& vidx,
                               const std::string& raw_v4, const std::string sdy[8]) {
    out << "            %nt_c0_" << t << " = spirv.Load \"Function\" %v_nzc : i32\n"
        << "            %nt_lt_" << t << " = spirv.ULessThan %nt_c0_" << t << ", %c2 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %nt_lt_" << t << ", ^ntg_" << t << ", ^nte_" << t << "\n"
        << "            ^ntg_" << t << ":\n";
    if (is_16bit) {
      std::string nz_f[8];
      for (int w = 0; w < 4; ++w) {
        out << "              %nt_w" << w << "_" << t << " = spirv.CompositeExtract " << raw_v4 << "[" << w << " : i32] : vector<4xi32>\n"
            << "              %nt_lm" << w << "_" << t << " = spirv.BitwiseAnd %nt_w" << w << "_" << t << ", %c_7fff : i32\n"
            << "              %nt_hm" << w << "_" << t << " = spirv.BitwiseAnd %nt_w" << w << "_" << t << ", %c_hi16m : i32\n"
            << "              %nt_ln" << w << "_" << t << " = spirv.INotEqual %nt_lm" << w << "_" << t << ", %c0 : i32\n"
            << "              %nt_hn" << w << "_" << t << " = spirv.INotEqual %nt_hm" << w << "_" << t << ", %c0 : i32\n";
        nz_f[w * 2] = "%nt_ln" + std::to_string(w) + "_" + t;
        nz_f[w * 2 + 1] = "%nt_hn" + std::to_string(w) + "_" + t;
      }
      for (int k = 0; k < 8; ++k) {
        out << "              %nt_ci" << k << "_" << t << " = spirv.Select " << nz_f[k] << ", %c1, %c0 : i1, i32\n";
      }
      out << "              %nt_s01_" << t << " = spirv.IAdd %nt_ci0_" << t << ", %nt_ci1_" << t << " : i32\n"
          << "              %nt_s23_" << t << " = spirv.IAdd %nt_ci2_" << t << ", %nt_ci3_" << t << " : i32\n"
          << "              %nt_s45_" << t << " = spirv.IAdd %nt_ci4_" << t << ", %nt_ci5_" << t << " : i32\n"
          << "              %nt_s67_" << t << " = spirv.IAdd %nt_ci6_" << t << ", %nt_ci7_" << t << " : i32\n"
          << "              %nt_s03_" << t << " = spirv.IAdd %nt_s01_" << t << ", %nt_s23_" << t << " : i32\n"
          << "              %nt_s47_" << t << " = spirv.IAdd %nt_s45_" << t << ", %nt_s67_" << t << " : i32\n"
          << "              %nt_sc_" << t << " = spirv.IAdd %nt_s03_" << t << ", %nt_s47_" << t << " : i32\n"
          << "              %nt_cs_" << t << " = spirv.IAdd %nt_c0_" << t << ", %nt_sc_" << t << " : i32\n"
          << "              %nt_cm_" << t << " = spirv.GL.SMin %nt_cs_" << t << ", %c2 : i32\n"
          << "              spirv.Store \"Function\" %v_nzc, %nt_cm_" << t << " : i32\n"
          << "              %nt_was0_" << t << " = spirv.IEqual %nt_c0_" << t << ", %c0 : i32\n"
          << "              %nt_hs_" << t << " = spirv.INotEqual %nt_sc_" << t << ", %c0 : i32\n"
          << "              %nt_tk_" << t << " = spirv.LogicalAnd %nt_was0_" << t << ", %nt_hs_" << t << " : i1\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %nt_tk_" << t << ", ^ntf_" << t << ", ^ntfd_" << t << "\n"
          << "              ^ntf_" << t << ":\n";
      std::string fk = "%c0", fv = "%z_f";
      for (int k = 7; k >= 0; --k) {
        out << "                %nt_kc" << k << "_" << t << " = spirv.Constant " << k << " : i32\n"
            << "                %nt_fk" << k << "_" << t << " = spirv.Select " << nz_f[k]
            << ", %nt_kc" << k << "_" << t << ", " << fk << " : i1, i32\n"
            << "                %nt_fv" << k << "_" << t << " = spirv.Select " << nz_f[k] << ", "
            << sdy[k] << ", " << fv << " : i1, f32\n";
        fk = "%nt_fk" + std::to_string(k) + "_" + t;
        fv = "%nt_fv" + std::to_string(k) + "_" + t;
      }
      out << "                %nt_eb_" << t << " = spirv.ShiftLeftLogical " << vidx << ", %c_sh : i32, i32\n"
          << "                %nt_fi_" << t << " = spirv.IAdd %nt_eb_" << t << ", " << fk << " : i32\n"
          << "                spirv.Store \"Function\" %v_nzi, %nt_fi_" << t << " : i32\n"
          << "                spirv.Store \"Function\" %v_nzv, " << fv << " : f32\n"
          << "                spirv.Branch ^ntfd_" << t << "\n"
          << "              ^ntfd_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    } else {
      out << "              %nt_eb_" << t << " = spirv.ShiftLeftLogical " << vidx << ", %c_sh : i32, i32\n";
      for (int k = 0; k < 4; ++k) {
        out << "              %nt_kc" << k << "_" << t << " = spirv.Constant " << k << " : i32\n"
            << "              %nt_ei" << k << "_" << t << " = spirv.IAdd %nt_eb_" << t << ", %nt_kc" << k << "_" << t << " : i32\n";
        emit_nz_track_s(t + "_" + std::to_string(k), "%nt_ei" + std::to_string(k) + "_" + t, sdy[k]);
      }
    }
    out << "              spirv.Branch ^nte_" << t << "\n"
        << "            ^nte_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_apply_bwd_v4 = [&](const std::string& t, const std::string& dy_v,
                               const std::string& y_v, const std::string& dst_vi, bool do_log,
                               const std::string& sumf) {
    std::string dye[8], ye[8], oe[8];
    emit_unpack_16b(t + "_dy", dy_v, dye);
    emit_unpack_16b(t + "_y", y_v, ye);
    for (int k = 0; k < kE; ++k) {
      const std::string ks = std::to_string(k);
      oe[k] = "%bo" + ks + "_" + t;
      if (do_log) {
        out << "            %yl" << ks << "_" << t << " = spirv.FMul " << ye[k] << ", %log2e_f : f32\n"
            << "            %ye" << ks << "_" << t << " = spirv.GL.Exp2 %yl" << ks << "_" << t << " : f32\n"
            << "            %yp" << ks << "_" << t << " = spirv.FMul %ye" << ks << "_" << t << ", " << sumf << " : f32\n"
            << "            " << oe[k] << " = spirv.FSub " << dye[k] << ", %yp" << ks << "_" << t << " : f32\n";
      } else {
        out << "            %yp" << ks << "_" << t << " = spirv.FMul " << ye[k] << ", " << sumf << " : f32\n"
            << "            " << oe[k] << " = spirv.FSub " << dye[k] << ", %yp" << ks << "_" << t << " : f32\n";
      }
    }
    emit_store_16b(t + "_st", dst_vi, oe);
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %cols_nz, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_spatial, ^path_spatial, ^path_nonspatial\n"
      // =========================================================================
      // PATH S: Spatial Softmax / LogSoftmax Backward (bit 29 = 1, arg5 = S)
      //   log_b31 == 0: sum = sum(dy * y), dx = y * (dy - sum)
      //   log_b31 == 1: sum = sum(dy),     dx = dy - exp2(y * log2e) * sum
      // =========================================================================
      << "      ^path_spatial:\n"
      << "        %sp_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "        %sp_gidx = spirv.IAdd %sp_wb, %tid : i32\n"
      << "        %sp_snz = spirv.INotEqual %leg_log, %c0 : i32\n"
      << "        %sp_sm4 = spirv.BitwiseAnd %leg_log, %c3 : i32\n"
      << "        %sp_s4ok = spirv.IEqual %sp_sm4, %c0 : i32\n"
      << "        %sp_vok = spirv.LogicalAnd %sp_snz, %sp_s4ok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sp_vok, ^sp_vec, ^sp_sc\n"
      << "        ^sp_vec:\n"
      << "          %spv_S4 = spirv.ShiftRightLogical %leg_log, %c2 : i32, i32\n"
      << "          %spv_tot = spirv.IMul %sp_outer, %spv_S4 : i32\n"
      << "          %spv_ok = spirv.ULessThan %sp_gidx, %spv_tot : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %spv_ok, ^spv_w, ^spv_d\n"
      << "          ^spv_w:\n";
  b216::emit_divmod_fast(out, "spv", "%sp_gidx", "%spv_S4", "%spv_n", "%spv_s4");
  out << "            %spv_cs = spirv.IMul %cols, %spv_S4 : i32\n"
      << "            %spv_nc = spirv.IMul %spv_n, %spv_cs : i32\n"
      << "            %spv_base = spirv.IAdd %spv_nc, %spv_s4 : i32\n"
      << "            spirv.Store \"Function\" %v_s4, %z_v4f : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_c4, %z_v4f : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %log_b31, ^spv_lg, ^spv_sm\n";
  const char* const b0_sp = is_16bit ? "%b0_spv" : "%b0_v4";
  const char* const b1_sp = is_16bit ? "%b1_spv" : "%b1_v4";
  const char* const b2_sp = is_16bit ? "%b2_spv" : "%b2_v4";
  for (int lg = 0; lg < 2; ++lg) {
    const std::string lt = (lg == 0) ? "lg" : "sm";
    out << "            ^spv_" << lt << ":\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^spv1" << lt << "_h\n"
        << "              ^spv1" << lt << "_h:\n"
        << "                %spv1" << lt << "_c = spirv.Load \"Function\" %v_j : i32\n"
        << "                %spv1" << lt << "_lt = spirv.ULessThan %spv1" << lt << "_c, %cols : i32\n"
        << "                spirv.BranchConditional %spv1" << lt << "_lt, ^spv1" << lt << "_b, ^spv1" << lt << "_e\n"
        << "              ^spv1" << lt << "_b:\n"
        << "                %spv1" << lt << "_o = spirv.IMul %spv1" << lt << "_c, %spv_S4 : i32\n"
        << "                %spv1" << lt << "_i = spirv.IAdd %spv_base, %spv1" << lt << "_o : i32\n";
    std::string dy4[4], y4[4];
    emit_load_sp4("sp1dy_" + lt, b1_sp, "%spv1" + lt + "_i", dy4);
    if (lg == 1) emit_load_sp4("sp1y_" + lt, b2_sp, "%spv1" + lt + "_i", y4);
    out << "                %sp1s_" << lt << " = spirv.Load \"Function\" %v_s4 : vector<4xf32>\n"
        << "                %sp1c_" << lt << " = spirv.Load \"Function\" %v_c4 : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      std::string tm = dy4[k];
      if (lg == 1) {
        tm = "%sp1p" + ks + "_" + lt;
        out << "                " << tm << " = spirv.FMul " << dy4[k] << ", " << y4[k] << " : f32\n";
      }
      out << "                %sp1os" << ks << "_" << lt << " = spirv.CompositeExtract %sp1s_" << lt << "[" << k << " : i32] : vector<4xf32>\n"
          << "                %sp1oc" << ks << "_" << lt << " = spirv.CompositeExtract %sp1c_" << lt << "[" << k << " : i32] : vector<4xf32>\n";
      b216::emit_twosum_merge(out, "sp1" + lt + ks, "%sp1os" + ks + "_" + lt,
                              "%sp1oc" + ks + "_" + lt, tm, "%z_f", "%sp1ns" + ks + "_" + lt,
                              "%sp1nc" + ks + "_" + lt);
    }
    out << "                %sp1nsv_" << lt << " = spirv.CompositeConstruct %sp1ns0_" << lt << ", %sp1ns1_" << lt << ", %sp1ns2_" << lt << ", %sp1ns3_" << lt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                %sp1ncv_" << lt << " = spirv.CompositeConstruct %sp1nc0_" << lt << ", %sp1nc1_" << lt << ", %sp1nc2_" << lt << ", %sp1nc3_" << lt << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_s4, %sp1nsv_" << lt << " : vector<4xf32>\n"
        << "                spirv.Store \"Function\" %v_c4, %sp1ncv_" << lt << " : vector<4xf32>\n"
        << "                spirv.Branch ^spv1" << lt << "_c\n"
        << "              ^spv1" << lt << "_c:\n"
        << "                %spv1" << lt << "_cn = spirv.IAdd %spv1" << lt << "_c, %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %spv1" << lt << "_cn : i32\n"
        << "                spirv.Branch ^spv1" << lt << "_h\n"
        << "              ^spv1" << lt << "_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %spv_sf_" << lt << " = spirv.Load \"Function\" %v_s4 : vector<4xf32>\n"
        << "              %spv_cf_" << lt << " = spirv.Load \"Function\" %v_c4 : vector<4xf32>\n"
        << "              %spv_sumv_" << lt << " = spirv.FAdd %spv_sf_" << lt << ", %spv_cf_" << lt << " : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %spv_sm" << k << "_" << lt << " = spirv.CompositeExtract %spv_sumv_" << lt << "[" << k << " : i32] : vector<4xf32>\n";
    }
    out << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^spv2" << lt << "_h\n"
        << "              ^spv2" << lt << "_h:\n"
        << "                %spv2" << lt << "_c = spirv.Load \"Function\" %v_j : i32\n"
        << "                %spv2" << lt << "_lt = spirv.ULessThan %spv2" << lt << "_c, %cols : i32\n"
        << "                spirv.BranchConditional %spv2" << lt << "_lt, ^spv2" << lt << "_b, ^spv2" << lt << "_e\n"
        << "              ^spv2" << lt << "_b:\n"
        << "                %spv2" << lt << "_o = spirv.IMul %spv2" << lt << "_c, %spv_S4 : i32\n"
        << "                %spv2" << lt << "_i = spirv.IAdd %spv_base, %spv2" << lt << "_o : i32\n";
    std::string dy2[4], y2[4], o2[4];
    emit_load_sp4("sp2dy_" + lt, b1_sp, "%spv2" + lt + "_i", dy2);
    emit_load_sp4("sp2y_" + lt, b2_sp, "%spv2" + lt + "_i", y2);
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      o2[k] = "%sp2o" + ks + "_" + lt;
      if (lg == 0) {
        out << "                %sp2l" << ks << "_" << lt << " = spirv.FMul " << y2[k] << ", %log2e_f : f32\n"
            << "                %sp2e" << ks << "_" << lt << " = spirv.GL.Exp2 %sp2l" << ks << "_" << lt << " : f32\n"
            << "                %sp2p" << ks << "_" << lt << " = spirv.FMul %sp2e" << ks << "_" << lt << ", %spv_sm" << ks << "_" << lt << " : f32\n"
            << "                " << o2[k] << " = spirv.FSub " << dy2[k] << ", %sp2p" << ks << "_" << lt << " : f32\n";
      } else {
        out << "                %sp2d" << ks << "_" << lt << " = spirv.FSub " << dy2[k] << ", %spv_sm" << ks << "_" << lt << " : f32\n"
            << "                " << o2[k] << " = spirv.FMul " << y2[k] << ", %sp2d" << ks << "_" << lt << " : f32\n";
      }
    }
    emit_store_sp4("sp2st_" + lt, b0_sp, "%spv2" + lt + "_i", o2);
    out << "                spirv.Branch ^spv2" << lt << "_c\n"
        << "              ^spv2" << lt << "_c:\n"
        << "                %spv2" << lt << "_cn = spirv.IAdd %spv2" << lt << "_c, %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %spv2" << lt << "_cn : i32\n"
        << "                spirv.Branch ^spv2" << lt << "_h\n"
        << "              ^spv2" << lt << "_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^spv_lg_d\n";
  }
  out << "            ^spv_lg_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^spv_d\n"
      << "          ^spv_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sp_done\n"
      // Scalar Spatial Backward (odd S, pure FP32 Neumaier)
      << "        ^sp_sc:\n"
      << "          %sps_tot = spirv.IMul %sp_outer, %leg_log : i32\n"
      << "          %sps_lt = spirv.ULessThan %sp_gidx, %sps_tot : i32\n"
      << "          %sps_ok = spirv.LogicalAnd %sps_lt, %sp_snz : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sps_ok, ^sps_w, ^sps_d\n"
      << "          ^sps_w:\n"
      << "            %sps_Ss = spirv.Select %sp_snz, %leg_log, %c1 : i1, i32\n";
  b216::emit_divmod_fast(out, "sps", "%sp_gidx", "%sps_Ss", "%sps_n", "%sps_s");
  out << "            %sps_cs = spirv.IMul %cols, %leg_log : i32\n"
      << "            %sps_nc = spirv.IMul %sps_n, %sps_cs : i32\n"
      << "            %sps_base = spirv.IAdd %sps_nc, %sps_s : i32\n"
      << "            spirv.Store \"Function\" %v_sf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_cf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sps1_h\n"
      << "            ^sps1_h:\n"
      << "              %sps1_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sps1_lt = spirv.ULessThan %sps1_c, %cols : i32\n"
      << "              spirv.BranchConditional %sps1_lt, ^sps1_b, ^sps1_e\n"
      << "            ^sps1_b:\n"
      << "              %sps1_o = spirv.IMul %sps1_c, %leg_log : i32\n"
      << "              %sps1_i = spirv.IAdd %sps_base, %sps1_o : i32\n";
  emit_load_s("sps1dy", "%b1", "%sps1_i", "%sps1_dy");
  emit_load_s("sps1y", "%b2", "%sps1_i", "%sps1_y");
  out << "              %sps1_p = spirv.FMul %sps1_dy, %sps1_y : f32\n"
      << "              %sps1_tm = spirv.Select %log_b31, %sps1_dy, %sps1_p : i1, f32\n";
  emit_neumaier_add("sps1", "%sps1_tm");
  out << "              spirv.Branch ^sps1_c\n"
      << "            ^sps1_c:\n"
      << "              %sps1_cn = spirv.IAdd %sps1_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sps1_cn : i32\n"
      << "              spirv.Branch ^sps1_h\n"
      << "            ^sps1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sps_s0 = spirv.Load \"Function\" %v_sf : f32\n"
      << "            %sps_c0 = spirv.Load \"Function\" %v_cf : f32\n"
      << "            %sps_sum = spirv.FAdd %sps_s0, %sps_c0 : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sps2_h\n"
      << "            ^sps2_h:\n"
      << "              %sps2_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sps2_lt = spirv.ULessThan %sps2_c, %cols : i32\n"
      << "              spirv.BranchConditional %sps2_lt, ^sps2_b, ^sps2_e\n"
      << "            ^sps2_b:\n"
      << "              %sps2_o = spirv.IMul %sps2_c, %leg_log : i32\n"
      << "              %sps2_i = spirv.IAdd %sps_base, %sps2_o : i32\n";
  emit_load_s("sps2dy", "%b1", "%sps2_i", "%sps2_dy");
  emit_load_s("sps2y", "%b2", "%sps2_i", "%sps2_y");
  out << "              %sps2_yl = spirv.FMul %sps2_y, %log2e_f : f32\n"
      << "              %sps2_ey = spirv.GL.Exp2 %sps2_yl : f32\n"
      << "              %sps2_pr = spirv.FMul %sps2_ey, %sps_sum : f32\n"
      << "              %sps2_dxl = spirv.FSub %sps2_dy, %sps2_pr : f32\n"
      << "              %sps2_df = spirv.FSub %sps2_dy, %sps_sum : f32\n"
      << "              %sps2_dxs = spirv.FMul %sps2_y, %sps2_df : f32\n"
      << "              %sps2_dx = spirv.Select %log_b31, %sps2_dxl, %sps2_dxs : i1, f32\n";
  emit_store_s("sps2o", "%b0", "%sps2_i", "%sps2_dx");
  out << "              spirv.Branch ^sps2_c\n"
      << "            ^sps2_c:\n"
      << "              %sps2_cn = spirv.IAdd %sps2_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sps2_cn : i32\n"
      << "              spirv.Branch ^sps2_h\n"
      << "            ^sps2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sps_d\n"
      << "          ^sps_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sp_done\n"
      << "        ^sp_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_done\n"
      // =========================================================================
      // Non-Spatial Backward (bit 29 = 0)
      // =========================================================================
      << "      ^path_nonspatial:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_warp, ^path_warp, ^path_wg\n"
      // PATH A: 32-lane sub-warp per row (cols <= 256, 0 barriers, pure FP32 TwoSum!)
      << "        ^path_warp:\n"
      << "          %wrow0 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "          %wrow = spirv.IAdd %wrow0, %w32 : i32\n"
      << "          %wrow_ok = spirv.ULessThan %wrow, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wrow_ok, ^w_work, ^w_done\n"
      << "          ^w_work:\n"
      << "            %w_rb = spirv.IMul %wrow, %cols : i32\n"
      << "            spirv.Store \"Function\" %v_sf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_cf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^wp1_h\n"
      << "            ^wp1_h:\n"
      << "              %wp1_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %wp1_lt = spirv.ULessThan %wp1_k, %c8 : i32\n"
      << "              spirv.BranchConditional %wp1_lt, ^wp1_b, ^wp1_e\n"
      << "            ^wp1_b:\n"
      << "              %wp1_c0 = spirv.ShiftLeftLogical %wp1_k, %c5 : i32, i32\n"
      << "              %wp1_c = spirv.IAdd %wp1_c0, %l32 : i32\n"
      << "              %wp1_ok = spirv.ULessThan %wp1_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wp1_ok, ^wp1_ld, ^wp1_sk\n"
      << "              ^wp1_ld:\n"
      << "                %wp1_gi = spirv.IAdd %w_rb, %wp1_c : i32\n";
  emit_load_s("wp1dy", "%b1", "%wp1_gi", "%wp1_dy");
  emit_load_s("wp1y", "%b2", "%wp1_gi", "%wp1_y");
  out << "                %wp1_pdy = spirv.AccessChain %v_wdy[%wp1_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                %wp1_py = spirv.AccessChain %v_wy[%wp1_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                spirv.Store \"Function\" %wp1_pdy, %wp1_dy : f32\n"
      << "                spirv.Store \"Function\" %wp1_py, %wp1_y : f32\n";
  emit_neumaier_add("wp1", "%wp1_dy");
  out << "                spirv.Branch ^wp1_sk\n"
      << "              ^wp1_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wp1_c\n"
      << "            ^wp1_c:\n"
      << "              %wp1_kn = spirv.IAdd %wp1_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %wp1_kn : i32\n"
      << "              spirv.Branch ^wp1_h\n"
      << "            ^wp1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %w_ts = spirv.Load \"Function\" %v_sf : f32\n"
      << "            %w_tc = spirv.Load \"Function\" %v_cf : f32\n";
  // 32-lane sub-warp TwoSum (Wave32 & Wave64 safe!)
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cs = "%w_ts", cc = "%w_tc";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "wt" + std::to_string(s);
      out << "            %" << sp << "_os = spirv.GroupNonUniformShuffleXor <Subgroup> " << cs
          << ", " << masks[s] << " : f32, i32\n"
          << "            %" << sp << "_oc = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc
          << ", " << masks[s] << " : f32, i32\n";
      b216::emit_twosum_merge(out, sp, cs, cc, "%" + sp + "_os", "%" + sp + "_oc", "%" + sp + "_ns",
                              "%" + sp + "_nc");
      cs = "%" + sp + "_ns";
      cc = "%" + sp + "_nc";
    }
    out << "            %w_sumf = spirv.FAdd " << cs << ", " << cc << " : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^wp2_h\n"
      << "            ^wp2_h:\n"
      << "              %wp2_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %wp2_lt = spirv.ULessThan %wp2_k, %c8 : i32\n"
      << "              spirv.BranchConditional %wp2_lt, ^wp2_b, ^wp2_e\n"
      << "            ^wp2_b:\n"
      << "              %wp2_c0 = spirv.ShiftLeftLogical %wp2_k, %c5 : i32, i32\n"
      << "              %wp2_c = spirv.IAdd %wp2_c0, %l32 : i32\n"
      << "              %wp2_ok = spirv.ULessThan %wp2_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %wp2_ok, ^wp2_st, ^wp2_sk\n"
      << "              ^wp2_st:\n"
      << "                %wp2_pdy = spirv.AccessChain %v_wdy[%wp2_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                %wp2_py = spirv.AccessChain %v_wy[%wp2_k] : !spirv.ptr<!spirv.array<8 x f32>, Function>, i32 -> !spirv.ptr<f32, Function>\n"
      << "                %wp2_dy = spirv.Load \"Function\" %wp2_pdy : f32\n"
      << "                %wp2_y = spirv.Load \"Function\" %wp2_py : f32\n"
      << "                %wp2_yl = spirv.FMul %wp2_y, %log2e_f : f32\n"
      << "                %wp2_ey = spirv.GL.Exp2 %wp2_yl : f32\n"
      << "                %wp2_sc = spirv.Select %is_log, %wp2_ey, %wp2_y : i1, f32\n"
      << "                %wp2_pr = spirv.FMul %wp2_sc, %w_sumf : f32\n"
      << "                %wp2_dx = spirv.FSub %wp2_dy, %wp2_pr : f32\n"
      << "                %wp2_gi = spirv.IAdd %w_rb, %wp2_c : i32\n";
  emit_store_s("wp2o", "%b0", "%wp2_gi", "%wp2_dx");
  out << "                spirv.Branch ^wp2_sk\n"
      << "              ^wp2_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wp2_c\n"
      << "            ^wp2_c:\n"
      << "              %wp2_kn = spirv.IAdd %wp2_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %wp2_kn : i32\n"
      << "              spirv.Branch ^wp2_h\n"
      << "            ^wp2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^w_done\n"
      << "          ^w_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ns_done\n"
      // =========================================================================
      // PATH B & C: 1 WG per row (wid < rows)
      // =========================================================================
      << "        ^path_wg:\n"
      << "          %wg_ok = spirv.ULessThan %wid, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wg_ok, ^wg_work, ^wg_done\n"
      << "          ^wg_work:\n"
      << "            %rbase = spirv.IMul %wid, %cols : i32\n"
      << "            %cmk = spirv.BitwiseAnd %cols, %c_mk : i32\n"
      << "            %is_vec = spirv.IEqual %cmk, %c0 : i32\n"
      << "            %nV = spirv.ShiftRightLogical %cols, %c_sh : i32, i32\n"
      << "            %rbaseV = spirv.IMul %wid, %nV : i32\n"
      << "            %le_ca = spirv.ULessThanEqual %nV, %c1024 : i32\n"
      << "            %use_ca = spirv.LogicalAnd %is_vec, %le_ca : i1\n"
      << "            spirv.Store \"Function\" %v_sf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_cf, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_ca, ^wg_cached, ^wg_stream\n"
      // PATH B: 1-DRAM-read dy-Cached (cols <= 4096 f32 / 8192 16b! 0 LDS <= 2560 f32 / 5120 16b!)
      //   Caches ONLY dy (Pass 1 never needs y -> 2x cache width & fewer VGPRs, 100% dx==y/dx==dy safe!).
      << "            ^wg_cached:\n";
  const char* const off_b[5] = {"%c0", "%c128", "%c256", "%c384", "%c512"};
  for (int r = 0; r < 5; ++r) {
    const std::string rs = std::to_string(r);
    const std::string jv = (r == 0) ? "%tid" : ("%bc1j_" + rs);
    if (r > 0) out << "              " << jv << " = spirv.IAdd %tid, " << off_b[r] << " : i32\n";
    out << "              %bc1ok_" << rs << " = spirv.ULessThan " << jv << ", %nV : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %bc1ok_" << rs << ", ^bc1r" << rs << ", ^bc1d" << rs << "\n"
        << "              ^bc1r" << rs << ":\n"
        << "                %bc1gi_" << rs << " = spirv.IAdd %rbaseV, " << jv << " : i32\n"
        << "                %bc1dp_" << rs << " = spirv.AccessChain %b1_v4[%c0, %bc1gi_" << rs << "] : "
        << sbV4 << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
        << "                %bc1dv_" << rs << " = spirv.Load \"StorageBuffer\" %bc1dp_" << rs << " : " << v4Ty << "\n"
        << "                spirv.Store \"Function\" %v_rdy" << rs << ", %bc1dv_" << rs << " : " << v4Ty << "\n";
    std::string dye[8];
    emit_unpack_16b("bc1_" + rs, "%bc1dv_" + rs, dye);
    emit_neumaier_vec("bc1n_" + rs, dye);
    out << "                spirv.Branch ^bc1d" << rs << "\n"
        << "              ^bc1d" << rs << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              %bc_j640 = spirv.IAdd %tid, %c640 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %bc_j640 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^bc1lh\n"
      << "              ^bc1lh:\n"
      << "                %bc1lj = spirv.Load \"Function\" %v_j : i32\n"
      << "                %bc1llt = spirv.ULessThan %bc1lj, %nV : i32\n"
      << "                spirv.BranchConditional %bc1llt, ^bc1lb, ^bc1le\n"
      << "              ^bc1lb:\n"
      << "                %bc1lgi = spirv.IAdd %rbaseV, %bc1lj : i32\n"
      << "                %bc1ldp = spirv.AccessChain %b1_v4[%c0, %bc1lgi] : " << sbV4
      << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
      << "                %bc1ldv = spirv.Load \"StorageBuffer\" %bc1ldp : " << v4Ty << "\n"
      << "                %bc1lsi = spirv.ISub %bc1lj, %c640 : i32\n"
      << "                %bc1lsp = spirv.AccessChain %shX[%bc1lsi] : " << wgX << ", i32 -> " << pWgV << "\n"
      << "                spirv.Store \"Workgroup\" %bc1lsp, %bc1ldv : " << v4Ty << "\n";
  {
    std::string dye[8];
    emit_unpack_16b("bc1l", "%bc1ldv", dye);
    emit_neumaier_vec("bc1ln", dye);
  }
  out << "                spirv.Branch ^bc1lc\n"
      << "              ^bc1lc:\n"
      << "                %bc1ljn = spirv.IAdd %bc1lj, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %bc1ljn : i32\n"
      << "                spirv.Branch ^bc1lh\n"
      << "              ^bc1le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %bc_ts = spirv.Load \"Function\" %v_sf : f32\n"
      << "              %bc_tc = spirv.Load \"Function\" %v_cf : f32\n";
  b216::emit_wg_twosum_p(out, "bc", "%bc_ts", "%bc_tc", wgRed, "%bc_sumf");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_log, ^bc2_lg, ^bc2_sm\n";
  for (int lg = 0; lg < 2; ++lg) {
    const std::string lt = (lg == 0) ? "lg" : "sm";
    out << "              ^bc2_" << lt << ":\n";
    for (int r = 0; r < 5; ++r) {
      const std::string rs = std::to_string(r);
      const std::string jv = (r == 0) ? "%tid" : ("%bc1j_" + rs);
      out << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %bc1ok_" << rs << ", ^bc2" << lt << "r" << rs
          << ", ^bc2" << lt << "d" << rs << "\n"
          << "                ^bc2" << lt << "r" << rs << ":\n"
          << "                  %bc2" << lt << "gi_" << rs << " = spirv.IAdd %rbaseV, " << jv << " : i32\n"
          << "                  %bc2" << lt << "yp_" << rs << " = spirv.AccessChain %b2_v4[%c0, %bc2" << lt << "gi_" << rs << "] : "
          << sbV4 << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
          << "                  %bc2" << lt << "yv_" << rs << " = spirv.Load \"StorageBuffer\" %bc2" << lt << "yp_" << rs << " : " << v4Ty << "\n"
          << "                  %bc2" << lt << "dv_" << rs << " = spirv.Load \"Function\" %v_rdy" << rs << " : " << v4Ty << "\n";
      emit_apply_bwd_v4("bc2" + lt + rs, "%bc2" + lt + "dv_" + rs, "%bc2" + lt + "yv_" + rs,
                        "%bc2" + lt + "gi_" + rs, lg == 0, "%bc_sumf");
      out << "                  spirv.Branch ^bc2" << lt << "d" << rs << "\n"
          << "                ^bc2" << lt << "d" << rs << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Store \"Function\" %v_j, %bc_j640 : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^bc2" << lt << "lh\n"
        << "                ^bc2" << lt << "lh:\n"
        << "                  %bc2" << lt << "lj = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %bc2" << lt << "llt = spirv.ULessThan %bc2" << lt << "lj, %nV : i32\n"
        << "                  spirv.BranchConditional %bc2" << lt << "llt, ^bc2" << lt << "lb, ^bc2" << lt << "le\n"
        << "                ^bc2" << lt << "lb:\n"
        << "                  %bc2" << lt << "lgi = spirv.IAdd %rbaseV, %bc2" << lt << "lj : i32\n"
        << "                  %bc2" << lt << "lyp = spirv.AccessChain %b2_v4[%c0, %bc2" << lt << "lgi] : " << sbV4
        << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
        << "                  %bc2" << lt << "lyv = spirv.Load \"StorageBuffer\" %bc2" << lt << "lyp : " << v4Ty << "\n"
        << "                  %bc2" << lt << "lsi = spirv.ISub %bc2" << lt << "lj, %c640 : i32\n"
        << "                  %bc2" << lt << "lsp = spirv.AccessChain %shX[%bc2" << lt << "lsi] : " << wgX << ", i32 -> " << pWgV << "\n"
        << "                  %bc2" << lt << "ldv = spirv.Load \"Workgroup\" %bc2" << lt << "lsp : " << v4Ty << "\n";
    emit_apply_bwd_v4("bc2" + lt + "l", "%bc2" + lt + "ldv", "%bc2" + lt + "lyv",
                      "%bc2" + lt + "lgi", lg == 0, "%bc_sumf");
    out << "                  spirv.Branch ^bc2" << lt << "lc\n"
        << "                ^bc2" << lt << "lc:\n"
        << "                  %bc2" << lt << "ljn = spirv.IAdd %bc2" << lt << "lj, %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %bc2" << lt << "ljn : i32\n"
        << "                  spirv.Branch ^bc2" << lt << "lh\n"
        << "                ^bc2" << lt << "le:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^bc2_done\n";
  }
  out << "              ^bc2_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_p_done\n"
      // =========================================================================
      // PATH C: Unaligned-Row 16B Coalesced Streaming + Sparse-dy Fast Paths
      //   Works for ALL cols >= 1! Pure FP32 TwoSum + 2x-pipelined loads (<= 56 VGPR)!
      // =========================================================================
      << "            ^wg_stream:\n"
      << "              %sc_rend = spirv.IAdd %rbase, %cols : i32\n"
      << "              %sc_hrem = spirv.BitwiseAnd %rbase, %c_mk : i32\n"
      << "              %sc_hz = spirv.IEqual %sc_hrem, %c0 : i32\n"
      << "              %sc_hdiff = spirv.ISub %c_kE, %sc_hrem : i32\n"
      << "              %sc_hraw = spirv.Select %sc_hz, %c0, %sc_hdiff : i1, i32\n"
      << "              %sc_hlt = spirv.ULessThan %sc_hraw, %cols : i32\n"
      << "              %sc_head = spirv.Select %sc_hlt, %sc_hraw, %cols : i1, i32\n"
      << "              %sc_mids = spirv.IAdd %rbase, %sc_head : i32\n"
      << "              %sc_traw = spirv.BitwiseAnd %sc_rend, %c_mk : i32\n"
      << "              %sc_mider = spirv.ISub %sc_rend, %sc_traw : i32\n"
      << "              %sc_hasm = spirv.ULessThanEqual %sc_mids, %sc_mider : i32\n"
      << "              %sc_mide = spirv.Select %sc_hasm, %sc_mider, %sc_mids : i1, i32\n"
      << "              %sc_tail = spirv.ISub %sc_rend, %sc_mide : i32\n"
      << "              %sc_vstart = spirv.ShiftRightLogical %sc_mids, %c_sh : i32, i32\n"
      << "              %sc_vend = spirv.ShiftRightLogical %sc_mide, %c_sh : i32, i32\n"
      << "              %sc_vcnt = spirv.ISub %sc_vend, %sc_vstart : i32\n"
      << "              spirv.Store \"Function\" %v_nzc, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_nzi, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_nzv, %z_f : f32\n"
      // Head scalar elements
      << "              %bs1_ih = spirv.ULessThan %tid, %sc_head : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %bs1_ih, ^bs1_hd, ^bs1_hdd\n"
      << "              ^bs1_hd:\n"
      << "                %bs1_hi = spirv.IAdd %rbase, %tid : i32\n";
  emit_load_s("bs1hd", "%b1", "%bs1_hi", "%bs1h_dy");
  emit_nz_track_s("bs1h", "%bs1_hi", "%bs1h_dy");
  emit_neumaier_add("bs1h", "%bs1h_dy");
  out << "                spirv.Branch ^bs1_hdd\n"
      << "              ^bs1_hdd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Tail scalar elements
      << "              %bs1_it = spirv.ULessThan %tid, %sc_tail : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %bs1_it, ^bs1_tl, ^bs1_tld\n"
      << "              ^bs1_tl:\n"
      << "                %bs1_ti = spirv.IAdd %sc_mide, %tid : i32\n";
  emit_load_s("bs1tl", "%b1", "%bs1_ti", "%bs1t_dy");
  emit_nz_track_s("bs1t", "%bs1_ti", "%bs1t_dy");
  emit_neumaier_add("bs1t", "%bs1t_dy");
  out << "                spirv.Branch ^bs1_tld\n"
      << "              ^bs1_tld:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Main 2x-pipelined 16B Pass 1 with bitwise zero-skip!
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              %bs1_gt128 = spirv.UGreaterThan %sc_vcnt, %c128 : i32\n"
      << "              %bs1_vm128 = spirv.ISub %sc_vcnt, %c128 : i32\n"
      << "              %bs1_lim2 = spirv.Select %bs1_gt128, %bs1_vm128, %c0 : i1, i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^bs1q_h\n"
      << "              ^bs1q_h:\n"
      << "                %bs1q_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %bs1q_lt = spirv.ULessThan %bs1q_j, %bs1_lim2 : i32\n"
      << "                spirv.BranchConditional %bs1q_lt, ^bs1q_b, ^bs1q_e\n"
      << "              ^bs1q_b:\n"
      << "                %bs1q_j1 = spirv.IAdd %bs1q_j, %c128 : i32\n"
      << "                %bs1q_i0 = spirv.IAdd %sc_vstart, %bs1q_j : i32\n"
      << "                %bs1q_i1 = spirv.IAdd %sc_vstart, %bs1q_j1 : i32\n"
      << "                %bs1q_p0 = spirv.AccessChain %b1_v4[%c0, %bs1q_i0] : " << sbV4
      << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
      << "                %bs1q_p1 = spirv.AccessChain %b1_v4[%c0, %bs1q_i1] : " << sbV4
      << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
      << "                %bs1q_v0 = spirv.Load \"StorageBuffer\" %bs1q_p0 : " << v4Ty << "\n"
      << "                %bs1q_v1 = spirv.Load \"StorageBuffer\" %bs1q_p1 : " << v4Ty << "\n";
  for (int q = 0; q < 2; ++q) {
    const std::string qs = std::to_string(q);
    const std::string bq = is_16bit ? ("%bs1q_v" + qs) : ("%bs1q_b" + qs);
    if (!is_16bit) {
      out << "                %bs1q_b" << qs << " = spirv.Bitcast %bs1q_v" << qs << " : vector<4xf32> to vector<4xi32>\n";
    }
    out << "                %bs1q_a" << qs << " = spirv.CompositeExtract " << bq << "[0 : i32] : vector<4xi32>\n"
        << "                %bs1q_c" << qs << " = spirv.CompositeExtract " << bq << "[1 : i32] : vector<4xi32>\n"
        << "                %bs1q_d" << qs << " = spirv.CompositeExtract " << bq << "[2 : i32] : vector<4xi32>\n"
        << "                %bs1q_e" << qs << " = spirv.CompositeExtract " << bq << "[3 : i32] : vector<4xi32>\n"
        << "                %bs1q_ac" << qs << " = spirv.BitwiseOr %bs1q_a" << qs << ", %bs1q_c" << qs << " : i32\n"
        << "                %bs1q_de" << qs << " = spirv.BitwiseOr %bs1q_d" << qs << ", %bs1q_e" << qs << " : i32\n"
        << "                %bs1q_or" << qs << " = spirv.BitwiseOr %bs1q_ac" << qs << ", %bs1q_de" << qs << " : i32\n";
  }
  out << "                %bs1q_o01 = spirv.BitwiseOr %bs1q_or0, %bs1q_or1 : i32\n"
      << "                %bs1q_mk = spirv.BitwiseAnd %bs1q_o01, %c_mm : i32\n"
      << "                %bs1q_any = spirv.INotEqual %bs1q_mk, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bs1q_any, ^bs1q_nz, ^bs1q_z\n"
      << "                ^bs1q_nz:\n";
  std::string qsum[2];
  for (int q = 0; q < 2; ++q) {
    const std::string qs = std::to_string(q);
    const std::string bq = is_16bit ? ("%bs1q_v" + qs) : ("%bs1q_b" + qs);
    std::string qe[8];
    emit_unpack_16b("bs1q" + qs, "%bs1q_v" + qs, qe);
    emit_nz_track_16b("bs1qt" + qs, "%bs1q_i" + qs, bq, qe);
    if (is_16bit) {
      out << "                  %bs1q_s01_" << qs << " = spirv.FAdd " << qe[0] << ", " << qe[1] << " : f32\n"
          << "                  %bs1q_s23_" << qs << " = spirv.FAdd " << qe[2] << ", " << qe[3] << " : f32\n"
          << "                  %bs1q_s45_" << qs << " = spirv.FAdd " << qe[4] << ", " << qe[5] << " : f32\n"
          << "                  %bs1q_s67_" << qs << " = spirv.FAdd " << qe[6] << ", " << qe[7] << " : f32\n"
          << "                  %bs1q_s03_" << qs << " = spirv.FAdd %bs1q_s01_" << qs << ", %bs1q_s23_" << qs << " : f32\n"
          << "                  %bs1q_s47_" << qs << " = spirv.FAdd %bs1q_s45_" << qs << ", %bs1q_s67_" << qs << " : f32\n"
          << "                  %bs1q_sm_" << qs << " = spirv.FAdd %bs1q_s03_" << qs << ", %bs1q_s47_" << qs << " : f32\n";
    } else {
      out << "                  %bs1q_s01_" << qs << " = spirv.FAdd " << qe[0] << ", " << qe[1] << " : f32\n"
          << "                  %bs1q_s23_" << qs << " = spirv.FAdd " << qe[2] << ", " << qe[3] << " : f32\n"
          << "                  %bs1q_sm_" << qs << " = spirv.FAdd %bs1q_s01_" << qs << ", %bs1q_s23_" << qs << " : f32\n";
    }
    qsum[q] = "%bs1q_sm_" + qs;
  }
  out << "                  %bs1q_smt = spirv.FAdd " << qsum[0] << ", " << qsum[1] << " : f32\n";
  emit_neumaier_add("bs1qn", "%bs1q_smt");
  out << "                  spirv.Branch ^bs1q_z\n"
      << "                ^bs1q_z:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bs1q_c\n"
      << "              ^bs1q_c:\n"
      << "                %bs1q_jn = spirv.IAdd %bs1q_j, %c256 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %bs1q_jn : i32\n"
      << "                spirv.Branch ^bs1q_h\n"
      << "              ^bs1q_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Tail single 16B vector in Pass 1
      << "              %bs1t_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %bs1t_lt = spirv.ULessThan %bs1t_j, %sc_vcnt : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %bs1t_lt, ^bs1t_b, ^bs1t_e\n"
      << "              ^bs1t_b:\n"
      << "                %bs1t_i = spirv.IAdd %sc_vstart, %bs1t_j : i32\n"
      << "                %bs1t_p = spirv.AccessChain %b1_v4[%c0, %bs1t_i] : " << sbV4
      << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
      << "                %bs1t_v = spirv.Load \"StorageBuffer\" %bs1t_p : " << v4Ty << "\n";
  const std::string bs1t_bits = is_16bit ? "%bs1t_v" : "%bs1t_b";
  if (!is_16bit) {
    out << "                %bs1t_b = spirv.Bitcast %bs1t_v : vector<4xf32> to vector<4xi32>\n";
  }
  out << "                %bs1t_a = spirv.CompositeExtract " << bs1t_bits << "[0 : i32] : vector<4xi32>\n"
      << "                %bs1t_c = spirv.CompositeExtract " << bs1t_bits << "[1 : i32] : vector<4xi32>\n"
      << "                %bs1t_d = spirv.CompositeExtract " << bs1t_bits << "[2 : i32] : vector<4xi32>\n"
      << "                %bs1t_e = spirv.CompositeExtract " << bs1t_bits << "[3 : i32] : vector<4xi32>\n"
      << "                %bs1t_ac = spirv.BitwiseOr %bs1t_a, %bs1t_c : i32\n"
      << "                %bs1t_de = spirv.BitwiseOr %bs1t_d, %bs1t_e : i32\n"
      << "                %bs1t_or = spirv.BitwiseOr %bs1t_ac, %bs1t_de : i32\n"
      << "                %bs1t_mk = spirv.BitwiseAnd %bs1t_or, %c_mm : i32\n"
      << "                %bs1t_any = spirv.INotEqual %bs1t_mk, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bs1t_any, ^bs1t_nz, ^bs1t_z\n"
      << "                ^bs1t_nz:\n";
  {
    std::string te[8];
    emit_unpack_16b("bs1t", "%bs1t_v", te);
    emit_nz_track_16b("bs1tt", "%bs1t_i", bs1t_bits, te);
    emit_neumaier_vec("bs1tn", te);
  }
  out << "                  spirv.Branch ^bs1t_z\n"
      << "                ^bs1t_z:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bs1t_e\n"
      << "              ^bs1t_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Wave32/64 portable 1-barrier WG reduction of TwoSum (sf, cf) AND (nzc, nzi, nzv)!
      << "              %bs_sf0 = spirv.Load \"Function\" %v_sf : f32\n"
      << "              %bs_cf0 = spirv.Load \"Function\" %v_cf : f32\n"
      << "              %bs_tc0 = spirv.Load \"Function\" %v_nzc : i32\n"
      << "              %bs_ti0 = spirv.Load \"Function\" %v_nzi : i32\n"
      << "              %bs_tv0f = spirv.Load \"Function\" %v_nzv : f32\n"
      << "              %bs_tv0 = spirv.Bitcast %bs_tv0f : f32 to i32\n"
      << "              %bs_m32 = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "              %bs64_os = spirv.GroupNonUniformShuffleXor <Subgroup> %bs_sf0, %bs_m32 : f32, i32\n"
      << "              %bs64_oc = spirv.GroupNonUniformShuffleXor <Subgroup> %bs_cf0, %bs_m32 : f32, i32\n";
  b216::emit_twosum_merge(out, "bs64", "%bs_sf0", "%bs_cf0", "%bs64_os", "%bs64_oc", "%bs64_ns",
                          "%bs64_nc");
  out << "              %bs64_oz = spirv.GroupNonUniformShuffleXor <Subgroup> %bs_tc0, %bs_m32 : i32, i32\n"
      << "              %bs64_oi = spirv.GroupNonUniformShuffleXor <Subgroup> %bs_ti0, %bs_m32 : i32, i32\n"
      << "              %bs64_ov = spirv.GroupNonUniformShuffleXor <Subgroup> %bs_tv0, %bs_m32 : i32, i32\n"
      << "              %bs64_zc = spirv.IAdd %bs_tc0, %bs64_oz : i32\n"
      << "              %bs64_nz = spirv.GL.SMin %bs64_zc, %c2 : i32\n"
      << "              %bs64_p1 = spirv.INotEqual %bs_tc0, %c0 : i32\n"
      << "              %bs64_ni = spirv.Select %bs64_p1, %bs_ti0, %bs64_oi : i1, i32\n"
      << "              %bs64_nv = spirv.Select %bs64_p1, %bs_tv0, %bs64_ov : i1, i32\n"
      << "              %bss0 = spirv.Select %is64, %bs64_ns, %bs_sf0 : i1, f32\n"
      << "              %bsc0 = spirv.Select %is64, %bs64_nc, %bs_cf0 : i1, f32\n"
      << "              %bsz0 = spirv.Select %is64, %bs64_nz, %bs_tc0 : i1, i32\n"
      << "              %bsi0 = spirv.Select %is64, %bs64_ni, %bs_ti0 : i1, i32\n"
      << "              %bsv0 = spirv.Select %is64, %bs64_nv, %bs_tv0 : i1, i32\n";
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cs = "%bss0", cc = "%bsc0", cz = "%bsz0", ci = "%bsi0", cv = "%bsv0";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "bsw" + std::to_string(s);
      out << "              %" << sp << "_os = spirv.GroupNonUniformShuffleXor <Subgroup> " << cs << ", " << masks[s] << " : f32, i32\n"
          << "              %" << sp << "_oc = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc << ", " << masks[s] << " : f32, i32\n";
      b216::emit_twosum_merge(out, sp, cs, cc, "%" + sp + "_os", "%" + sp + "_oc", "%" + sp + "_ns",
                              "%" + sp + "_nc");
      out << "              %" << sp << "_oz = spirv.GroupNonUniformShuffleXor <Subgroup> " << cz << ", " << masks[s] << " : i32, i32\n"
          << "              %" << sp << "_oi = spirv.GroupNonUniformShuffleXor <Subgroup> " << ci << ", " << masks[s] << " : i32, i32\n"
          << "              %" << sp << "_ov = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", " << masks[s] << " : i32, i32\n"
          << "              %" << sp << "_zs = spirv.IAdd " << cz << ", %" << sp << "_oz : i32\n"
          << "              %" << sp << "_nz = spirv.GL.SMin %" << sp << "_zs, %c2 : i32\n"
          << "              %" << sp << "_p1 = spirv.INotEqual " << cz << ", %c0 : i32\n"
          << "              %" << sp << "_ni = spirv.Select %" << sp << "_p1, " << ci << ", %" << sp << "_oi : i1, i32\n"
          << "              %" << sp << "_nv = spirv.Select %" << sp << "_p1, " << cv << ", %" << sp << "_ov : i1, i32\n";
      cs = "%" + sp + "_ns";
      cc = "%" + sp + "_nc";
      cz = "%" + sp + "_nz";
      ci = "%" + sp + "_ni";
      cv = "%" + sp + "_nv";
    }
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ln0, ^bs_shs, ^bs_she\n"
        << "              ^bs_shs:\n"
        << "                %bs_wps = spirv.AccessChain %shRed[%wp] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "                spirv.Store \"Workgroup\" %bs_wps, " << cs << " : f32\n"
        << "                %bs_wco = spirv.IAdd %wp, %c4 : i32\n"
        << "                %bs_wpc = spirv.AccessChain %shRed[%bs_wco] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "                spirv.Store \"Workgroup\" %bs_wpc, " << cc << " : f32\n"
        << "                %bs_ncp = spirv.AccessChain %shNz[%wp] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %bs_ncp, " << cz << " : i32\n"
        << "                %bs_nip = spirv.AccessChain %shNz[%bs_wco] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %bs_nip, " << ci << " : i32\n"
        << "                %bs_nvo = spirv.IAdd %wp, %c8 : i32\n"
        << "                %bs_nvp = spirv.AccessChain %shNz[%bs_nvo] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                spirv.Store \"Workgroup\" %bs_nvp, " << cv << " : i32\n"
        << "                spirv.Branch ^bs_she\n"
        << "              ^bs_she:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  }
  for (int w = 0; w < 4; ++w) {
    out << "              %bs_c4_" << w << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "              %bs_c8_" << w << " = spirv.Constant " << (8 + w) << " : i32\n"
        << "              %bs_sp" << w << " = spirv.AccessChain %shRed[%c" << w << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %bs_cp" << w << " = spirv.AccessChain %shRed[%bs_c4_" << w << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %bs_sv" << w << " = spirv.Load \"Workgroup\" %bs_sp" << w << " : f32\n"
        << "              %bs_cv" << w << " = spirv.Load \"Workgroup\" %bs_cp" << w << " : f32\n"
        << "              %bs_zp" << w << " = spirv.AccessChain %shNz[%c" << w << "] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %bs_ip" << w << " = spirv.AccessChain %shNz[%bs_c4_" << w << "] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %bs_vp" << w << " = spirv.AccessChain %shNz[%bs_c8_" << w << "] : " << wgNz << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %bs_zv" << w << " = spirv.Load \"Workgroup\" %bs_zp" << w << " : i32\n"
        << "              %bs_iv" << w << " = spirv.Load \"Workgroup\" %bs_ip" << w << " : i32\n"
        << "              %bs_vv" << w << " = spirv.Load \"Workgroup\" %bs_vp" << w << " : i32\n";
  }
  b216::emit_twosum_merge(out, "bsf01", "%bs_sv0", "%bs_cv0", "%bs_sv1", "%bs_cv1", "%bs_s01", "%bs_c01");
  b216::emit_twosum_merge(out, "bsf23", "%bs_sv2", "%bs_cv2", "%bs_sv3", "%bs_cv3", "%bs_s23", "%bs_c23");
  b216::emit_twosum_merge(out, "bsf03", "%bs_s01", "%bs_c01", "%bs_s23", "%bs_c23", "%bs_s03", "%bs_c03");
  out << "              %bs_sf = spirv.Select %is64, %bs_s01, %bs_s03 : i1, f32\n"
      << "              %bs_cf = spirv.Select %is64, %bs_c01, %bs_c03 : i1, f32\n"
      << "              %bs_sumf = spirv.FAdd %bs_sf, %bs_cf : f32\n"
      << "              %bs_nsumf = spirv.FNegate %bs_sumf : f32\n"
      << "              %bs_zs01 = spirv.IAdd %bs_zv0, %bs_zv1 : i32\n"
      << "              %bs_z01 = spirv.GL.SMin %bs_zs01, %c2 : i32\n"
      << "              %bs_p01 = spirv.INotEqual %bs_zv0, %c0 : i32\n"
      << "              %bs_i01 = spirv.Select %bs_p01, %bs_iv0, %bs_iv1 : i1, i32\n"
      << "              %bs_v01 = spirv.Select %bs_p01, %bs_vv0, %bs_vv1 : i1, i32\n"
      << "              %bs_zs23 = spirv.IAdd %bs_zv2, %bs_zv3 : i32\n"
      << "              %bs_z23 = spirv.GL.SMin %bs_zs23, %c2 : i32\n"
      << "              %bs_p23 = spirv.INotEqual %bs_zv2, %c0 : i32\n"
      << "              %bs_i23 = spirv.Select %bs_p23, %bs_iv2, %bs_iv3 : i1, i32\n"
      << "              %bs_v23 = spirv.Select %bs_p23, %bs_vv2, %bs_vv3 : i1, i32\n"
      << "              %bs_zs03 = spirv.IAdd %bs_z01, %bs_z23 : i32\n"
      << "              %bs_z03 = spirv.GL.SMin %bs_zs03, %c2 : i32\n"
      << "              %bs_p03 = spirv.INotEqual %bs_z01, %c0 : i32\n"
      << "              %bs_i03 = spirv.Select %bs_p03, %bs_i01, %bs_i23 : i1, i32\n"
      << "              %bs_v03 = spirv.Select %bs_p03, %bs_v01, %bs_v23 : i1, i32\n"
      << "              %bs_nzc = spirv.Select %is64, %bs_z01, %bs_z03 : i1, i32\n"
      << "              %bs_nzi = spirv.Select %is64, %bs_i01, %bs_i03 : i1, i32\n"
      << "              %bs_nzvi = spirv.Select %is64, %bs_v01, %bs_v03 : i1, i32\n"
      << "              %bs_nzvf = spirv.Bitcast %bs_nzvi : i32 to f32\n"
      << "              %bs_is_z = spirv.IEqual %bs_nzc, %c0 : i32\n"
      << "              %bs_is_1 = spirv.IEqual %bs_nzc, %c1 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %bs_is_z, ^bs2_zero, ^bs2_nz\n"
      // Pass 2A: all-zero dy -> write zeros only (0 reads!)
      << "              ^bs2_zero:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bs1_ih, ^bz_hd, ^bz_hdd\n"
      << "                ^bz_hd:\n"
      << "                  %bz_hi = spirv.IAdd %rbase, %tid : i32\n";
  emit_store_s("bzh", "%b0", "%bz_hi", "%z_f");
  out << "                  spirv.Branch ^bz_hdd\n"
      << "                ^bz_hdd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bs1_it, ^bz_tl, ^bz_tld\n"
      << "                ^bz_tl:\n"
      << "                  %bz_ti = spirv.IAdd %sc_mide, %tid : i32\n";
  emit_store_s("bzt", "%b0", "%bz_ti", "%z_f");
  out << "                  spirv.Branch ^bz_tld\n"
      << "                ^bz_tld:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^bzv_h\n"
      << "                ^bzv_h:\n"
      << "                  %bzv_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %bzv_lt = spirv.ULessThan %bzv_j, %sc_vcnt : i32\n"
      << "                  spirv.BranchConditional %bzv_lt, ^bzv_b, ^bzv_e\n"
      << "                ^bzv_b:\n"
      << "                  %bzv_i = spirv.IAdd %sc_vstart, %bzv_j : i32\n"
      << "                  %bzv_dp = spirv.AccessChain %b0_v4[%c0, %bzv_i] : " << sbV4
      << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %bzv_dp, %sc_z4 : " << v4Ty << "\n"
      << "                  spirv.Branch ^bzv_c\n"
      << "                ^bzv_c:\n"
      << "                  %bzv_jn = spirv.IAdd %bzv_j, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %bzv_jn : i32\n"
      << "                  spirv.Branch ^bzv_h\n"
      << "                ^bzv_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bs2_done\n"
      << "              ^bs2_nz:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bs_is_1, ^bs2_sp1, ^bs2_dn\n";
  for (int sparse = 1; sparse >= 0; --sparse) {
    const std::string sp = sparse ? "sp1" : "dn";
    out << "                ^bs2_" << sp << ":\n";
    if (sparse) {
      out << "                  %sp1_t0 = spirv.IEqual %tid, %c0 : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %sp1_t0, ^sp1_sy, ^sp1_syd\n"
          << "                  ^sp1_sy:\n";
      emit_load_s("sp1y0", "%b2", "%bs_nzi", "%sp1_y0");
      out << "                    spirv.Store \"Function\" %v_ynz, %sp1_y0 : f32\n"
          << "                    spirv.Branch ^sp1_syd\n"
          << "                  ^sp1_syd:\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    }
    out << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %is_log, ^" << sp << "_lg, ^" << sp << "_sm\n";
    for (int lg = 0; lg < 2; ++lg) {
      const std::string tag = sp + (lg == 0 ? "l" : "s");
      out << "                  ^" << sp << (lg == 0 ? "_lg" : "_sm") << ":\n"
          // Head
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %bs1_ih, ^" << tag << "_hd, ^" << tag << "_hdd\n"
          << "                    ^" << tag << "_hd:\n"
          << "                      %" << tag << "_hi = spirv.IAdd %rbase, %tid : i32\n";
      if (!sparse) emit_load_s(tag + "hdy", "%b1", "%" + tag + "_hi", "%" + tag + "_hdy");
      emit_load_s(tag + "hy", "%b2", "%" + tag + "_hi", "%" + tag + "_hy");
      const std::string hyv = (lg == 0) ? ("%" + tag + "_hyv") : ("%" + tag + "_hy");
      if (lg == 0) {
        out << "                      %" << tag << "_hyl = spirv.FMul %" << tag << "_hy, %log2e_f : f32\n"
            << "                      %" << tag << "_hyv = spirv.GL.Exp2 %" << tag << "_hyl : f32\n";
      }
      if (sparse) {
        out << "                      %" << tag << "_ho = spirv.FMul " << hyv << ", %bs_nsumf : f32\n";
      } else {
        out << "                      %" << tag << "_hp = spirv.FMul " << hyv << ", %bs_sumf : f32\n"
            << "                      %" << tag << "_ho = spirv.FSub %" << tag << "_hdy, %" << tag << "_hp : f32\n";
      }
      emit_store_s(tag + "ho", "%b0", "%" + tag + "_hi", "%" + tag + "_ho");
      out << "                      spirv.Branch ^" << tag << "_hdd\n"
          << "                    ^" << tag << "_hdd:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          // Tail
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %bs1_it, ^" << tag << "_tl, ^" << tag << "_tld\n"
          << "                    ^" << tag << "_tl:\n"
          << "                      %" << tag << "_ti = spirv.IAdd %sc_mide, %tid : i32\n";
      if (!sparse) emit_load_s(tag + "tdy", "%b1", "%" + tag + "_ti", "%" + tag + "_tdy");
      emit_load_s(tag + "ty", "%b2", "%" + tag + "_ti", "%" + tag + "_ty");
      const std::string tyv = (lg == 0) ? ("%" + tag + "_tyv") : ("%" + tag + "_ty");
      if (lg == 0) {
        out << "                      %" << tag << "_tyl = spirv.FMul %" << tag << "_ty, %log2e_f : f32\n"
            << "                      %" << tag << "_tyv = spirv.GL.Exp2 %" << tag << "_tyl : f32\n";
      }
      if (sparse) {
        out << "                      %" << tag << "_to = spirv.FMul " << tyv << ", %bs_nsumf : f32\n";
      } else {
        out << "                      %" << tag << "_tp = spirv.FMul " << tyv << ", %bs_sumf : f32\n"
            << "                      %" << tag << "_to = spirv.FSub %" << tag << "_tdy, %" << tag << "_tp : f32\n";
      }
      emit_store_s(tag + "to", "%b0", "%" + tag + "_ti", "%" + tag + "_to");
      out << "                      spirv.Branch ^" << tag << "_tld\n"
          << "                    ^" << tag << "_tld:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          // Main 2x-pipelined 16B loop + single tail vector
          << "                    spirv.Store \"Function\" %v_j, %tid : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^" << tag << "_v2h\n"
          << "                    ^" << tag << "_v2h:\n"
          << "                      %" << tag << "_j2 = spirv.Load \"Function\" %v_j : i32\n"
          << "                      %" << tag << "_lt2 = spirv.ULessThan %" << tag << "_j2, %bs1_lim2 : i32\n"
          << "                      spirv.BranchConditional %" << tag << "_lt2, ^" << tag << "_v2b, ^" << tag << "_v2e\n"
          << "                    ^" << tag << "_v2b:\n"
          << "                      %" << tag << "_j2b = spirv.IAdd %" << tag << "_j2, %c128 : i32\n"
          << "                      %" << tag << "_vi0 = spirv.IAdd %sc_vstart, %" << tag << "_j2 : i32\n"
          << "                      %" << tag << "_vi1 = spirv.IAdd %sc_vstart, %" << tag << "_j2b : i32\n"
          << "                      %" << tag << "_yp0 = spirv.AccessChain %b2_v4[%c0, %" << tag << "_vi0] : " << sbV4
          << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
          << "                      %" << tag << "_yp1 = spirv.AccessChain %b2_v4[%c0, %" << tag << "_vi1] : " << sbV4
          << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
          << "                      %" << tag << "_yv0 = spirv.Load \"StorageBuffer\" %" << tag << "_yp0 : " << v4Ty << "\n"
          << "                      %" << tag << "_yv1 = spirv.Load \"StorageBuffer\" %" << tag << "_yp1 : " << v4Ty << "\n";
      if (!sparse) {
        out << "                      %" << tag << "_dp0 = spirv.AccessChain %b1_v4[%c0, %" << tag << "_vi0] : " << sbV4
            << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
            << "                      %" << tag << "_dp1 = spirv.AccessChain %b1_v4[%c0, %" << tag << "_vi1] : " << sbV4
            << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
            << "                      %" << tag << "_dv0 = spirv.Load \"StorageBuffer\" %" << tag << "_dp0 : " << v4Ty << "\n"
            << "                      %" << tag << "_dv1 = spirv.Load \"StorageBuffer\" %" << tag << "_dp1 : " << v4Ty << "\n";
      }
      for (int q = 0; q < 2; ++q) {
        const std::string qs = std::to_string(q);
        if (sparse) {
          std::string ye[8], oe[8];
          emit_unpack_16b(tag + "uy2" + qs, "%" + tag + "_yv" + qs, ye);
          for (int k = 0; k < kE; ++k) {
            const std::string ks = std::to_string(k);
            oe[k] = "%" + tag + "_o2" + qs + "_" + ks;
            if (lg == 0) {
              out << "                      %" << tag << "_l2" << qs << "_" << ks << " = spirv.FMul " << ye[k] << ", %log2e_f : f32\n"
                  << "                      %" << tag << "_e2" << qs << "_" << ks << " = spirv.GL.Exp2 %" << tag << "_l2" << qs << "_" << ks << " : f32\n"
                  << "                      " << oe[k] << " = spirv.FMul %" << tag << "_e2" << qs << "_" << ks << ", %bs_nsumf : f32\n";
            } else {
              out << "                      " << oe[k] << " = spirv.FMul " << ye[k] << ", %bs_nsumf : f32\n";
            }
          }
          emit_store_16b(tag + "sv2" + qs, "%" + tag + "_vi" + qs, oe);
        } else {
          emit_apply_bwd_v4(tag + "dv2" + qs, "%" + tag + "_dv" + qs, "%" + tag + "_yv" + qs,
                            "%" + tag + "_vi" + qs, lg == 0, "%bs_sumf");
        }
      }
      out << "                      spirv.Branch ^" << tag << "_v2c\n"
          << "                    ^" << tag << "_v2c:\n"
          << "                      %" << tag << "_j2n = spirv.IAdd %" << tag << "_j2, %c256 : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %" << tag << "_j2n : i32\n"
          << "                      spirv.Branch ^" << tag << "_v2h\n"
          << "                    ^" << tag << "_v2e:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    %" << tag << "_j = spirv.Load \"Function\" %v_j : i32\n"
          << "                    %" << tag << "_lt = spirv.ULessThan %" << tag << "_j, %sc_vcnt : i32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %" << tag << "_lt, ^" << tag << "_vb, ^" << tag << "_ve\n"
          << "                    ^" << tag << "_vb:\n"
          << "                      %" << tag << "_vi = spirv.IAdd %sc_vstart, %" << tag << "_j : i32\n"
          << "                      %" << tag << "_yp = spirv.AccessChain %b2_v4[%c0, %" << tag << "_vi] : " << sbV4
          << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
          << "                      %" << tag << "_yv = spirv.Load \"StorageBuffer\" %" << tag << "_yp : " << v4Ty << "\n";
      if (sparse) {
        std::string ye[8], oe[8];
        emit_unpack_16b(tag + "uy", "%" + tag + "_yv", ye);
        for (int k = 0; k < kE; ++k) {
          const std::string ks = std::to_string(k);
          oe[k] = "%" + tag + "_o" + ks;
          if (lg == 0) {
            out << "                      %" << tag << "_l" << ks << " = spirv.FMul " << ye[k] << ", %log2e_f : f32\n"
                << "                      %" << tag << "_e" << ks << " = spirv.GL.Exp2 %" << tag << "_l" << ks << " : f32\n"
                << "                      " << oe[k] << " = spirv.FMul %" << tag << "_e" << ks << ", %bs_nsumf : f32\n";
          } else {
            out << "                      " << oe[k] << " = spirv.FMul " << ye[k] << ", %bs_nsumf : f32\n";
          }
        }
        emit_store_16b(tag + "sv", "%" + tag + "_vi", oe);
      } else {
        out << "                      %" << tag << "_dp = spirv.AccessChain %b1_v4[%c0, %" << tag << "_vi] : " << sbV4
            << ", i32, i32 -> !spirv.ptr<" << v4Ty << ", StorageBuffer>\n"
            << "                      %" << tag << "_dv = spirv.Load \"StorageBuffer\" %" << tag << "_dp : " << v4Ty << "\n";
        emit_apply_bwd_v4(tag + "dv", "%" + tag + "_dv", "%" + tag + "_yv", "%" + tag + "_vi",
                          lg == 0, "%bs_sumf");
      }
      out << "                      spirv.Branch ^" << tag << "_ve\n"
          << "                    ^" << tag << "_ve:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    spirv.Branch ^" << sp << "_lgsmd\n";
    }
    out << "                  ^" << sp << "_lgsmd:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
    if (sparse) {
      out << "                  spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %sp1_t0, ^sp1_fx, ^sp1_fxd\n"
          << "                  ^sp1_fx:\n"
          << "                    %sp1_yv = spirv.Load \"Function\" %v_ynz : f32\n"
          << "                    %sp1_yl = spirv.FMul %sp1_yv, %log2e_f : f32\n"
          << "                    %sp1_ye = spirv.GL.Exp2 %sp1_yl : f32\n"
          << "                    %sp1_ys = spirv.Select %is_log, %sp1_ye, %sp1_yv : i1, f32\n"
          << "                    %sp1_pr = spirv.FMul %sp1_ys, %bs_sumf : f32\n"
          << "                    %sp1_fxv = spirv.FSub %bs_nzvf, %sp1_pr : f32\n";
      emit_store_s("sp1fx", "%b0", "%bs_nzi", "%sp1_fxv");
      out << "                    spirv.Branch ^sp1_fxd\n"
          << "                  ^sp1_fxd:\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n";
    }
    out << "                  spirv.Branch ^bs2_nzd\n";
  }
  out << "                ^bs2_nzd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^bs2_done\n"
      << "              ^bs2_done:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_p_done\n"
      << "            ^wg_p_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^wg_done\n"
      << "          ^wg_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ns_done\n"
      << "        ^ns_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_done\n"
      << "      ^top_done:\n"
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
      << "@__builtin_var_SubgroupSize__, @shX, @shRed, @shNz";
  for (std::size_t i = 0U; i < 3U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_v4";
    if (is_16bit) out << ", @arg" << i << "_spv";
  }
  out << ", @arg3, @arg4, @arg5\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// NEW KERNEL #214: `metaflux_general_topk_lds`
//   13 params = 4 SSBO (arg0..1 W, arg2..3 R) + 9 PushConstant (36 B),
//   8,192 B LDS (`@shKey[1024 x i32]` + `@shIdx[1024 x i32]`),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64,
//   Wave32 + Wave64 portable.
//   Retires monolithic `general-topk` across f32/bf16/f16/i32/i64, largest/smallest,
//   sorted/unsorted, exact PyTorch tie-breaking (smaller original idx wins) & NaN
//   ordering (NaN > +Inf), in-LDS bitonic sort (N<=1024 / 512 for i64), 4-bit
//   ballot threshold-filtered 512-elem streaming + peeling, and 2-stage multi-WG!
// =============================================================================
std::string build_b216_topk_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgArr = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";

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
      << "  spirv.GlobalVariable @shKey : " << wgArr << "\n"
      << "  spirv.GlobalVariable @shIdx : " << wgArr << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_v2i bind(0, 3) {non_writable} : " << b216::kSbV2I32 << "\n";
  for (std::size_t i = 4U; i < 13U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sz = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_st = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_koff = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lu = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ll = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_li = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tu = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ti = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ldu = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ldl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ldi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e0u = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e1u = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e2u = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e3u = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e0i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e1i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e2i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e3i = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_absm = spirv.Constant 2147483647 : i32\n"
      << "    %c_expm = spirv.Constant 2139095040 : i32\n"
      << "    %c_qnan = spirv.Constant 2143289344 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_f16nan = spirv.Constant 32256 : i16\n"
      << "    %c_flag_l = spirv.Constant 8 : i32\n"
      << "    %c_flag_i32 = spirv.Constant 32 : i32\n"
      << "    %c_flag_vec = spirv.Constant 256 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shKey = spirv.mlir.addressof @shKey : " << wgArr << "\n"
      << "    %shIdx = spirv.mlir.addressof @shIdx : " << wgArr << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %widx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %widy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b3_v2i = spirv.mlir.addressof @arg3_v2i : " << b216::kSbV2I32 << "\n";
  const char* const pnames[9] = {"rows", "N_in", "K_in", "flags", "inner_in",
                                 "s_ost_in", "d_ost_in", "tile_elems", "num_tiles"};
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 4U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %fl_l = spirv.BitwiseAnd %flags, %c_flag_l : i32\n"
      << "    %largest = spirv.INotEqual %fl_l, %c0 : i32\n"
      << "    %fl_i32 = spirv.BitwiseAnd %flags, %c_flag_i32 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %fl_i32, %c0 : i32\n"
      << "    %sub_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %sub_m = spirv.BitwiseAnd %sub_s, %c3 : i32\n"
      << "    %fl_v = spirv.BitwiseAnd %flags, %c_flag_vec : i32\n"
      << "    %vec_ok = spirv.INotEqual %fl_v, %c0 : i32\n"
      << "    %is_sub1 = spirv.IEqual %sub_m, %c1 : i32\n"
      << "    %is_sub2 = spirv.IEqual %sub_m, %c2 : i32\n"
      << "    %is_i64 = spirv.IEqual %dt, %c4 : i32\n"
      << "    %in_z = spirv.IEqual %inner_in, %c0 : i32\n"
      << "    %inner = spirv.Select %in_z, %c1, %inner_in : i1, i32\n"
      << "    %in_is1 = spirv.IEqual %inner, %c1 : i32\n"
      << "    %row = spirv.Select %is_sub1, %widy, %widx : i1, i32\n"
      << "    %tile = spirv.Select %is_sub1, %widx, %c0 : i1, i32\n"
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %nt_ok = spirv.ULessThan %tile, %num_tiles : i32\n"
      << "    %t_ok = spirv.Select %is_sub1, %nt_ok, %row_ok : i1, i1\n"
      << "    %k_nz = spirv.INotEqual %K_in, %c0 : i32\n"
      << "    %go0 = spirv.LogicalAnd %row_ok, %t_ok : i1\n"
      << "    %go_ok = spirv.LogicalAnd %go0, %k_nz : i1\n"
      << "    %u_pad = spirv.Select %largest, %c0, %cm1 : i1, i32\n";

  // Helper: convert raw f32 i32 bits -> unsigned sortable key (NaN->0xFFFFFFFF, -0.0==+0.0->0x80000000)
  auto emit_f32bits_to_ukey = [&](const std::string& t, const std::string& raw_i32,
                                  const std::string& out_u) {
    out << "            %fa_" << t << " = spirv.BitwiseAnd " << raw_i32 << ", %c_absm : i32\n"
        << "            %fnan_" << t << " = spirv.UGreaterThan %fa_" << t << ", %c_expm : i32\n"
        << "            %fz_" << t << " = spirv.IEqual %fa_" << t << ", %c0 : i32\n"
        << "            %fc_" << t << " = spirv.Select %fz_" << t << ", %c0, " << raw_i32
        << " : i1, i32\n"
        << "            %fneg_" << t << " = spirv.SLessThan %fc_" << t << ", %c0 : i32\n"
        << "            %fnot_" << t << " = spirv.BitwiseXor %fc_" << t << ", %cm1 : i32\n"
        << "            %fxor_" << t << " = spirv.BitwiseXor %fc_" << t << ", %c_sign : i32\n"
        << "            %ford_" << t << " = spirv.Select %fneg_" << t << ", %fnot_" << t
        << ", %fxor_" << t << " : i1, i32\n"
        << "            " << out_u << " = spirv.Select %fnan_" << t << ", %cm1, %ford_" << t
        << " : i1, i32\n";
  };

  // Helper: invert unsigned sortable key -> raw f32 bits (for dt=0/1/2 output in sub2)
  auto emit_ukey_to_f32bits = [&](const std::string& t, const std::string& u_key,
                                  const std::string& out_bits) {
    out << "            %inan_" << t << " = spirv.IEqual " << u_key << ", %cm1 : i32\n"
        << "            %ipos_" << t << " = spirv.SLessThan " << u_key << ", %c0 : i32\n"
        << "            %ixor_" << t << " = spirv.BitwiseXor " << u_key << ", %c_sign : i32\n"
        << "            %inot_" << t << " = spirv.BitwiseXor " << u_key << ", %cm1 : i32\n"
        << "            %ival_" << t << " = spirv.Select %ipos_" << t << ", %ixor_" << t
        << ", %inot_" << t << " : i1, i32\n"
        << "            " << out_bits << " = spirv.Select %inan_" << t << ", %c_qnan, %ival_" << t
        << " : i1, i32\n";
  };

  // Helper: compare 32-bit (uA, iA) better than (uB, iB) for %largest (exact tie-break: smaller idx wins!)
  auto emit_better32 = [&](const std::string& t, const std::string& uA, const std::string& iA,
                           const std::string& uB, const std::string& iB,
                           const std::string& out_b) {
    out << "            %bgt_" << t << " = spirv.UGreaterThan " << uA << ", " << uB << " : i32\n"
        << "            %blt_" << t << " = spirv.ULessThan " << uA << ", " << uB << " : i32\n"
        << "            %bpri_" << t << " = spirv.Select %largest, %bgt_" << t << ", %blt_" << t
        << " : i1, i1\n"
        << "            %beq_" << t << " = spirv.IEqual " << uA << ", " << uB << " : i32\n"
        << "            %bilt_" << t << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
        << "            %btie_" << t << " = spirv.LogicalAnd %beq_" << t << ", %bilt_" << t << " : i1\n"
        << "            " << out_b << " = spirv.LogicalOr %bpri_" << t << ", %btie_" << t << " : i1\n";
  };

  // Helper: compare 64-bit (hiA, loA, iA) better than (hiB, loB, iB)
  auto emit_better64 = [&](const std::string& t, const std::string& hA, const std::string& lA,
                           const std::string& iA, const std::string& hB, const std::string& lB,
                           const std::string& iB, const std::string& out_b) {
    out << "            %hgt_" << t << " = spirv.UGreaterThan " << hA << ", " << hB << " : i32\n"
        << "            %hlt_" << t << " = spirv.ULessThan " << hA << ", " << hB << " : i32\n"
        << "            %heq_" << t << " = spirv.IEqual " << hA << ", " << hB << " : i32\n"
        << "            %lgt_" << t << " = spirv.UGreaterThan " << lA << ", " << lB << " : i32\n"
        << "            %llt_" << t << " = spirv.ULessThan " << lA << ", " << lB << " : i32\n"
        << "            %leq_" << t << " = spirv.IEqual " << lA << ", " << lB << " : i32\n"
        << "            %gt64_1_" << t << " = spirv.LogicalAnd %heq_" << t << ", %lgt_" << t << " : i1\n"
        << "            %gt64_" << t << " = spirv.LogicalOr %hgt_" << t << ", %gt64_1_" << t << " : i1\n"
        << "            %lt64_1_" << t << " = spirv.LogicalAnd %heq_" << t << ", %llt_" << t << " : i1\n"
        << "            %lt64_" << t << " = spirv.LogicalOr %hlt_" << t << ", %lt64_1_" << t << " : i1\n"
        << "            %eq64_" << t << " = spirv.LogicalAnd %heq_" << t << ", %leq_" << t << " : i1\n"
        << "            %pri64_" << t << " = spirv.Select %largest, %gt64_" << t << ", %lt64_" << t << " : i1, i1\n"
        << "            %ilt64_" << t << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
        << "            %tie64_" << t << " = spirv.LogicalAnd %eq64_" << t << ", %ilt64_" << t << " : i1\n"
        << "            " << out_b << " = spirv.LogicalOr %pri64_" << t << ", %tie64_" << t << " : i1\n";
  };

  // Helper: load one 32-bit sortable key + original index at position `pos` (0..eff_N-1) into %v_ldu, %v_ldi
  auto emit_load_elem32 = [&](const std::string& t, const std::string& pos_ssa) {
    out << "            %le_ok_" << t << " = spirv.ULessThan " << pos_ssa << ", %eff_N : i32\n"
        << "            spirv.Store \"Function\" %v_ldu, %u_pad : i32\n"
        << "            spirv.Store \"Function\" %v_ldi, %cm1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %le_ok_" << t << ", ^leg_" << t << ", ^lee_" << t << "\n"
        << "            ^leg_" << t << ":\n"
        << "              %le_stp_" << t << " = spirv.IMul " << pos_ssa << ", %src_step : i32\n"
        << "              %le_gi_" << t << " = spirv.IAdd %src_base, %le_stp_" << t << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_sub2, ^les2_" << t << ", ^les01_" << t << "\n"
        << "              ^les2_" << t << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %idx_i32, ^li32_" << t << ", ^li64_" << t << "\n"
        << "                ^li32_" << t << ":\n"
        << "                  %lp32_" << t << " = spirv.AccessChain %b3_i32[%c0, %le_gi_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ldi, %lv32_" << t << " : i32\n"
        << "                  spirv.Branch ^lid_" << t << "\n"
        << "                ^li64_" << t << ":\n"
        << "                  %lp64_" << t << " = spirv.AccessChain %b3_v2i[%c0, %le_gi_" << t << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %lv64_" << t << " = spirv.Load \"StorageBuffer\" %lp64_" << t << " : vector<2xi32>\n"
        << "                  %lvlo_" << t << " = spirv.CompositeExtract %lv64_" << t << "[0 : i32] : vector<2xi32>\n"
        << "                  spirv.Store \"Function\" %v_ldi, %lvlo_" << t << " : i32\n"
        << "                  spirv.Branch ^lid_" << t << "\n"
        << "                ^lid_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^lesd_" << t << "\n"
        << "              ^les01_" << t << ":\n"
        << "                %loi_" << t << " = spirv.IAdd %orig_base, " << pos_ssa << " : i32\n"
        << "                spirv.Store \"Function\" %v_ldi, %loi_" << t << " : i32\n"
        << "                spirv.Branch ^lesd_" << t << "\n"
        << "              ^lesd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %le_oi_" << t << " = spirv.Load \"Function\" %v_ldi : i32\n"
        << "              %le_val_" << t << " = spirv.INotEqual %le_oi_" << t << ", %cm1 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %le_val_" << t << ", ^lev_" << t << ", ^leve_" << t << "\n"
        << "              ^lev_" << t << ":\n"
        << "                %is_d3_" << t << " = spirv.IEqual %dt, %c3 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %is_d3_" << t << ", ^ld3_" << t << ", ^ldf_" << t << "\n"
        << "                ^ld3_" << t << ":\n"
        << "                  %p3_" << t << " = spirv.AccessChain %b2_i32[%c0, %le_gi_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %v3_" << t << " = spirv.Load \"StorageBuffer\" %p3_" << t << " : i32\n"
        << "                  %u3_" << t << " = spirv.BitwiseXor %v3_" << t << ", %c_sign : i32\n"
        << "                  spirv.Store \"Function\" %v_ldu, %u3_" << t << " : i32\n"
        << "                  spirv.Branch ^ldd_" << t << "\n"
        << "                ^ldf_" << t << ":\n"
        << "                  %is_d0_" << t << " = spirv.IEqual %dt, %c0 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %is_d0_" << t << ", ^ld0_" << t << ", ^ld12_" << t << "\n"
        << "                  ^ld0_" << t << ":\n"
        << "                    %p0_" << t << " = spirv.AccessChain %b2_i32[%c0, %le_gi_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                    %r0_" << t << " = spirv.Load \"StorageBuffer\" %p0_" << t << " : i32\n";
    emit_f32bits_to_ukey(t + "_f0", "%r0_" + t, "%u0_" + t);
    out << "                    spirv.Store \"Function\" %v_ldu, %u0_" << t << " : i32\n"
        << "                    spirv.Branch ^ldfd_" << t << "\n"
        << "                  ^ld12_" << t << ":\n"
        << "                    %p16_" << t << " = spirv.AccessChain %b2_i16[%c0, %le_gi_" << t << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                    %h16_" << t << " = spirv.Load \"StorageBuffer\" %p16_" << t << " : i16\n"
        << "                    %is_d1_" << t << " = spirv.IEqual %dt, %c1 : i32\n"
        << "                    %bf_u_" << t << " = spirv.UConvert %h16_" << t << " : i16 to i32\n"
        << "                    %bf_b_" << t << " = spirv.ShiftLeftLogical %bf_u_" << t << ", %c16 : i32, i32\n"
        << "                    %fh_h_" << t << " = spirv.Bitcast %h16_" << t << " : i16 to f16\n"
        << "                    %fh_f_" << t << " = spirv.FConvert %fh_h_" << t << " : f16 to f32\n"
        << "                    %fh_b_" << t << " = spirv.Bitcast %fh_f_" << t << " : f32 to i32\n"
        << "                    %r16_" << t << " = spirv.Select %is_d1_" << t << ", %bf_b_" << t << ", %fh_b_" << t << " : i1, i32\n";
    emit_f32bits_to_ukey(t + "_f16", "%r16_" + t, "%u16_" + t);
    out << "                    spirv.Store \"Function\" %v_ldu, %u16_" << t << " : i32\n"
        << "                    spirv.Branch ^ldfd_" << t << "\n"
        << "                  ^ldfd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^ldd_" << t << "\n"
        << "                ^ldd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^leve_" << t << "\n"
        << "              ^leve_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^lee_" << t << "\n"
        << "            ^lee_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: write one 32-bit-key winner (u_val, o_idx) to dst slot `out_k`
  auto emit_store_winner32 = [&](const std::string& t, const std::string& out_k,
                                 const std::string& u_val, const std::string& o_idx) {
    out << "            %sw_o_" << t << " = spirv.IMul " << out_k << ", %dst_step : i32\n"
        << "            %sw_di_" << t << " = spirv.IAdd %dst_base, %sw_o_" << t << " : i32\n"
        // Write index (i32 or i64 pair; if o_idx == -1, i64 writes (-1, -1))
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %idx_i32, ^swi32_" << t << ", ^swi64_" << t << "\n"
        << "            ^swi32_" << t << ":\n"
        << "              %swp32_" << t << " = spirv.AccessChain %b1_i32[%c0, %sw_di_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %swp32_" << t << ", " << o_idx << " : i32\n"
        << "              spirv.Branch ^swid_" << t << "\n"
        << "            ^swi64_" << t << ":\n"
        << "              %sw_m1_" << t << " = spirv.IEqual " << o_idx << ", %cm1 : i32\n"
        << "              %sw_hi_" << t << " = spirv.Select %sw_m1_" << t << ", %cm1, %c0 : i1, i32\n"
        << "              %sw_v2_" << t << " = spirv.CompositeConstruct " << o_idx << ", %sw_hi_" << t << " : (i32, i32) -> vector<2xi32>\n"
        << "              %swp64_" << t << " = spirv.AccessChain %b1_v2i[%c0, %sw_di_" << t << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %swp64_" << t << ", %sw_v2_" << t << " : vector<2xi32>\n"
        << "              spirv.Branch ^swid_" << t << "\n"
        << "            ^swid_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        // Write value: sub0/1 copies exact raw bits from src[orig_idx] when o_idx != -1; sub2 decodes u_val!
        << "            %sw_ok_" << t << " = spirv.INotEqual " << o_idx << ", %cm1 : i32\n"
        << "            %sw_not2_" << t << " = spirv.LogicalNot %is_sub2 : i1\n"
        << "            %sw_direct_" << t << " = spirv.LogicalAnd %sw_not2_" << t << ", %sw_ok_" << t << " : i1\n"
        << "            %sw_d3_" << t << " = spirv.IEqual %dt, %c3 : i32\n"
        << "            %sw_d0_" << t << " = spirv.IEqual %dt, %c0 : i32\n"
        << "            %sw_d32_" << t << " = spirv.LogicalOr %sw_d0_" << t << ", %sw_d3_" << t << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %sw_d32_" << t << ", ^swv32_" << t << ", ^swv16_" << t << "\n"
        << "            ^swv32_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sw_direct_" << t << ", ^swr32_" << t << ", ^swu32_" << t << "\n"
        << "              ^swr32_" << t << ":\n"
        << "                %sw_lp_" << t << " = spirv.ISub " << o_idx << ", %orig_base : i32\n"
        << "                %sw_ls_" << t << " = spirv.IMul %sw_lp_" << t << ", %src_step : i32\n"
        << "                %sw_sg_" << t << " = spirv.IAdd %src_base, %sw_ls_" << t << " : i32\n"
        << "                %sw_sp_" << t << " = spirv.AccessChain %b2_i32[%c0, %sw_sg_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %sw_rv_" << t << " = spirv.Load \"StorageBuffer\" %sw_sp_" << t << " : i32\n"
        << "                %sw_dp1_" << t << " = spirv.AccessChain %b0_i32[%c0, %sw_di_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sw_dp1_" << t << ", %sw_rv_" << t << " : i32\n"
        << "                spirv.Branch ^sw32d_" << t << "\n"
        << "              ^swu32_" << t << ":\n";
    emit_ukey_to_f32bits(t + "_dec", u_val, "%sw_fb_" + t);
    out << "                %sw_ib_" << t << " = spirv.BitwiseXor " << u_val << ", %c_sign : i32\n"
        << "                %sw_out32_" << t << " = spirv.Select %sw_d3_" << t << ", %sw_ib_" << t << ", %sw_fb_" << t << " : i1, i32\n"
        << "                %sw_dp2_" << t << " = spirv.AccessChain %b0_i32[%c0, %sw_di_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sw_dp2_" << t << ", %sw_out32_" << t << " : i32\n"
        << "                spirv.Branch ^sw32d_" << t << "\n"
        << "              ^sw32d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^swvd_" << t << "\n"
        << "            ^swv16_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sw_direct_" << t << ", ^swr16_" << t << ", ^swu16_" << t << "\n"
        << "              ^swr16_" << t << ":\n"
        << "                %sw_lp16_" << t << " = spirv.ISub " << o_idx << ", %orig_base : i32\n"
        << "                %sw_ls16_" << t << " = spirv.IMul %sw_lp16_" << t << ", %src_step : i32\n"
        << "                %sw_sg16_" << t << " = spirv.IAdd %src_base, %sw_ls16_" << t << " : i32\n"
        << "                %sw_sp16_" << t << " = spirv.AccessChain %b2_i16[%c0, %sw_sg16_" << t << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %sw_rv16_" << t << " = spirv.Load \"StorageBuffer\" %sw_sp16_" << t << " : i16\n"
        << "                %sw_dp16a_" << t << " = spirv.AccessChain %b0_i16[%c0, %sw_di_" << t << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sw_dp16a_" << t << ", %sw_rv16_" << t << " : i16\n"
        << "                spirv.Branch ^sw16d_" << t << "\n"
        << "              ^swu16_" << t << ":\n";
    emit_ukey_to_f32bits(t + "_dec16", u_val, "%sw_fb16_" + t);
    out << "                %sw_bf16s_" << t << " = spirv.ShiftRightLogical %sw_fb16_" << t << ", %c16 : i32, i32\n"
        << "                %sw_bf16_" << t << " = spirv.UConvert %sw_bf16s_" << t << " : i32 to i16\n"
        << "                %sw_f32_" << t << " = spirv.Bitcast %sw_fb16_" << t << " : i32 to f32\n"
        << "                %sw_f16h_" << t << " = spirv.FConvert %sw_f32_" << t << " : f32 to f16\n"
        << "                %sw_f16_" << t << " = spirv.Bitcast %sw_f16h_" << t << " : f16 to i16\n"
        << "                %sw_d1_" << t << " = spirv.IEqual %dt, %c1 : i32\n"
        << "                %sw_o16_" << t << " = spirv.Select %sw_d1_" << t << ", %sw_bf16_" << t << ", %sw_f16_" << t << " : i1, i16\n"
        << "                %sw_dp16b_" << t << " = spirv.AccessChain %b0_i16[%c0, %sw_di_" << t << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %sw_dp16b_" << t << ", %sw_o16_" << t << " : i16\n"
        << "                spirv.Branch ^sw16d_" << t << "\n"
        << "              ^sw16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^swvd_" << t << "\n"
        << "            ^swvd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: 32-bit-key bitonic sort of shKey[base..base+M-1], shIdx[base..base+M-1]
  // dir_invert == false -> best-first; dir_invert == true -> worst-first
  auto emit_bitonic32 = [&](const std::string& t, const std::string& base_c,
                            const std::string& M_ssa, bool dir_invert) {
    out << "            %bm_half_" << t << " = spirv.ShiftRightLogical " << M_ssa << ", %c1 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_sz, %c2 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^bsz_h_" << t << "\n"
        << "            ^bsz_h_" << t << ":\n"
        << "              %bsz_" << t << " = spirv.Load \"Function\" %v_sz : i32\n"
        << "              %bsz_le_" << t << " = spirv.ULessThanEqual %bsz_" << t << ", " << M_ssa << " : i32\n"
        << "              spirv.BranchConditional %bsz_le_" << t << ", ^bsz_b_" << t << ", ^bsz_e_" << t << "\n"
        << "            ^bsz_b_" << t << ":\n"
        << "              %bst0_" << t << " = spirv.ShiftRightLogical %bsz_" << t << ", %c1 : i32, i32\n"
        << "              spirv.Store \"Function\" %v_st, %bst0_" << t << " : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^bst_h_" << t << "\n"
        << "              ^bst_h_" << t << ":\n"
        << "                %bst_" << t << " = spirv.Load \"Function\" %v_st : i32\n"
        << "                %bst_nz_" << t << " = spirv.INotEqual %bst_" << t << ", %c0 : i32\n"
        << "                spirv.BranchConditional %bst_nz_" << t << ", ^bst_b_" << t << ", ^bst_e_" << t << "\n"
        << "              ^bst_b_" << t << ":\n"
        << "                %bst_m1_" << t << " = spirv.ISub %bst_" << t << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^bp_h_" << t << "\n"
        << "                ^bp_h_" << t << ":\n"
        << "                  %bp_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %bp_lt_" << t << " = spirv.ULessThan %bp_" << t << ", %bm_half_" << t << " : i32\n"
        << "                  spirv.BranchConditional %bp_lt_" << t << ", ^bp_b_" << t << ", ^bp_e_" << t << "\n"
        << "                ^bp_b_" << t << ":\n"
        << "                  %blo_" << t << " = spirv.BitwiseAnd %bp_" << t << ", %bst_m1_" << t << " : i32\n"
        << "                  %bhi_" << t << " = spirv.ISub %bp_" << t << ", %blo_" << t << " : i32\n"
        << "                  %bhi2_" << t << " = spirv.ShiftLeftLogical %bhi_" << t << ", %c1 : i32, i32\n"
        << "                  %bi_" << t << " = spirv.BitwiseOr %bhi2_" << t << ", %blo_" << t << " : i32\n"
        << "                  %bj_" << t << " = spirv.IAdd %bi_" << t << ", %bst_" << t << " : i32\n"
        << "                  %ba_" << t << " = spirv.IAdd " << base_c << ", %bi_" << t << " : i32\n"
        << "                  %bb_" << t << " = spirv.IAdd " << base_c << ", %bj_" << t << " : i32\n"
        << "                  %pka_" << t << " = spirv.AccessChain %shKey[%ba_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                  %pkb_" << t << " = spirv.AccessChain %shKey[%bb_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                  %pia_" << t << " = spirv.AccessChain %shIdx[%ba_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                  %pib_" << t << " = spirv.AccessChain %shIdx[%bb_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "                  %ka_" << t << " = spirv.Load \"Workgroup\" %pka_" << t << " : i32\n"
        << "                  %kb_" << t << " = spirv.Load \"Workgroup\" %pkb_" << t << " : i32\n"
        << "                  %ia_" << t << " = spirv.Load \"Workgroup\" %pia_" << t << " : i32\n"
        << "                  %ib_" << t << " = spirv.Load \"Workgroup\" %pib_" << t << " : i32\n"
        << "                  %bdir_m_" << t << " = spirv.BitwiseAnd %bi_" << t << ", %bsz_" << t << " : i32\n"
        << "                  %bdir_" << t << " = spirv." << (dir_invert ? "INotEqual" : "IEqual")
        << " %bdir_m_" << t << ", %c0 : i32\n";
    emit_better32(t + "_ba", "%kb_" + t, "%ib_" + t, "%ka_" + t, "%ia_" + t, "%bbet_" + t);
    out << "                  %bnot_" << t << " = spirv.LogicalNot %bbet_" << t << " : i1\n"
        << "                  %bsw_" << t << " = spirv.Select %bdir_" << t << ", %bbet_" << t << ", %bnot_" << t << " : i1, i1\n"
        << "                  %nka_" << t << " = spirv.Select %bsw_" << t << ", %kb_" << t << ", %ka_" << t << " : i1, i32\n"
        << "                  %nkb_" << t << " = spirv.Select %bsw_" << t << ", %ka_" << t << ", %kb_" << t << " : i1, i32\n"
        << "                  %nia_" << t << " = spirv.Select %bsw_" << t << ", %ib_" << t << ", %ia_" << t << " : i1, i32\n"
        << "                  %nib_" << t << " = spirv.Select %bsw_" << t << ", %ia_" << t << ", %ib_" << t << " : i1, i32\n"
        << "                  spirv.Store \"Workgroup\" %pka_" << t << ", %nka_" << t << " : i32\n"
        << "                  spirv.Store \"Workgroup\" %pkb_" << t << ", %nkb_" << t << " : i32\n"
        << "                  spirv.Store \"Workgroup\" %pia_" << t << ", %nia_" << t << " : i32\n"
        << "                  spirv.Store \"Workgroup\" %pib_" << t << ", %nib_" << t << " : i32\n"
        << "                  spirv.Branch ^bp_c_" << t << "\n"
        << "                ^bp_c_" << t << ":\n"
        << "                  %bpn_" << t << " = spirv.IAdd %bp_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %bpn_" << t << " : i32\n"
        << "                  spirv.Branch ^bp_h_" << t << "\n"
        << "                ^bp_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "                spirv.Branch ^bst_c_" << t << "\n"
        << "              ^bst_c_" << t << ":\n"
        << "                %bstn_" << t << " = spirv.ShiftRightLogical %bst_" << t << ", %c1 : i32, i32\n"
        << "                spirv.Store \"Function\" %v_st, %bstn_" << t << " : i32\n"
        << "                spirv.Branch ^bst_h_" << t << "\n"
        << "              ^bst_e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bsz_c_" << t << "\n"
        << "            ^bsz_c_" << t << ":\n"
        << "              %bszn_" << t << " = spirv.ShiftLeftLogical %bsz_" << t << ", %c1 : i32, i32\n"
        << "              spirv.Store \"Function\" %v_sz, %bszn_" << t << " : i32\n"
        << "              spirv.Branch ^bsz_h_" << t << "\n"
        << "            ^bsz_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: 256-entry bitonic merge (shKey[0..127] best-first, shKey[128..255] worst-first -> shKey[0..127] best-first!)
  auto emit_bitonic_merge256_32 = [&](const std::string& t) {
    out << "            spirv.Store \"Function\" %v_st, %c128 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^bm_h_" << t << "\n"
        << "            ^bm_h_" << t << ":\n"
        << "              %bmst_" << t << " = spirv.Load \"Function\" %v_st : i32\n"
        << "              %bmnz_" << t << " = spirv.INotEqual %bmst_" << t << ", %c0 : i32\n"
        << "              spirv.BranchConditional %bmnz_" << t << ", ^bm_b_" << t << ", ^bm_e_" << t << "\n"
        << "            ^bm_b_" << t << ":\n"
        << "              %bmm1_" << t << " = spirv.ISub %bmst_" << t << ", %c1 : i32\n"
        << "              %bmlo_" << t << " = spirv.BitwiseAnd %tid, %bmm1_" << t << " : i32\n"
        << "              %bmhi_" << t << " = spirv.ISub %tid, %bmlo_" << t << " : i32\n"
        << "              %bmhi2_" << t << " = spirv.ShiftLeftLogical %bmhi_" << t << ", %c1 : i32, i32\n"
        << "              %bmi_" << t << " = spirv.BitwiseOr %bmhi2_" << t << ", %bmlo_" << t << " : i32\n"
        << "              %bmj_" << t << " = spirv.IAdd %bmi_" << t << ", %bmst_" << t << " : i32\n"
        << "              %pka_" << t << " = spirv.AccessChain %shKey[%bmi_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %pkb_" << t << " = spirv.AccessChain %shKey[%bmj_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %pia_" << t << " = spirv.AccessChain %shIdx[%bmi_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %pib_" << t << " = spirv.AccessChain %shIdx[%bmj_" << t << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %ka_" << t << " = spirv.Load \"Workgroup\" %pka_" << t << " : i32\n"
        << "              %kb_" << t << " = spirv.Load \"Workgroup\" %pkb_" << t << " : i32\n"
        << "              %ia_" << t << " = spirv.Load \"Workgroup\" %pia_" << t << " : i32\n"
        << "              %ib_" << t << " = spirv.Load \"Workgroup\" %pib_" << t << " : i32\n";
    emit_better32(t + "_cmp", "%kb_" + t, "%ib_" + t, "%ka_" + t, "%ia_" + t, "%bsw_" + t);
    out << "              %nka_" << t << " = spirv.Select %bsw_" << t << ", %kb_" << t << ", %ka_" << t << " : i1, i32\n"
        << "              %nkb_" << t << " = spirv.Select %bsw_" << t << ", %ka_" << t << ", %kb_" << t << " : i1, i32\n"
        << "              %nia_" << t << " = spirv.Select %bsw_" << t << ", %ib_" << t << ", %ia_" << t << " : i1, i32\n"
        << "              %nib_" << t << " = spirv.Select %bsw_" << t << ", %ia_" << t << ", %ib_" << t << " : i1, i32\n"
        << "              spirv.Store \"Workgroup\" %pka_" << t << ", %nka_" << t << " : i32\n"
        << "              spirv.Store \"Workgroup\" %pkb_" << t << ", %nkb_" << t << " : i32\n"
        << "              spirv.Store \"Workgroup\" %pia_" << t << ", %nia_" << t << " : i32\n"
        << "              spirv.Store \"Workgroup\" %pib_" << t << ", %nib_" << t << " : i32\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "              spirv.Branch ^bm_c_" << t << "\n"
        << "            ^bm_c_" << t << ":\n"
        << "              %bmstn_" << t << " = spirv.ShiftRightLogical %bmst_" << t << ", %c1 : i32, i32\n"
        << "              spirv.Store \"Function\" %v_st, %bmstn_" << t << " : i32\n"
        << "              spirv.Branch ^bm_h_" << t << "\n"
        << "            ^bm_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Compute row geometry
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_is1, ^ri_1, ^ri_n\n"
      << "      ^ri_1:\n"
      << "        spirv.Store \"Function\" %v_q, %row : i32\n"
      << "        spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "        spirv.Branch ^ri_d\n"
      << "      ^ri_n:\n";
  b216::emit_divmod_fast(out, "rowi", "%row", "%inner", "%ri_o", "%ri_i");
  out << "        spirv.Store \"Function\" %v_q, %ri_o : i32\n"
      << "        spirv.Store \"Function\" %v_r, %ri_i : i32\n"
      << "        spirv.Branch ^ri_d\n"
      << "      ^ri_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %outer_i = spirv.Load \"Function\" %v_q : i32\n"
      << "      %in_i = spirv.Load \"Function\" %v_r : i32\n"
      << "      %def_sost = spirv.IMul %N_in, %inner : i32\n"
      << "      %sost_z = spirv.IEqual %s_ost_in, %c0 : i32\n"
      << "      %sost = spirv.Select %sost_z, %def_sost, %s_ost_in : i1, i32\n"
      << "      %def_dost = spirv.IMul %K_in, %inner : i32\n"
      << "      %dost_z = spirv.IEqual %d_ost_in, %c0 : i32\n"
      << "      %dost = spirv.Select %dost_z, %def_dost, %d_ost_in : i1, i32\n"
      // Tile geometry for sub1
      << "      %t_start = spirv.IMul %tile, %tile_elems : i32\n"
      << "      %t_valid = spirv.ULessThan %t_start, %N_in : i32\n"
      << "      %t_rem = spirv.ISub %N_in, %t_start : i32\n"
      << "      %t_len_lt = spirv.ULessThan %t_rem, %tile_elems : i32\n"
      << "      %t_len0 = spirv.Select %t_len_lt, %t_rem, %tile_elems : i1, i32\n"
      << "      %t_len = spirv.Select %t_valid, %t_len0, %c0 : i1, i32\n"
      << "      %eff_N = spirv.Select %is_sub1, %t_len, %N_in : i1, i32\n"
      << "      %orig_base = spirv.Select %is_sub1, %t_start, %c0 : i1, i32\n"
      << "      %sb01_o = spirv.IMul %outer_i, %sost : i32\n"
      << "      %sb01_t = spirv.IMul %orig_base, %inner : i32\n"
      << "      %sb01_a = spirv.IAdd %sb01_o, %sb01_t : i32\n"
      << "      %sb01 = spirv.IAdd %sb01_a, %in_i : i32\n"
      << "      %sb2 = spirv.IMul %row, %N_in : i32\n"
      << "      %src_base = spirv.Select %is_sub2, %sb2, %sb01 : i1, i32\n"
      << "      %src_step = spirv.Select %is_sub2, %c1, %inner : i1, i32\n"
      << "      %db02_o = spirv.IMul %outer_i, %dost : i32\n"
      << "      %db02 = spirv.IAdd %db02_o, %in_i : i32\n"
      << "      %db1_r = spirv.IMul %row, %num_tiles : i32\n"
      << "      %db1_rt = spirv.IAdd %db1_r, %tile : i32\n"
      << "      %db1 = spirv.IMul %db1_rt, %K_in : i32\n"
      << "      %dst_base = spirv.Select %is_sub1, %db1, %db02 : i1, i32\n"
      << "      %dst_step = spirv.Select %is_sub1, %c1, %inner : i1, i32\n"
      // Dispatch 32-bit key vs 64-bit i64 key
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_i64, ^path_i64, ^path_32\n"
      // =========================================================================
      // 32-BIT KEY PATHS (f32 / bf16 / f16 / i32)
      // =========================================================================
      << "      ^path_32:\n"
      << "        %p32_lds = spirv.ULessThanEqual %eff_N, %c1024 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %p32_lds, ^p32_inlds, ^p32_stream\n"
      // Fast Path 1: eff_N <= 1024 -> In-LDS Cooperative Bitonic Sort!
      << "        ^p32_inlds:\n"
      << "          %n_is0 = spirv.IEqual %eff_N, %c0 : i32\n"
      << "          %n_m1 = spirv.ISub %eff_N, %c1 : i32\n"
      << "          %n_le1 = spirv.ULessThanEqual %eff_N, %c1 : i32\n"
      << "          %n_msb = spirv.GL.FindUMsb %n_m1 : i32\n"
      << "          %n_sh = spirv.IAdd %n_msb, %c1 : i32\n"
      << "          %m_p2 = spirv.ShiftLeftLogical %c1, %n_sh : i32, i32\n"
      << "          %M_lds = spirv.Select %n_le1, %c1, %m_p2 : i1, i32\n"
      // Load 0..M_lds-1 into @shKey / @shIdx
      << "          spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^ld32_h\n"
      << "          ^ld32_h:\n"
      << "            %ld32_i = spirv.Load \"Function\" %v_i : i32\n"
      << "            %ld32_lt = spirv.ULessThan %ld32_i, %M_lds : i32\n"
      << "            spirv.BranchConditional %ld32_lt, ^ld32_b, ^ld32_e\n"
      << "          ^ld32_b:\n";
  emit_load_elem32("inlds", "%ld32_i");
  out << "            %ld32_u = spirv.Load \"Function\" %v_ldu : i32\n"
      << "            %ld32_o = spirv.Load \"Function\" %v_ldi : i32\n"
      << "            %ld32_pk = spirv.AccessChain %shKey[%ld32_i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %ld32_pi = spirv.AccessChain %shIdx[%ld32_i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %ld32_pk, %ld32_u : i32\n"
      << "            spirv.Store \"Workgroup\" %ld32_pi, %ld32_o : i32\n"
      << "            spirv.Branch ^ld32_c\n"
      << "          ^ld32_c:\n"
      << "            %ld32_in = spirv.IAdd %ld32_i, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %ld32_in : i32\n"
      << "            spirv.Branch ^ld32_h\n"
      << "          ^ld32_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_bitonic32("inlds", "%c0", "%M_lds", false);
  // Store K winners (0..K_in-1)
  out << "          spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^st32_h\n"
      << "          ^st32_h:\n"
      << "            %st32_k = spirv.Load \"Function\" %v_i : i32\n"
      << "            %st32_lt = spirv.ULessThan %st32_k, %K_in : i32\n"
      << "            spirv.BranchConditional %st32_lt, ^st32_b, ^st32_e\n"
      << "          ^st32_b:\n"
      << "            %st32_in = spirv.ULessThan %st32_k, %eff_N : i32\n"
      << "            %st32_cl = spirv.Select %st32_in, %st32_k, %c0 : i1, i32\n"
      << "            %st32_pk = spirv.AccessChain %shKey[%st32_cl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %st32_pi = spirv.AccessChain %shIdx[%st32_cl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %st32_kr = spirv.Load \"Workgroup\" %st32_pk : i32\n"
      << "            %st32_ir = spirv.Load \"Workgroup\" %st32_pi : i32\n"
      << "            %st32_u = spirv.Select %st32_in, %st32_kr, %u_pad : i1, i32\n"
      << "            %st32_o = spirv.Select %st32_in, %st32_ir, %cm1 : i1, i32\n";
  emit_store_winner32("inlds", "%st32_k", "%st32_u", "%st32_o");
  out << "            spirv.Branch ^st32_c\n"
      << "          ^st32_c:\n"
      << "            %st32_kn = spirv.IAdd %st32_k, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %st32_kn : i32\n"
      << "            spirv.Branch ^st32_h\n"
      << "          ^st32_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p32_done\n"
      // Fast Path 2: eff_N > 1024 -> Threshold-Filtered 512-Elem Streaming + Top-128 Peeling!
      // Uses @shKey[0..127] = running Top-128, @shKey[128..255] = incoming chunk, @shIdx[512..515] = 4-bit warp mask!
      << "        ^p32_stream:\n"
      << "          spirv.Store \"Function\" %v_koff, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_lu, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_li, %c0 : i32\n"
      << "          %s32_vok0 = spirv.LogicalAnd %vec_ok, %in_is1 : i1\n"
      << "          %s32_not2 = spirv.LogicalNot %is_sub2 : i1\n"
      << "          %s32_d03 = spirv.LogicalOr %is_i64, %is_i64 : i1\n"
      << "          %s32_isd0 = spirv.IEqual %dt, %c0 : i32\n"
      << "          %s32_isd3 = spirv.IEqual %dt, %c3 : i32\n"
      << "          %s32_is32b = spirv.LogicalOr %s32_isd0, %s32_isd3 : i1\n"
      << "          %s32_v4ok0 = spirv.LogicalAnd %s32_vok0, %s32_not2 : i1\n"
      << "          %s32_v4ok = spirv.LogicalAnd %s32_v4ok0, %s32_is32b : i1\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^pl32_h\n"
      << "          ^pl32_h:\n"
      << "            %pl_koff = spirv.Load \"Function\" %v_koff : i32\n"
      << "            %pl_lt = spirv.ULessThan %pl_koff, %K_in : i32\n"
      << "            spirv.BranchConditional %pl_lt, ^pl32_b, ^pl32_e\n"
      << "          ^pl32_b:\n"
      << "            %pl_rem = spirv.ISub %K_in, %pl_koff : i32\n"
      << "            %pl_kp_lt = spirv.ULessThan %pl_rem, %c128 : i32\n"
      << "            %pl_kp = spirv.Select %pl_kp_lt, %pl_rem, %c128 : i1, i32\n"
      << "            %pl_km1 = spirv.ISub %pl_kp, %c1 : i32\n"
      << "            %pl_hasl = spirv.INotEqual %pl_koff, %c0 : i32\n"
      << "            %pl_lu = spirv.Load \"Function\" %v_lu : i32\n"
      << "            %pl_li = spirv.Load \"Function\" %v_li : i32\n"
      << "            %p_rk0 = spirv.AccessChain %shKey[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %p_ri0 = spirv.AccessChain %shIdx[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %p_rk0, %u_pad : i32\n"
      << "            spirv.Store \"Workgroup\" %p_ri0, %cm1 : i32\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Store \"Function\" %v_tu, %u_pad : i32\n"
      << "            spirv.Store \"Function\" %v_ti, %cm1 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^ch32_h\n"
      << "            ^ch32_h:\n"
      << "              %ch_b = spirv.Load \"Function\" %v_i : i32\n"
      << "              %ch_lt = spirv.ULessThan %ch_b, %eff_N : i32\n"
      << "              spirv.BranchConditional %ch_lt, ^ch32_b, ^ch32_e\n"
      << "            ^ch32_b:\n"
      << "              %ch_tu = spirv.Load \"Function\" %v_tu : i32\n"
      << "              %ch_ti = spirv.Load \"Function\" %v_ti : i32\n"
      << "              %ch_end = spirv.IAdd %ch_b, %c512 : i32\n"
      << "              %ch_full = spirv.ULessThanEqual %ch_end, %eff_N : i32\n"
      << "              %ch_usev4 = spirv.LogicalAnd %s32_v4ok, %ch_full : i1\n"
      // Load 4 elements per thread (16B v4i vectorized when ch_usev4, else 4x scalar)
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ch_usev4, ^chv4, ^chsc\n"
      << "              ^chv4:\n"
      << "                %chv_pos0 = spirv.IAdd %ch_b, %c0 : i32\n"
      << "                %chv_t4 = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n"
      << "                %chv_p0 = spirv.IAdd %ch_b, %chv_t4 : i32\n"
      << "                %chv_gi0 = spirv.IAdd %src_base, %chv_p0 : i32\n"
      << "                %chv_vi = spirv.ShiftRightLogical %chv_gi0, %c2 : i32, i32\n"
      << "                %chv_vp = spirv.AccessChain %b2_v4i[%c0, %chv_vi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %chv_v4 = spirv.Load \"StorageBuffer\" %chv_vp : vector<4xi32>\n";
  for (int c = 0; c < 4; ++c) {
    const std::string cs = std::to_string(c);
    out << "                %chv_r" << cs << " = spirv.CompositeExtract %chv_v4[" << c << " : i32] : vector<4xi32>\n";
    emit_f32bits_to_ukey("chvf" + cs, "%chv_r" + cs, "%chv_uf" + cs);
    out << "                %chv_ui" << cs << " = spirv.BitwiseXor %chv_r" << cs << ", %c_sign : i32\n"
        << "                %chv_u" << cs << " = spirv.Select %s32_isd3, %chv_ui" << cs << ", %chv_uf" << cs << " : i1, i32\n"
        << "                %chv_o" << cs << "a = spirv.IAdd %orig_base, %chv_p0 : i32\n"
        << "                %chv_o" << cs << " = spirv.IAdd %chv_o" << cs << "a, %c" << c << " : i32\n"
        << "                spirv.Store \"Function\" %v_e" << cs << "u, %chv_u" << cs << " : i32\n"
        << "                spirv.Store \"Function\" %v_e" << cs << "i, %chv_o" << cs << " : i32\n";
  }
  out << "                spirv.Branch ^chld_d\n"
      << "              ^chsc:\n";
  const char* const c_offs[4] = {"%c0", "%c128", "%c256", "%c384"};
  out << "                %c384_l = spirv.Constant 384 : i32\n";
  for (int c = 0; c < 4; ++c) {
    const std::string cs = std::to_string(c);
    const char* oc = (c == 3) ? "%c384_l" : c_offs[c];
    out << "                %chs_o" << cs << " = spirv.IAdd %ch_b, " << oc << " : i32\n"
        << "                %chs_p" << cs << " = spirv.IAdd %chs_o" << cs << ", %tid : i32\n";
    emit_load_elem32("chsc" + cs, "%chs_p" + cs);
    out << "                %chs_u" << cs << " = spirv.Load \"Function\" %v_ldu : i32\n"
        << "                %chs_i" << cs << " = spirv.Load \"Function\" %v_ldi : i32\n"
        << "                spirv.Store \"Function\" %v_e" << cs << "u, %chs_u" << cs << " : i32\n"
        << "                spirv.Store \"Function\" %v_e" << cs << "i, %chs_i" << cs << " : i32\n";
  }
  out << "                spirv.Branch ^chld_d\n"
      << "              ^chld_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  // Apply peeling filter (if pl_hasl) and test against threshold (ch_tu, ch_ti) -> 4-bit mask!
  std::string m_bits[4];
  for (int c = 0; c < 4; ++c) {
    const std::string cs = std::to_string(c);
    out << "              %ce_u0_" << cs << " = spirv.Load \"Function\" %v_e" << cs << "u : i32\n"
        << "              %ce_i0_" << cs << " = spirv.Load \"Function\" %v_e" << cs << "i : i32\n";
    // Strictly worse than (pl_lu, pl_li) iff better((pl_lu, pl_li), (ce_u0, ce_i0))!
    emit_better32("plf" + cs, "%pl_lu", "%pl_li", "%ce_u0_" + cs, "%ce_i0_" + cs, "%ce_w_" + cs);
    out << "              %ce_ex_" << cs << " = spirv.LogicalNot %ce_w_" << cs << " : i1\n"
        << "              %ce_dr_" << cs << " = spirv.LogicalAnd %pl_hasl, %ce_ex_" << cs << " : i1\n"
        << "              %ce_u_" << cs << " = spirv.Select %ce_dr_" << cs << ", %u_pad, %ce_u0_" << cs << " : i1, i32\n"
        << "              %ce_i_" << cs << " = spirv.Select %ce_dr_" << cs << ", %cm1, %ce_i0_" << cs << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_e" << cs << "u, %ce_u_" << cs << " : i32\n"
        << "              spirv.Store \"Function\" %v_e" << cs << "i, %ce_i_" << cs << " : i32\n"
        << "              %ce_vl_" << cs << " = spirv.INotEqual %ce_i_" << cs << ", %cm1 : i32\n";
    emit_better32("thr" + cs, "%ce_u_" + cs, "%ce_i_" + cs, "%ch_tu", "%ch_ti", "%ce_bt_" + cs);
    out << "              %ce_ok_" << cs << " = spirv.LogicalAnd %ce_vl_" << cs << ", %ce_bt_" << cs << " : i1\n"
        << "              %ce_mb_" << cs << " = spirv.Select %ce_ok_" << cs << ", %c" << (1 << c) << ", %c0 : i1, i32\n";
    m_bits[c] = "%ce_mb_" + cs;
  }
  out << "              %cm01 = spirv.BitwiseOr " << m_bits[0] << ", " << m_bits[1] << " : i32\n"
      << "              %cm23 = spirv.BitwiseOr " << m_bits[2] << ", " << m_bits[3] << " : i32\n"
      << "              %cm_t = spirv.BitwiseOr %cm01, %cm23 : i32\n"
      << "              %cm_m32 = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "              %cm_x32 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_t, %cm_m32 : i32, i32\n"
      << "              %cm_s32 = spirv.BitwiseOr %cm_t, %cm_x32 : i32\n"
      << "              %cm_x16 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_s32, %c16 : i32, i32\n"
      << "              %cm_s16 = spirv.BitwiseOr %cm_s32, %cm_x16 : i32\n"
      << "              %cm_x8 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_s16, %c8 : i32, i32\n"
      << "              %cm_s8 = spirv.BitwiseOr %cm_s16, %cm_x8 : i32\n"
      << "              %cm_x4 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_s8, %c4 : i32, i32\n"
      << "              %cm_s4 = spirv.BitwiseOr %cm_s8, %cm_x4 : i32\n"
      << "              %cm_x2 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_s4, %c2 : i32, i32\n"
      << "              %cm_s2 = spirv.BitwiseOr %cm_s4, %cm_x2 : i32\n"
      << "              %cm_x1 = spirv.GroupNonUniformShuffleXor <Subgroup> %cm_s2, %c1 : i32, i32\n"
      << "              %cm_w = spirv.BitwiseOr %cm_s2, %cm_x1 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ln0, ^cm_ws, ^cm_we\n"
      << "              ^cm_ws:\n"
      << "                %cm_si = spirv.IAdd %c512, %wp : i32\n"
      << "                %cm_sp = spirv.AccessChain %shIdx[%cm_si] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                spirv.Store \"Workgroup\" %cm_sp, %cm_w : i32\n"
      << "                spirv.Branch ^cm_we\n"
      << "              ^cm_we:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "              %cm_c" << w << " = spirv.Constant " << (512 + w) << " : i32\n"
        << "              %cm_p" << w << " = spirv.AccessChain %shIdx[%cm_c" << w << "] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %cm_v" << w << " = spirv.Load \"Workgroup\" %cm_p" << w << " : i32\n";
  }
  out << "              %cm_r01 = spirv.BitwiseOr %cm_v0, %cm_v1 : i32\n"
      << "              %cm_r23 = spirv.BitwiseOr %cm_v2, %cm_v3 : i32\n"
      << "              %cm_r03 = spirv.BitwiseOr %cm_r01, %cm_r23 : i32\n"
      << "              %cm_wg = spirv.Select %is64, %cm_r01, %cm_r03 : i1, i32\n"
      << "              %cm_any = spirv.INotEqual %cm_wg, %c0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cm_any, ^ch_mgo, ^ch_md\n"
      << "              ^ch_mgo:\n"
      // Loop c = 0..3 merging ONLY sub-chunks whose bit in cm_wg is 1!
      << "                spirv.Store \"Function\" %v_c, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^mg_h\n"
      << "                ^mg_h:\n"
      << "                  %mg_c = spirv.Load \"Function\" %v_c : i32\n"
      << "                  %mg_lt = spirv.ULessThan %mg_c, %c4 : i32\n"
      << "                  spirv.BranchConditional %mg_lt, ^mg_b, ^mg_e\n"
      << "                ^mg_b:\n"
      << "                  %mg_bit = spirv.ShiftLeftLogical %c1, %mg_c : i32, i32\n"
      << "                  %mg_has = spirv.BitwiseAnd %cm_wg, %mg_bit : i32\n"
      << "                  %mg_do = spirv.INotEqual %mg_has, %c0 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %mg_do, ^mg_run, ^mg_sk\n"
      << "                  ^mg_run:\n"
      << "                    %mgu0 = spirv.Load \"Function\" %v_e0u : i32\n"
      << "                    %mgu1 = spirv.Load \"Function\" %v_e1u : i32\n"
      << "                    %mgu2 = spirv.Load \"Function\" %v_e2u : i32\n"
      << "                    %mgu3 = spirv.Load \"Function\" %v_e3u : i32\n"
      << "                    %mgi0 = spirv.Load \"Function\" %v_e0i : i32\n"
      << "                    %mgi1 = spirv.Load \"Function\" %v_e1i : i32\n"
      << "                    %mgi2 = spirv.Load \"Function\" %v_e2i : i32\n"
      << "                    %mgi3 = spirv.Load \"Function\" %v_e3i : i32\n"
      << "                    %mc0 = spirv.IEqual %mg_c, %c0 : i32\n"
      << "                    %mc1 = spirv.IEqual %mg_c, %c1 : i32\n"
      << "                    %mc2 = spirv.IEqual %mg_c, %c2 : i32\n"
      << "                    %mgua = spirv.Select %mc2, %mgu2, %mgu3 : i1, i32\n"
      << "                    %mgub = spirv.Select %mc1, %mgu1, %mgua : i1, i32\n"
      << "                    %mgu = spirv.Select %mc0, %mgu0, %mgub : i1, i32\n"
      << "                    %mgia = spirv.Select %mc2, %mgi2, %mgi3 : i1, i32\n"
      << "                    %mgib = spirv.Select %mc1, %mgi1, %mgia : i1, i32\n"
      << "                    %mgi = spirv.Select %mc0, %mgi0, %mgib : i1, i32\n"
      << "                    %mg_sl = spirv.IAdd %c128, %tid : i32\n"
      << "                    %mg_pk = spirv.AccessChain %shKey[%mg_sl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                    %mg_pi = spirv.AccessChain %shIdx[%mg_sl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                    spirv.Store \"Workgroup\" %mg_pk, %mgu : i32\n"
      << "                    spirv.Store \"Workgroup\" %mg_pi, %mgi : i32\n"
      << "                    spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  emit_bitonic32("s128", "%c128", "%c128", true);
  emit_bitonic_merge256_32("m256");
  out << "                    spirv.Branch ^mg_sk\n"
      << "                  ^mg_sk:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^mg_c\n"
      << "                ^mg_c:\n"
      << "                  %mg_cn = spirv.IAdd %mg_c, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_c, %mg_cn : i32\n"
      << "                  spirv.Branch ^mg_h\n"
      << "                ^mg_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      // Refresh threshold from shKey[pl_km1], shIdx[pl_km1]
      << "                %nt_pk = spirv.AccessChain %shKey[%pl_km1] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %nt_pi = spirv.AccessChain %shIdx[%pl_km1] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %nt_u = spirv.Load \"Workgroup\" %nt_pk : i32\n"
      << "                %nt_i = spirv.Load \"Workgroup\" %nt_pi : i32\n"
      << "                spirv.Store \"Function\" %v_tu, %nt_u : i32\n"
      << "                spirv.Store \"Function\" %v_ti, %nt_i : i32\n"
      << "                spirv.Branch ^ch_md\n"
      << "              ^ch_md:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^ch32_c\n"
      << "            ^ch32_c:\n"
      << "              %ch_bn = spirv.IAdd %ch_b, %c512 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %ch_bn : i32\n"
      << "              spirv.Branch ^ch32_h\n"
      << "            ^ch32_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Emit pl_kp winners (tid < pl_kp) and update (v_lu, v_li) for next peel pass!
      << "            %pl_w = spirv.ULessThan %tid, %pl_kp : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %pl_w, ^plw_g, ^plw_d\n"
      << "            ^plw_g:\n"
      << "              %plw_pk = spirv.AccessChain %shKey[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %plw_pi = spirv.AccessChain %shIdx[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %plw_u = spirv.Load \"Workgroup\" %plw_pk : i32\n"
      << "              %plw_i = spirv.Load \"Workgroup\" %plw_pi : i32\n"
      << "              %plw_ok = spirv.IAdd %pl_koff, %tid : i32\n";
  emit_store_winner32("strm", "%plw_ok", "%plw_u", "%plw_i");
  out << "              spirv.Branch ^plw_d\n"
      << "            ^plw_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %nl_pk = spirv.AccessChain %shKey[%pl_km1] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %nl_pi = spirv.AccessChain %shIdx[%pl_km1] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %nl_u = spirv.Load \"Workgroup\" %nl_pk : i32\n"
      << "            %nl_i = spirv.Load \"Workgroup\" %nl_pi : i32\n"
      << "            spirv.Store \"Function\" %v_lu, %nl_u : i32\n"
      << "            spirv.Store \"Function\" %v_li, %nl_i : i32\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^pl32_c\n"
      << "          ^pl32_c:\n"
      << "            %pl_kn = spirv.IAdd %pl_koff, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_koff, %pl_kn : i32\n"
      << "            spirv.Branch ^pl32_h\n"
      << "          ^pl32_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p32_done\n"
      << "        ^p32_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^dt_done\n"
      // =========================================================================
      // 64-BIT I64 KEY PATH (dt == 4):
      //   @shKey[0..511]=hi_u, @shKey[512..1023]=lo_u, @shIdx[0..511]=orig_idx!
      //   In-LDS Bitonic Sort for eff_N <= 512, Streaming Top-128 + Peeling for eff_N > 512!
      // =========================================================================
      << "      ^path_i64:\n"
      << "        %p64_lds = spirv.ULessThanEqual %eff_N, %c512 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %p64_lds, ^p64_inlds, ^p64_stream\n"
      << "        ^p64_inlds:\n"
      << "          %n64_m1 = spirv.ISub %eff_N, %c1 : i32\n"
      << "          %n64_le1 = spirv.ULessThanEqual %eff_N, %c1 : i32\n"
      << "          %n64_msb = spirv.GL.FindUMsb %n64_m1 : i32\n"
      << "          %n64_sh = spirv.IAdd %n64_msb, %c1 : i32\n"
      << "          %m64_p2 = spirv.ShiftLeftLogical %c1, %n64_sh : i32, i32\n"
      << "          %M64 = spirv.Select %n64_le1, %c1, %m64_p2 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^ld64_h\n"
      << "          ^ld64_h:\n"
      << "            %ld64_i = spirv.Load \"Function\" %v_i : i32\n"
      << "            %ld64_lt = spirv.ULessThan %ld64_i, %M64 : i32\n"
      << "            spirv.BranchConditional %ld64_lt, ^ld64_b, ^ld64_e\n"
      << "          ^ld64_b:\n"
      << "            spirv.Store \"Function\" %v_ldu, %u_pad : i32\n"
      << "            spirv.Store \"Function\" %v_ldl, %u_pad : i32\n"
      << "            spirv.Store \"Function\" %v_ldi, %cm1 : i32\n"
      << "            %ld64_ok = spirv.ULessThan %ld64_i, %eff_N : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ld64_ok, ^ld64_g, ^ld64_d\n"
      << "            ^ld64_g:\n"
      << "              %ld64_st = spirv.IMul %ld64_i, %src_step : i32\n"
      << "              %ld64_gi = spirv.IAdd %src_base, %ld64_st : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_sub2, ^ld64_s2, ^ld64_s01\n"
      << "              ^ld64_s2:\n"
      << "                %ld64_ip = spirv.AccessChain %b3_v2i[%c0, %ld64_gi] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %ld64_ip32 = spirv.AccessChain %b3_i32[%c0, %ld64_gi] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %ld64_iv2 = spirv.Load \"StorageBuffer\" %ld64_ip : vector<2xi32>\n"
      << "                %ld64_iv64 = spirv.CompositeExtract %ld64_iv2[0 : i32] : vector<2xi32>\n"
      << "                %ld64_iv32 = spirv.Load \"StorageBuffer\" %ld64_ip32 : i32\n"
      << "                %ld64_ivo = spirv.Select %idx_i32, %ld64_iv32, %ld64_iv64 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_ldi, %ld64_ivo : i32\n"
      << "                spirv.Branch ^ld64_sd\n"
      << "              ^ld64_s01:\n"
      << "                %ld64_oi = spirv.IAdd %orig_base, %ld64_i : i32\n"
      << "                spirv.Store \"Function\" %v_ldi, %ld64_oi : i32\n"
      << "                spirv.Branch ^ld64_sd\n"
      << "              ^ld64_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ld64_oi2 = spirv.Load \"Function\" %v_ldi : i32\n"
      << "              %ld64_vl = spirv.INotEqual %ld64_oi2, %cm1 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ld64_vl, ^ld64_v, ^ld64_ve\n"
      << "              ^ld64_v:\n"
      << "                %ld64_vp = spirv.AccessChain %b2_v2i[%c0, %ld64_gi] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %ld64_vv = spirv.Load \"StorageBuffer\" %ld64_vp : vector<2xi32>\n"
      << "                %ld64_lo = spirv.CompositeExtract %ld64_vv[0 : i32] : vector<2xi32>\n"
      << "                %ld64_hi = spirv.CompositeExtract %ld64_vv[1 : i32] : vector<2xi32>\n"
      << "                %ld64_hu = spirv.BitwiseXor %ld64_hi, %c_sign : i32\n"
      << "                spirv.Store \"Function\" %v_ldu, %ld64_hu : i32\n"
      << "                spirv.Store \"Function\" %v_ldl, %ld64_lo : i32\n"
      << "                spirv.Branch ^ld64_ve\n"
      << "              ^ld64_ve:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^ld64_d\n"
      << "            ^ld64_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %ld64_hu2 = spirv.Load \"Function\" %v_ldu : i32\n"
      << "            %ld64_lo2 = spirv.Load \"Function\" %v_ldl : i32\n"
      << "            %ld64_oi3 = spirv.Load \"Function\" %v_ldi : i32\n"
      << "            %ld64_ls = spirv.IAdd %ld64_i, %c512 : i32\n"
      << "            %ld64_ph = spirv.AccessChain %shKey[%ld64_i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %ld64_pl = spirv.AccessChain %shKey[%ld64_ls] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %ld64_pi = spirv.AccessChain %shIdx[%ld64_i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %ld64_ph, %ld64_hu2 : i32\n"
      << "            spirv.Store \"Workgroup\" %ld64_pl, %ld64_lo2 : i32\n"
      << "            spirv.Store \"Workgroup\" %ld64_pi, %ld64_oi3 : i32\n"
      << "            spirv.Branch ^ld64_c\n"
      << "          ^ld64_c:\n"
      << "            %ld64_in = spirv.IAdd %ld64_i, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %ld64_in : i32\n"
      << "            spirv.Branch ^ld64_h\n"
      << "          ^ld64_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Bitonic sort 64-bit keys in shKey[0..M64-1], shKey[512..512+M64-1], shIdx[0..M64-1]
      << "          %b64_hf = spirv.ShiftRightLogical %M64, %c1 : i32, i32\n"
      << "          spirv.Store \"Function\" %v_sz, %c2 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^b64sz_h\n"
      << "          ^b64sz_h:\n"
      << "            %b64sz = spirv.Load \"Function\" %v_sz : i32\n"
      << "            %b64sz_le = spirv.ULessThanEqual %b64sz, %M64 : i32\n"
      << "            spirv.BranchConditional %b64sz_le, ^b64sz_b, ^b64sz_e\n"
      << "          ^b64sz_b:\n"
      << "            %b64st0 = spirv.ShiftRightLogical %b64sz, %c1 : i32, i32\n"
      << "            spirv.Store \"Function\" %v_st, %b64st0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^b64st_h\n"
      << "            ^b64st_h:\n"
      << "              %b64st = spirv.Load \"Function\" %v_st : i32\n"
      << "              %b64st_nz = spirv.INotEqual %b64st, %c0 : i32\n"
      << "              spirv.BranchConditional %b64st_nz, ^b64st_b, ^b64st_e\n"
      << "            ^b64st_b:\n"
      << "              %b64stm1 = spirv.ISub %b64st, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^b64p_h\n"
      << "              ^b64p_h:\n"
      << "                %b64p = spirv.Load \"Function\" %v_j : i32\n"
      << "                %b64p_lt = spirv.ULessThan %b64p, %b64_hf : i32\n"
      << "                spirv.BranchConditional %b64p_lt, ^b64p_b, ^b64p_e\n"
      << "              ^b64p_b:\n"
      << "                %b64lo = spirv.BitwiseAnd %b64p, %b64stm1 : i32\n"
      << "                %b64hi = spirv.ISub %b64p, %b64lo : i32\n"
      << "                %b64hi2 = spirv.ShiftLeftLogical %b64hi, %c1 : i32, i32\n"
      << "                %b64i = spirv.BitwiseOr %b64hi2, %b64lo : i32\n"
      << "                %b64j = spirv.IAdd %b64i, %b64st : i32\n"
      << "                %b64il = spirv.IAdd %b64i, %c512 : i32\n"
      << "                %b64jl = spirv.IAdd %b64j, %c512 : i32\n"
      << "                %p64ha = spirv.AccessChain %shKey[%b64i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %p64hb = spirv.AccessChain %shKey[%b64j] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %p64la = spirv.AccessChain %shKey[%b64il] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %p64lb = spirv.AccessChain %shKey[%b64jl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %p64ia = spirv.AccessChain %shIdx[%b64i] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %p64ib = spirv.AccessChain %shIdx[%b64j] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %v64ha = spirv.Load \"Workgroup\" %p64ha : i32\n"
      << "                %v64hb = spirv.Load \"Workgroup\" %p64hb : i32\n"
      << "                %v64la = spirv.Load \"Workgroup\" %p64la : i32\n"
      << "                %v64lb = spirv.Load \"Workgroup\" %p64lb : i32\n"
      << "                %v64ia = spirv.Load \"Workgroup\" %p64ia : i32\n"
      << "                %v64ib = spirv.Load \"Workgroup\" %p64ib : i32\n"
      << "                %b64dm = spirv.BitwiseAnd %b64i, %b64sz : i32\n"
      << "                %b64dr = spirv.IEqual %b64dm, %c0 : i32\n";
  emit_better64("b64", "%v64hb", "%v64lb", "%v64ib", "%v64ha", "%v64la", "%v64ia", "%b64bet");
  out << "                %b64nb = spirv.LogicalNot %b64bet : i1\n"
      << "                %b64sw = spirv.Select %b64dr, %b64bet, %b64nb : i1, i1\n"
      << "                %n64ha = spirv.Select %b64sw, %v64hb, %v64ha : i1, i32\n"
      << "                %n64hb = spirv.Select %b64sw, %v64ha, %v64hb : i1, i32\n"
      << "                %n64la = spirv.Select %b64sw, %v64lb, %v64la : i1, i32\n"
      << "                %n64lb = spirv.Select %b64sw, %v64la, %v64lb : i1, i32\n"
      << "                %n64ia = spirv.Select %b64sw, %v64ib, %v64ia : i1, i32\n"
      << "                %n64ib = spirv.Select %b64sw, %v64ia, %v64ib : i1, i32\n"
      << "                spirv.Store \"Workgroup\" %p64ha, %n64ha : i32\n"
      << "                spirv.Store \"Workgroup\" %p64hb, %n64hb : i32\n"
      << "                spirv.Store \"Workgroup\" %p64la, %n64la : i32\n"
      << "                spirv.Store \"Workgroup\" %p64lb, %n64lb : i32\n"
      << "                spirv.Store \"Workgroup\" %p64ia, %n64ia : i32\n"
      << "                spirv.Store \"Workgroup\" %p64ib, %n64ib : i32\n"
      << "                spirv.Branch ^b64p_c\n"
      << "              ^b64p_c:\n"
      << "                %b64pn = spirv.IAdd %b64p, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %b64pn : i32\n"
      << "                spirv.Branch ^b64p_h\n"
      << "              ^b64p_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "              spirv.Branch ^b64st_c\n"
      << "            ^b64st_c:\n"
      << "              %b64stn = spirv.ShiftRightLogical %b64st, %c1 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_st, %b64stn : i32\n"
      << "              spirv.Branch ^b64st_h\n"
      << "            ^b64st_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^b64sz_c\n"
      << "          ^b64sz_c:\n"
      << "            %b64szn = spirv.ShiftLeftLogical %b64sz, %c1 : i32, i32\n"
      << "            spirv.Store \"Function\" %v_sz, %b64szn : i32\n"
      << "            spirv.Branch ^b64sz_h\n"
      << "          ^b64sz_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Store K winners for i64
      << "          spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^st64_h\n"
      << "          ^st64_h:\n"
      << "            %st64_k = spirv.Load \"Function\" %v_i : i32\n"
      << "            %st64_lt = spirv.ULessThan %st64_k, %K_in : i32\n"
      << "            spirv.BranchConditional %st64_lt, ^st64_b, ^st64_e\n"
      << "          ^st64_b:\n"
      << "            %st64_in = spirv.ULessThan %st64_k, %eff_N : i32\n"
      << "            %st64_cl = spirv.Select %st64_in, %st64_k, %c0 : i1, i32\n"
      << "            %st64_ls = spirv.IAdd %st64_cl, %c512 : i32\n"
      << "            %st64_ph = spirv.AccessChain %shKey[%st64_cl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %st64_pl = spirv.AccessChain %shKey[%st64_ls] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %st64_pi = spirv.AccessChain %shIdx[%st64_cl] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %st64_hu = spirv.Load \"Workgroup\" %st64_ph : i32\n"
      << "            %st64_lo = spirv.Load \"Workgroup\" %st64_pl : i32\n"
      << "            %st64_ir = spirv.Load \"Workgroup\" %st64_pi : i32\n"
      << "            %st64_hi = spirv.BitwiseXor %st64_hu, %c_sign : i32\n"
      << "            %st64_oi = spirv.Select %st64_in, %st64_ir, %cm1 : i1, i32\n"
      << "            %st64_o = spirv.IMul %st64_k, %dst_step : i32\n"
      << "            %st64_di = spirv.IAdd %dst_base, %st64_o : i32\n"
      << "            %st64_v2 = spirv.CompositeConstruct %st64_lo, %st64_hi : (i32, i32) -> vector<2xi32>\n"
      << "            %st64_vp = spirv.AccessChain %b0_v2i[%c0, %st64_di] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %st64_vp, %st64_v2 : vector<2xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %idx_i32, ^st64_i32, ^st64_i64\n"
      << "            ^st64_i32:\n"
      << "              %st64_p32 = spirv.AccessChain %b1_i32[%c0, %st64_di] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %st64_p32, %st64_oi : i32\n"
      << "              spirv.Branch ^st64_id\n"
      << "            ^st64_i64:\n"
      << "              %st64_m1 = spirv.IEqual %st64_oi, %cm1 : i32\n"
      << "              %st64_ihi = spirv.Select %st64_m1, %cm1, %c0 : i1, i32\n"
      << "              %st64_iv2 = spirv.CompositeConstruct %st64_oi, %st64_ihi : (i32, i32) -> vector<2xi32>\n"
      << "              %st64_p64 = spirv.AccessChain %b1_v2i[%c0, %st64_di] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %st64_p64, %st64_iv2 : vector<2xi32>\n"
      << "              spirv.Branch ^st64_id\n"
      << "            ^st64_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^st64_c\n"
      << "          ^st64_c:\n"
      << "            %st64_kn = spirv.IAdd %st64_k, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %st64_kn : i32\n"
      << "            spirv.Branch ^st64_h\n"
      << "          ^st64_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p64_done\n"
      // Large eff_N > 512 for i64: cooperative Top-1 selection per output slot (compact, exact, 0 spills!)
      << "        ^p64_stream:\n"
      << "          spirv.Store \"Function\" %v_koff, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_lu, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_ll, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_li, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s64k_h\n"
      << "          ^s64k_h:\n"
      << "            %s64_k = spirv.Load \"Function\" %v_koff : i32\n"
      << "            %s64_lt = spirv.ULessThan %s64_k, %K_in : i32\n"
      << "            spirv.BranchConditional %s64_lt, ^s64k_b, ^s64k_e\n"
      << "          ^s64k_b:\n"
      << "            %s64_hl = spirv.INotEqual %s64_k, %c0 : i32\n"
      << "            %s64_lu = spirv.Load \"Function\" %v_lu : i32\n"
      << "            %s64_ll = spirv.Load \"Function\" %v_ll : i32\n"
      << "            %s64_li = spirv.Load \"Function\" %v_li : i32\n"
      << "            spirv.Store \"Function\" %v_tu, %u_pad : i32\n"
      << "            spirv.Store \"Function\" %v_tl, %u_pad : i32\n"
      << "            spirv.Store \"Function\" %v_ti, %cm1 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^s64j_h\n"
      << "            ^s64j_h:\n"
      << "              %s64_j = spirv.Load \"Function\" %v_i : i32\n"
      << "              %s64_jlt = spirv.ULessThan %s64_j, %eff_N : i32\n"
      << "              spirv.BranchConditional %s64_jlt, ^s64j_b, ^s64j_e\n"
      << "            ^s64j_b:\n"
      << "              %s64_st = spirv.IMul %s64_j, %src_step : i32\n"
      << "              %s64_gi = spirv.IAdd %src_base, %s64_st : i32\n"
      << "              %s64_vp = spirv.AccessChain %b2_v2i[%c0, %s64_gi] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %s64_vv = spirv.Load \"StorageBuffer\" %s64_vp : vector<2xi32>\n"
      << "              %s64_lo = spirv.CompositeExtract %s64_vv[0 : i32] : vector<2xi32>\n"
      << "              %s64_hi = spirv.CompositeExtract %s64_vv[1 : i32] : vector<2xi32>\n"
      << "              %s64_hu = spirv.BitwiseXor %s64_hi, %c_sign : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_sub2, ^s64_s2, ^s64_s01\n"
      << "              ^s64_s2:\n"
      << "                %s64_ip = spirv.AccessChain %b3_v2i[%c0, %s64_gi] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %s64_ip32 = spirv.AccessChain %b3_i32[%c0, %s64_gi] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s64_iv2 = spirv.Load \"StorageBuffer\" %s64_ip : vector<2xi32>\n"
      << "                %s64_iv64 = spirv.CompositeExtract %s64_iv2[0 : i32] : vector<2xi32>\n"
      << "                %s64_iv32 = spirv.Load \"StorageBuffer\" %s64_ip32 : i32\n"
      << "                %s64_ivo = spirv.Select %idx_i32, %s64_iv32, %s64_iv64 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_ldi, %s64_ivo : i32\n"
      << "                spirv.Branch ^s64_sd\n"
      << "              ^s64_s01:\n"
      << "                %s64_oi = spirv.IAdd %orig_base, %s64_j : i32\n"
      << "                spirv.Store \"Function\" %v_ldi, %s64_oi : i32\n"
      << "                spirv.Branch ^s64_sd\n"
      << "              ^s64_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %s64_oi2 = spirv.Load \"Function\" %v_ldi : i32\n"
      << "              %s64_vl = spirv.INotEqual %s64_oi2, %cm1 : i32\n";
  emit_better64("s64f", "%s64_lu", "%s64_ll", "%s64_li", "%s64_hu", "%s64_lo", "%s64_oi2", "%s64_ws");
  out << "              %s64_okl = spirv.Select %s64_hl, %s64_ws, %s64_vl : i1, i1\n"
      << "              %s64_el = spirv.LogicalAnd %s64_vl, %s64_okl : i1\n"
      << "              %s64_cu = spirv.Load \"Function\" %v_tu : i32\n"
      << "              %s64_cl = spirv.Load \"Function\" %v_tl : i32\n"
      << "              %s64_ci = spirv.Load \"Function\" %v_ti : i32\n";
  emit_better64("s64b", "%s64_hu", "%s64_lo", "%s64_oi2", "%s64_cu", "%s64_cl", "%s64_ci", "%s64_bt");
  out << "              %s64_tk = spirv.LogicalAnd %s64_el, %s64_bt : i1\n"
      << "              %s64_nu = spirv.Select %s64_tk, %s64_hu, %s64_cu : i1, i32\n"
      << "              %s64_nl = spirv.Select %s64_tk, %s64_lo, %s64_cl : i1, i32\n"
      << "              %s64_ni = spirv.Select %s64_tk, %s64_oi2, %s64_ci : i1, i32\n"
      << "              spirv.Store \"Function\" %v_tu, %s64_nu : i32\n"
      << "              spirv.Store \"Function\" %v_tl, %s64_nl : i32\n"
      << "              spirv.Store \"Function\" %v_ti, %s64_ni : i32\n"
      << "              spirv.Branch ^s64j_c\n"
      << "            ^s64j_c:\n"
      << "              %s64_jn = spirv.IAdd %s64_j, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %s64_jn : i32\n"
      << "              spirv.Branch ^s64j_h\n"
      << "            ^s64j_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Tree-reduce 128 threads in LDS
      << "            %r64_u = spirv.Load \"Function\" %v_tu : i32\n"
      << "            %r64_l = spirv.Load \"Function\" %v_tl : i32\n"
      << "            %r64_i = spirv.Load \"Function\" %v_ti : i32\n"
      << "            %r64_ls = spirv.IAdd %tid, %c128 : i32\n"
      << "            %r64_ph = spirv.AccessChain %shKey[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %r64_pl = spirv.AccessChain %shKey[%r64_ls] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %r64_pi = spirv.AccessChain %shIdx[%tid] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %r64_ph, %r64_u : i32\n"
      << "            spirv.Store \"Workgroup\" %r64_pl, %r64_l : i32\n"
      << "            spirv.Store \"Workgroup\" %r64_pi, %r64_i : i32\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Store \"Function\" %v_st, %c64 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^r64_h\n"
      << "            ^r64_h:\n"
      << "              %r64_st = spirv.Load \"Function\" %v_st : i32\n"
      << "              %r64_nz = spirv.INotEqual %r64_st, %c0 : i32\n"
      << "              spirv.BranchConditional %r64_nz, ^r64_b, ^r64_e\n"
      << "            ^r64_b:\n"
      << "              %r64_act = spirv.ULessThan %tid, %r64_st : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %r64_act, ^r64_g, ^r64_d\n"
      << "              ^r64_g:\n"
      << "                %r64_ot = spirv.IAdd %tid, %r64_st : i32\n"
      << "                %r64_ol = spirv.IAdd %r64_ot, %c128 : i32\n"
      << "                %r64_ah = spirv.Load \"Workgroup\" %r64_ph : i32\n"
      << "                %r64_al = spirv.Load \"Workgroup\" %r64_pl : i32\n"
      << "                %r64_ai = spirv.Load \"Workgroup\" %r64_pi : i32\n"
      << "                %r64_pbh = spirv.AccessChain %shKey[%r64_ot] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %r64_pbl = spirv.AccessChain %shKey[%r64_ol] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %r64_pbi = spirv.AccessChain %shIdx[%r64_ot] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                %r64_bh = spirv.Load \"Workgroup\" %r64_pbh : i32\n"
      << "                %r64_bl = spirv.Load \"Workgroup\" %r64_pbl : i32\n"
      << "                %r64_bi = spirv.Load \"Workgroup\" %r64_pbi : i32\n";
  emit_better64("r64", "%r64_bh", "%r64_bl", "%r64_bi", "%r64_ah", "%r64_al", "%r64_ai", "%r64_bt");
  out << "                %r64_nh = spirv.Select %r64_bt, %r64_bh, %r64_ah : i1, i32\n"
      << "                %r64_nl = spirv.Select %r64_bt, %r64_bl, %r64_al : i1, i32\n"
      << "                %r64_ni = spirv.Select %r64_bt, %r64_bi, %r64_ai : i1, i32\n"
      << "                spirv.Store \"Workgroup\" %r64_ph, %r64_nh : i32\n"
      << "                spirv.Store \"Workgroup\" %r64_pl, %r64_nl : i32\n"
      << "                spirv.Store \"Workgroup\" %r64_pi, %r64_ni : i32\n"
      << "                spirv.Branch ^r64_d\n"
      << "              ^r64_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "              spirv.Branch ^r64_c\n"
      << "            ^r64_c:\n"
      << "              %r64_stn = spirv.ShiftRightLogical %r64_st, %c1 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_st, %r64_stn : i32\n"
      << "              spirv.Branch ^r64_h\n"
      << "            ^r64_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %w64_ph = spirv.AccessChain %shKey[%c0] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %w64_pl = spirv.AccessChain %shKey[%c128] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %w64_pi = spirv.AccessChain %shIdx[%c0] : " << wgArr << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %w64_hu = spirv.Load \"Workgroup\" %w64_ph : i32\n"
      << "            %w64_lo = spirv.Load \"Workgroup\" %w64_pl : i32\n"
      << "            %w64_oi = spirv.Load \"Workgroup\" %w64_pi : i32\n"
      << "            spirv.Store \"Function\" %v_lu, %w64_hu : i32\n"
      << "            spirv.Store \"Function\" %v_ll, %w64_lo : i32\n"
      << "            spirv.Store \"Function\" %v_li, %w64_oi : i32\n"
      << "            %w64_t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %w64_t0, ^w64_st, ^w64_sd\n"
      << "            ^w64_st:\n"
      << "              %w64_hi = spirv.BitwiseXor %w64_hu, %c_sign : i32\n"
      << "              %w64_o = spirv.IMul %s64_k, %dst_step : i32\n"
      << "              %w64_di = spirv.IAdd %dst_base, %w64_o : i32\n"
      << "              %w64_v2 = spirv.CompositeConstruct %w64_lo, %w64_hi : (i32, i32) -> vector<2xi32>\n"
      << "              %w64_vp = spirv.AccessChain %b0_v2i[%c0, %w64_di] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %w64_vp, %w64_v2 : vector<2xi32>\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %idx_i32, ^w64_i32, ^w64_i64\n"
      << "              ^w64_i32:\n"
      << "                %w64_p32 = spirv.AccessChain %b1_i32[%c0, %w64_di] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %w64_p32, %w64_oi : i32\n"
      << "                spirv.Branch ^w64_id\n"
      << "              ^w64_i64:\n"
      << "                %w64_m1 = spirv.IEqual %w64_oi, %cm1 : i32\n"
      << "                %w64_ihi = spirv.Select %w64_m1, %cm1, %c0 : i1, i32\n"
      << "                %w64_iv2 = spirv.CompositeConstruct %w64_oi, %w64_ihi : (i32, i32) -> vector<2xi32>\n"
      << "                %w64_p64 = spirv.AccessChain %b1_v2i[%c0, %w64_di] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %w64_p64, %w64_iv2 : vector<2xi32>\n"
      << "                spirv.Branch ^w64_id\n"
      << "              ^w64_id:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^w64_sd\n"
      << "            ^w64_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^s64k_c\n"
      << "          ^s64k_c:\n"
      << "            %s64_kn = spirv.IAdd %s64_k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_koff, %s64_kn : i32\n"
      << "            spirv.Branch ^s64k_h\n"
      << "          ^s64k_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p64_done\n"
      << "        ^p64_done:\n"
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
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @shKey, @shIdx, "
      << "@arg0_f32, @arg0_i16, @arg0_i32, @arg0_v2i, @arg1_i32, @arg1_v2i, "
      << "@arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4i, @arg3_i32, @arg3_v2i";
  for (std::size_t i = 4U; i < 13U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #215: `metaflux_general_rnn_fused`
//   16 params = 8 SSBO (arg0..2 W, arg3..7 R) + 8 PushConstant (32 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//   Retires monolithic `general-rnn-cell`: LSTM fwd/bwd, GRU fwd/bwd, RNN-tanh fwd/bwd,
//   RNN-relu fwd/bwd across f32/bf16/f16 with 16B v4f / 8B v2i 4-elem/thread fast path!
// =============================================================================
std::string build_b216_rnn_fused_spirv_mlir(const compiler::Kernel& kernel) {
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
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : " << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : " << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : " << b216::kSbV2I32 << "\n";
  }
  for (std::size_t i = 8U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_g0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o5 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o6 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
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
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %p20_f = spirv.Constant 2.000000e+01 : f32\n"
      << "    %n20_f = spirv.Constant -2.000000e+01 : f32\n"
      << "    %p88_f = spirv.Constant 8.800000e+01 : f32\n"
      << "    %n88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16 << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32 << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b216::kSbV2I32 << "\n";
  }
  const char* const pnames[8] = {"total", "flags", "B_in", "H_in",
                                 "ig_st0", "hg_st0", "h_st0", "ws_st0"};
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 8U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %in_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "    %h_nz = spirv.INotEqual %H_in, %c0 : i32\n"
      << "    %go_ok = spirv.LogicalAnd %in_ok, %h_nz : i1\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %cm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %cm = spirv.BitwiseAnd %cm_s, %c7 : i32\n"
      << "    %hb_m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %has_bias = spirv.INotEqual %hb_m, %c0 : i32\n"
      << "    %gh_m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %has_ghy = spirv.INotEqual %gh_m, %c0 : i32\n"
      << "    %gc_m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %has_gcy = spirv.INotEqual %gc_m, %c0 : i32\n"
      << "    %ws_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %has_ws = spirv.INotEqual %ws_m, %c0 : i32\n"
      << "    %v4_m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %vec4_ok = spirv.INotEqual %v4_m, %c0 : i32\n"
      << "    %is_b1 = spirv.IEqual %B_in, %c1 : i32\n";

  // Helpers: fast safe sigmoid & tanh
  auto emit_sig = [&](const std::string& t, const std::string& x, const std::string& y) {
    out << "            %snx_" << t << " = spirv.FNegate " << x << " : f32\n"
        << "            %scl_" << t << " = spirv.GL.FClamp %snx_" << t << ", %n88_f, %p88_f : f32\n"
        << "            %sl2_" << t << " = spirv.FMul %scl_" << t << ", %log2e_f : f32\n"
        << "            %sex_" << t << " = spirv.GL.Exp2 %sl2_" << t << " : f32\n"
        << "            %sdn_" << t << " = spirv.FAdd %one_f, %sex_" << t << " : f32\n"
        << "            " << y << " = spirv.FDiv %one_f, %sdn_" << t << " : f32\n";
  };
  auto emit_th = [&](const std::string& t, const std::string& x, const std::string& y) {
    out << "            %tcl_" << t << " = spirv.GL.FClamp " << x << ", %n20_f, %p20_f : f32\n"
        << "            " << y << " = spirv.GL.Tanh %tcl_" << t << " : f32\n";
  };

  // Load 4 floats as vector<4xf32> (when vec4_mode) or 1 scalar float (when !vec4_mode)
  auto emit_load_v4_dt = [&](const std::string& t, int dm, int bi, const std::string& vidx,
                             const std::string& out_v4) {
    const std::string bs = std::to_string(bi);
    if (dm == 0) {
      out << "            %lvp_" << t << " = spirv.AccessChain %b" << bs << "_v4f[%c0, " << vidx
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            " << out_v4 << " = spirv.Load \"StorageBuffer\" %lvp_" << t
          << " : vector<4xf32>\n";
    } else {
      out << "            %lvp_" << t << " = spirv.AccessChain %b" << bs << "_v2i[%c0, " << vidx
          << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %lvu_" << t << " = spirv.Load \"StorageBuffer\" %lvp_" << t
          << " : vector<2xi32>\n"
          << "            %lvw0_" << t << " = spirv.CompositeExtract %lvu_" << t << "[0 : i32] : vector<2xi32>\n"
          << "            %lvw1_" << t << " = spirv.CompositeExtract %lvu_" << t << "[1 : i32] : vector<2xi32>\n";
      b216::emit_unpack_i32_2f(out, t + "_0", dm, "%lvw0_" + t, "%lvf0_" + t, "%lvf1_" + t);
      b216::emit_unpack_i32_2f(out, t + "_1", dm, "%lvw1_" + t, "%lvf2_" + t, "%lvf3_" + t);
      out << "            " << out_v4 << " = spirv.CompositeConstruct %lvf0_" << t << ", %lvf1_"
          << t << ", %lvf2_" << t << ", %lvf3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
    }
  };
  auto emit_store_v4_dt = [&](const std::string& t, int dm, int bi, const std::string& vidx,
                              const std::string& vf) {
    const std::string bs = std::to_string(bi);
    if (dm == 0) {
      out << "            %svp_" << t << " = spirv.AccessChain %b" << bs << "_v4f[%c0, " << vidx
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %svp_" << t << ", " << vf << " : vector<4xf32>\n";
    } else {
      for (int k = 0; k < 4; ++k) {
        out << "            %svf" << k << "_" << t << " = spirv.CompositeExtract " << vf << "[" << k
            << " : i32] : vector<4xf32>\n";
      }
      b216::emit_pack_2f_i32(out, t + "_0", dm, "%svf0_" + t, "%svf1_" + t, "%svw0_" + t);
      b216::emit_pack_2f_i32(out, t + "_1", dm, "%svf2_" + t, "%svf3_" + t, "%svw1_" + t);
      out << "            %svpk_" << t << " = spirv.CompositeConstruct %svw0_" << t << ", %svw1_"
          << t << " : (i32, i32) -> vector<2xi32>\n"
          << "            %svp_" << t << " = spirv.AccessChain %b" << bs << "_v2i[%c0, " << vidx
          << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %svp_" << t << ", %svpk_" << t
          << " : vector<2xi32>\n";
    }
  };

  // Emit unified cell body parameterized by (dt_tag, dm, vec4):
  //   vec4==true: all offsets are in v4 units (elem >> 2), loops k = 0..3 over vector<4xf32> lanes!
  //   vec4==false: scalar offsets, 1 element per thread!
  auto emit_rnn_impl = [&](const std::string& pfx, int dm, bool v4) {
    // Helper to load/store either scalar or v4
    auto ld_g = [&](const std::string& t, int bi, const std::string& idx, const std::string& dst) {
      if (v4) {
        emit_load_v4_dt(t, dm, bi, idx, dst);
      } else {
        b216::emit_load_f32_dt(out, t, dm, ("%b" + std::to_string(bi) + "_f32").c_str(),
                               ("%b" + std::to_string(bi) + "_i16").c_str(), idx, dst);
      }
    };
    auto st_g = [&](const std::string& t, int bi, const std::string& idx, const std::string& val) {
      if (v4) {
        emit_store_v4_dt(t, dm, bi, idx, val);
      } else {
        b216::emit_store_f32_dt(out, t, dm, ("%b" + std::to_string(bi) + "_f32").c_str(),
                                ("%b" + std::to_string(bi) + "_i16").c_str(), idx, val);
      }
    };
    const char* const fty = v4 ? "vector<4xf32>" : "f32";
    const char* const zc = v4 ? "%z_v4f" : "%z_f";
    auto emit_vop_sig = [&](const std::string& t, const std::string& x, const std::string& y) {
      if (!v4) {
        emit_sig(t, x, y);
      } else {
        for (int k = 0; k < 4; ++k) {
          out << "            %sx" << k << "_" << t << " = spirv.CompositeExtract " << x << "[" << k << " : i32] : vector<4xf32>\n";
          emit_sig(t + "_" + std::to_string(k), "%sx" + std::to_string(k) + "_" + t, "%sy" + std::to_string(k) + "_" + t);
        }
        out << "            " << y << " = spirv.CompositeConstruct %sy0_" << t << ", %sy1_" << t
            << ", %sy2_" << t << ", %sy3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
      }
    };
    auto emit_vop_th = [&](const std::string& t, const std::string& x, const std::string& y) {
      if (!v4) {
        emit_th(t, x, y);
      } else {
        for (int k = 0; k < 4; ++k) {
          out << "            %tx" << k << "_" << t << " = spirv.CompositeExtract " << x << "[" << k << " : i32] : vector<4xf32>\n";
          emit_th(t + "_" + std::to_string(k), "%tx" + std::to_string(k) + "_" + t, "%ty" + std::to_string(k) + "_" + t);
        }
        out << "            " << y << " = spirv.CompositeConstruct %ty0_" << t << ", %ty1_" << t
            << ", %ty2_" << t << ", %ty3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
      }
    };
    auto emit_vop_relu = [&](const std::string& /*t*/, const std::string& x, const std::string& y) {
      out << "            " << y << " = spirv.GL.FMax " << x << ", " << zc << " : " << fty << "\n";
    };
    auto emit_vop_relub = [&](const std::string& t, const std::string& hy, const std::string& gh,
                              const std::string& y) {
      if (!v4) {
        out << "            %rb_" << t << " = spirv.FOrdGreaterThan " << hy << ", %z_f : f32\n"
            << "            " << y << " = spirv.Select %rb_" << t << ", " << gh << ", %z_f : i1, f32\n";
      } else {
        for (int k = 0; k < 4; ++k) {
          const std::string ks = std::to_string(k);
          out << "            %rby" << ks << "_" << t << " = spirv.CompositeExtract " << hy << "[" << k << " : i32] : vector<4xf32>\n"
              << "            %rbg" << ks << "_" << t << " = spirv.CompositeExtract " << gh << "[" << k << " : i32] : vector<4xf32>\n"
              << "            %rbt" << ks << "_" << t << " = spirv.FOrdGreaterThan %rby" << ks << "_" << t << ", %z_f : f32\n"
              << "            %rbo" << ks << "_" << t << " = spirv.Select %rbt" << ks << "_" << t << ", %rbg" << ks << "_" << t << ", %z_f : i1, f32\n";
        }
        out << "            " << y << " = spirv.CompositeConstruct %rbo0_" << t << ", %rbo1_" << t
            << ", %rbo2_" << t << ", %rbo3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
      }
    };
    const char* const onec = v4 ? "%one_v4f" : "%one_f";
    if (v4) {
      out << "        %one_v4f_" << pfx << " = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n";
    }
    const std::string one_s = v4 ? ("%one_v4f_" + pfx) : "%one_f";
    const char* const b_idx[4] = {"%h_i", "%h_1", "%h_2", "%h_3"};
    const char* const v_g[4] = {v4 ? "%v_o0" : "%v_g0", v4 ? "%v_o1" : "%v_g1",
                                v4 ? "%v_o2" : "%v_g2", v4 ? "%v_o3" : "%v_g3"};
    const char* const v_ghs = v4 ? "%v_o4" : "%v_gh";
    const char* const v_gcs = v4 ? "%v_o5" : "%v_gc";
    (void)onec;

    // Dispatch: cm < 4 (LSTM/GRU) vs cm >= 4 (RNN-tanh/RNN-relu)
    out << "        %cm_rnn_" << pfx << " = spirv.UGreaterThanEqual %cm, %c4 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %cm_rnn_" << pfx << ", ^rnn_" << pfx << ", ^lg_" << pfx << "\n"
        // LSTM (0/1) & GRU (2/3)
        << "        ^lg_" << pfx << ":\n"
        << "          %is_gru_" << pfx << " = spirv.UGreaterThanEqual %cm, %c2 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_gru_" << pfx << ", ^gru_" << pfx << ", ^lstm_" << pfx << "\n"
        // LSTM
        << "          ^lstm_" << pfx << ":\n"
        << "            %islf_" << pfx << " = spirv.IEqual %cm, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %islf_" << pfx << ", ^lf_" << pfx << ", ^lb_" << pfx << "\n"
        // Mode 0: LSTM fwd
        << "            ^lf_" << pfx << ":\n";
    const char* const ig_idx[4] = {"%ig_b", "%ig_1", "%ig_2", "%ig_3"};
    const char* const hg_idx[4] = {"%hg_b", "%hg_1", "%hg_2", "%hg_3"};
    const char* const ws_idx[5] = {"%ws_b", "%ws_1", "%ws_2", "%ws_3", "%ws_4"};
    for (int g = 0; g < 4; ++g) {
      const std::string gs = std::to_string(g);
      ld_g("lfi" + gs + "_" + pfx, 3, ig_idx[g], "%lfi" + gs + "_" + pfx);
      ld_g("lfh" + gs + "_" + pfx, 4, hg_idx[g], "%lfh" + gs + "_" + pfx);
      out << "              %lfs" << gs << "_" << pfx << " = spirv.FAdd %lfi" << gs << "_" << pfx
          << ", %lfh" << gs << "_" << pfx << " : " << fty << "\n"
          << "              spirv.Store \"Function\" " << v_g[g] << ", %lfs" << gs << "_" << pfx
          << " : " << fty << "\n";
    }
    ld_g("lfcx_" + pfx, 5, "%h_off", "%lfcx_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_bias, ^lfb_" << pfx << ", ^lfbd_" << pfx << "\n"
        << "              ^lfb_" << pfx << ":\n";
    for (int g = 0; g < 4; ++g) {
      const std::string gs = std::to_string(g);
      ld_g("lfib" + gs + "_" + pfx, 6, b_idx[g], "%lfib" + gs + "_" + pfx);
      ld_g("lfhb" + gs + "_" + pfx, 7, b_idx[g], "%lfhb" + gs + "_" + pfx);
      out << "                %lfba" << gs << "_" << pfx << " = spirv.FAdd %lfib" << gs << "_" << pfx
          << ", %lfhb" << gs << "_" << pfx << " : " << fty << "\n"
          << "                %lfbs" << gs << "_" << pfx << " = spirv.FAdd %lfs" << gs << "_" << pfx
          << ", %lfba" << gs << "_" << pfx << " : " << fty << "\n"
          << "                spirv.Store \"Function\" " << v_g[g] << ", %lfbs" << gs << "_" << pfx
          << " : " << fty << "\n";
    }
    out << "                spirv.Branch ^lfbd_" << pfx << "\n"
        << "              ^lfbd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    for (int g = 0; g < 4; ++g) {
      out << "              %lfx" << g << "_" << pfx << " = spirv.Load \"Function\" " << v_g[g] << " : " << fty << "\n";
    }
    emit_vop_sig("lgi_" + pfx, "%lfx0_" + pfx, "%lgi_" + pfx);
    emit_vop_sig("lgf_" + pfx, "%lfx1_" + pfx, "%lgf_" + pfx);
    emit_vop_th("lgg_" + pfx, "%lfx2_" + pfx, "%lgg_" + pfx);
    emit_vop_sig("lgo_" + pfx, "%lfx3_" + pfx, "%lgo_" + pfx);
    out << "              %lf_fc_" << pfx << " = spirv.FMul %lgf_" << pfx << ", %lfcx_" << pfx << " : " << fty << "\n"
        << "              %lf_cy_" << pfx << " = spirv.GL.Fma %lgi_" << pfx << ", %lgg_" << pfx << ", %lf_fc_" << pfx << " : " << fty << "\n";
    emit_vop_th("lftc_" + pfx, "%lf_cy_" + pfx, "%lf_tc_" + pfx);
    out << "              %lf_hy_" << pfx << " = spirv.FMul %lgo_" << pfx << ", %lf_tc_" << pfx << " : " << fty << "\n";
    st_g("lfhy_" + pfx, 0, "%h_off", "%lf_hy_" + pfx);
    st_g("lfcy_" + pfx, 1, "%h_off", "%lf_cy_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_ws, ^lfw_" << pfx << ", ^lfwd_" << pfx << "\n"
        << "              ^lfw_" << pfx << ":\n";
    st_g("lfw0_" + pfx, 2, ws_idx[0], "%lgi_" + pfx);
    st_g("lfw1_" + pfx, 2, ws_idx[1], "%lgf_" + pfx);
    st_g("lfw2_" + pfx, 2, ws_idx[2], "%lgg_" + pfx);
    st_g("lfw3_" + pfx, 2, ws_idx[3], "%lgo_" + pfx);
    out << "                spirv.Branch ^lfwd_" << pfx << "\n"
        << "              ^lfwd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^ld_" << pfx << "\n"
        // Mode 1: LSTM bwd
        << "            ^lb_" << pfx << ":\n"
        << "              spirv.Store \"Function\" " << v_ghs << ", " << zc << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_gcs << ", " << zc << " : " << fty << "\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_ghy, ^lbgh_" << pfx << ", ^lbghd_" << pfx << "\n"
        << "              ^lbgh_" << pfx << ":\n";
    ld_g("lbgh_" + pfx, 3, "%h_off", "%lbgh_" + pfx);
    out << "                spirv.Store \"Function\" " << v_ghs << ", %lbgh_" << pfx << " : " << fty << "\n"
        << "                spirv.Branch ^lbghd_" << pfx << "\n"
        << "              ^lbghd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_gcy, ^lbgc_" << pfx << ", ^lbgcd_" << pfx << "\n"
        << "              ^lbgc_" << pfx << ":\n";
    ld_g("lbgc_" + pfx, 4, "%h_off", "%lbgc_" + pfx);
    out << "                spirv.Store \"Function\" " << v_gcs << ", %lbgc_" << pfx << " : " << fty << "\n"
        << "                spirv.Branch ^lbgcd_" << pfx << "\n"
        << "              ^lbgcd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    ld_g("lbcx_" + pfx, 5, "%h_off", "%lbcx_" + pfx);
    ld_g("lbcy_" + pfx, 6, "%h_off", "%lbcy_" + pfx);
    ld_g("lbgi_" + pfx, 7, ws_idx[0], "%lbgi_" + pfx);
    ld_g("lbgf_" + pfx, 7, ws_idx[1], "%lbgf_" + pfx);
    ld_g("lbgg_" + pfx, 7, ws_idx[2], "%lbgg_" + pfx);
    ld_g("lbgo_" + pfx, 7, ws_idx[3], "%lbgo_" + pfx);
    emit_vop_th("lbtc_" + pfx, "%lbcy_" + pfx, "%lbtc_" + pfx);
    out << "              %lbghf_" << pfx << " = spirv.Load \"Function\" " << v_ghs << " : " << fty << "\n"
        << "              %lbgcf_" << pfx << " = spirv.Load \"Function\" " << v_gcs << " : " << fty << "\n"
        << "              %lbtc2_" << pfx << " = spirv.FMul %lbtc_" << pfx << ", %lbtc_" << pfx << " : " << fty << "\n"
        << "              %lb1tc2_" << pfx << " = spirv.FSub " << one_s << ", %lbtc2_" << pfx << " : " << fty << "\n"
        << "              %lbomi_" << pfx << " = spirv.FSub " << one_s << ", %lbgi_" << pfx << " : " << fty << "\n"
        << "              %lbomf_" << pfx << " = spirv.FSub " << one_s << ", %lbgf_" << pfx << " : " << fty << "\n"
        << "              %lbomo_" << pfx << " = spirv.FSub " << one_s << ", %lbgo_" << pfx << " : " << fty << "\n"
        << "              %lbgg2_" << pfx << " = spirv.FMul %lbgg_" << pfx << ", %lbgg_" << pfx << " : " << fty << "\n"
        << "              %lb1gg2_" << pfx << " = spirv.FSub " << one_s << ", %lbgg2_" << pfx << " : " << fty << "\n"
        << "              %lbgho_" << pfx << " = spirv.FMul %lbghf_" << pfx << ", %lbgo_" << pfx << " : " << fty << "\n"
        << "              %lbdcy_" << pfx << " = spirv.GL.Fma %lbgho_" << pfx << ", %lb1tc2_" << pfx << ", %lbgcf_" << pfx << " : " << fty << "\n"
        << "              %lbdo0_" << pfx << " = spirv.FMul %lbghf_" << pfx << ", %lbtc_" << pfx << " : " << fty << "\n"
        << "              %lbdo1_" << pfx << " = spirv.FMul %lbdo0_" << pfx << ", %lbgo_" << pfx << " : " << fty << "\n"
        << "              %lbdo_" << pfx << " = spirv.FMul %lbdo1_" << pfx << ", %lbomo_" << pfx << " : " << fty << "\n"
        << "              %lbdi0_" << pfx << " = spirv.FMul %lbdcy_" << pfx << ", %lbgg_" << pfx << " : " << fty << "\n"
        << "              %lbdi1_" << pfx << " = spirv.FMul %lbdi0_" << pfx << ", %lbgi_" << pfx << " : " << fty << "\n"
        << "              %lbdi_" << pfx << " = spirv.FMul %lbdi1_" << pfx << ", %lbomi_" << pfx << " : " << fty << "\n"
        << "              %lbdf0_" << pfx << " = spirv.FMul %lbdcy_" << pfx << ", %lbcx_" << pfx << " : " << fty << "\n"
        << "              %lbdf1_" << pfx << " = spirv.FMul %lbdf0_" << pfx << ", %lbgf_" << pfx << " : " << fty << "\n"
        << "              %lbdf_" << pfx << " = spirv.FMul %lbdf1_" << pfx << ", %lbomf_" << pfx << " : " << fty << "\n"
        << "              %lbdg0_" << pfx << " = spirv.FMul %lbdcy_" << pfx << ", %lbgi_" << pfx << " : " << fty << "\n"
        << "              %lbdg_" << pfx << " = spirv.FMul %lbdg0_" << pfx << ", %lb1gg2_" << pfx << " : " << fty << "\n"
        << "              %lbdcx_" << pfx << " = spirv.FMul %lbdcy_" << pfx << ", %lbgf_" << pfx << " : " << fty << "\n";
    st_g("lbg0_" + pfx, 0, ig_idx[0], "%lbdi_" + pfx);
    st_g("lbg1_" + pfx, 0, ig_idx[1], "%lbdf_" + pfx);
    st_g("lbg2_" + pfx, 0, ig_idx[2], "%lbdg_" + pfx);
    st_g("lbg3_" + pfx, 0, ig_idx[3], "%lbdo_" + pfx);
    st_g("lbcxs_" + pfx, 1, "%h_off", "%lbdcx_" + pfx);
    out << "              spirv.Branch ^ld_" << pfx << "\n"
        << "            ^ld_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^lgd_" << pfx << "\n"
        // GRU (2 = fwd, 3 = bwd)
        << "          ^gru_" << pfx << ":\n"
        << "            %isgf_" << pfx << " = spirv.IEqual %cm, %c2 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %isgf_" << pfx << ", ^gf_" << pfx << ", ^gb_" << pfx << "\n"
        << "            ^gf_" << pfx << ":\n";
    for (int g = 0; g < 3; ++g) {
      const std::string gs = std::to_string(g);
      ld_g("gfi" + gs + "_" + pfx, 3, ig_idx[g], "%gfi" + gs + "_" + pfx);
      ld_g("gfh" + gs + "_" + pfx, 4, hg_idx[g], "%gfh" + gs + "_" + pfx);
    }
    ld_g("gfhx_" + pfx, 5, "%h_off", "%gfhx_" + pfx);
    out << "              %gfs0_" << pfx << " = spirv.FAdd %gfi0_" << pfx << ", %gfh0_" << pfx << " : " << fty << "\n"
        << "              %gfs1_" << pfx << " = spirv.FAdd %gfi1_" << pfx << ", %gfh1_" << pfx << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_g[0] << ", %gfs0_" << pfx << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_g[1] << ", %gfs1_" << pfx << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_g[2] << ", %gfi2_" << pfx << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_g[3] << ", %gfh2_" << pfx << " : " << fty << "\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_bias, ^gfb_" << pfx << ", ^gfbd_" << pfx << "\n"
        << "              ^gfb_" << pfx << ":\n";
    for (int g = 0; g < 3; ++g) {
      const std::string gs = std::to_string(g);
      ld_g("gfib" + gs + "_" + pfx, 6, b_idx[g], "%gfib" + gs + "_" + pfx);
      ld_g("gfhb" + gs + "_" + pfx, 7, b_idx[g], "%gfhb" + gs + "_" + pfx);
    }
    out << "                %gfba0_" << pfx << " = spirv.FAdd %gfib0_" << pfx << ", %gfhb0_" << pfx << " : " << fty << "\n"
        << "                %gfba1_" << pfx << " = spirv.FAdd %gfib1_" << pfx << ", %gfhb1_" << pfx << " : " << fty << "\n"
        << "                %gfg0_" << pfx << " = spirv.FAdd %gfs0_" << pfx << ", %gfba0_" << pfx << " : " << fty << "\n"
        << "                %gfg1_" << pfx << " = spirv.FAdd %gfs1_" << pfx << ", %gfba1_" << pfx << " : " << fty << "\n"
        << "                %gfi2b_" << pfx << " = spirv.FAdd %gfi2_" << pfx << ", %gfib2_" << pfx << " : " << fty << "\n"
        << "                %gfh2b_" << pfx << " = spirv.FAdd %gfh2_" << pfx << ", %gfhb2_" << pfx << " : " << fty << "\n"
        << "                spirv.Store \"Function\" " << v_g[0] << ", %gfg0_" << pfx << " : " << fty << "\n"
        << "                spirv.Store \"Function\" " << v_g[1] << ", %gfg1_" << pfx << " : " << fty << "\n"
        << "                spirv.Store \"Function\" " << v_g[2] << ", %gfi2b_" << pfx << " : " << fty << "\n"
        << "                spirv.Store \"Function\" " << v_g[3] << ", %gfh2b_" << pfx << " : " << fty << "\n"
        << "                spirv.Branch ^gfbd_" << pfx << "\n"
        << "              ^gfbd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %gfx0_" << pfx << " = spirv.Load \"Function\" " << v_g[0] << " : " << fty << "\n"
        << "              %gfx1_" << pfx << " = spirv.Load \"Function\" " << v_g[1] << " : " << fty << "\n"
        << "              %gfix2_" << pfx << " = spirv.Load \"Function\" " << v_g[2] << " : " << fty << "\n"
        << "              %gfhx2_" << pfx << " = spirv.Load \"Function\" " << v_g[3] << " : " << fty << "\n";
    emit_vop_sig("gfr_" + pfx, "%gfx0_" + pfx, "%gfr_" + pfx);
    emit_vop_sig("gfz_" + pfx, "%gfx1_" + pfx, "%gfz_" + pfx);
    out << "              %gfna_" << pfx << " = spirv.GL.Fma %gfr_" << pfx << ", %gfhx2_" << pfx << ", %gfix2_" << pfx << " : " << fty << "\n";
    emit_vop_th("gfn_" + pfx, "%gfna_" + pfx, "%gfn_" + pfx);
    out << "              %gfhmn_" << pfx << " = spirv.FSub %gfhx_" << pfx << ", %gfn_" << pfx << " : " << fty << "\n"
        << "              %gfhy_" << pfx << " = spirv.GL.Fma %gfz_" << pfx << ", %gfhmn_" << pfx << ", %gfn_" << pfx << " : " << fty << "\n";
    st_g("gfhy_" + pfx, 0, "%h_off", "%gfhy_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_ws, ^gfw_" << pfx << ", ^gfwd_" << pfx << "\n"
        << "              ^gfw_" << pfx << ":\n";
    st_g("gfw0_" + pfx, 1, ws_idx[0], "%gfr_" + pfx);
    st_g("gfw1_" + pfx, 1, ws_idx[1], "%gfz_" + pfx);
    st_g("gfw2_" + pfx, 1, ws_idx[2], "%gfn_" + pfx);
    st_g("gfw3_" + pfx, 1, ws_idx[3], "%gfhx_" + pfx);
    st_g("gfw4_" + pfx, 1, ws_idx[4], "%gfhx2_" + pfx);
    out << "                spirv.Branch ^gfwd_" << pfx << "\n"
        << "              ^gfwd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^gd_" << pfx << "\n"
        // Mode 3: GRU bwd
        << "            ^gb_" << pfx << ":\n"
        << "              spirv.Store \"Function\" " << v_ghs << ", " << zc << " : " << fty << "\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_ghy, ^gbgh_" << pfx << ", ^gbghd_" << pfx << "\n"
        << "              ^gbgh_" << pfx << ":\n";
    ld_g("gbgh_" + pfx, 3, "%h_off", "%gbgh_" + pfx);
    out << "                spirv.Store \"Function\" " << v_ghs << ", %gbgh_" << pfx << " : " << fty << "\n"
        << "                spirv.Branch ^gbghd_" << pfx << "\n"
        << "              ^gbghd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
    ld_g("gbr_" + pfx, 4, ws_idx[0], "%gbr_" + pfx);
    ld_g("gbz_" + pfx, 4, ws_idx[1], "%gbz_" + pfx);
    ld_g("gbn_" + pfx, 4, ws_idx[2], "%gbn_" + pfx);
    ld_g("gbhx_" + pfx, 4, ws_idx[3], "%gbhx_" + pfx);
    ld_g("gbhgn_" + pfx, 4, ws_idx[4], "%gbhgn_" + pfx);
    out << "              %gbghf_" << pfx << " = spirv.Load \"Function\" " << v_ghs << " : " << fty << "\n"
        << "              %gbomz_" << pfx << " = spirv.FSub " << one_s << ", %gbz_" << pfx << " : " << fty << "\n"
        << "              %gbomr_" << pfx << " = spirv.FSub " << one_s << ", %gbr_" << pfx << " : " << fty << "\n"
        << "              %gbn2_" << pfx << " = spirv.FMul %gbn_" << pfx << ", %gbn_" << pfx << " : " << fty << "\n"
        << "              %gb1n2_" << pfx << " = spirv.FSub " << one_s << ", %gbn2_" << pfx << " : " << fty << "\n"
        << "              %gbdn0_" << pfx << " = spirv.FMul %gbghf_" << pfx << ", %gbomz_" << pfx << " : " << fty << "\n"
        << "              %gbdn_" << pfx << " = spirv.FMul %gbdn0_" << pfx << ", %gb1n2_" << pfx << " : " << fty << "\n"
        << "              %gbhmn_" << pfx << " = spirv.FSub %gbhx_" << pfx << ", %gbn_" << pfx << " : " << fty << "\n"
        << "              %gbdz0_" << pfx << " = spirv.FMul %gbghf_" << pfx << ", %gbhmn_" << pfx << " : " << fty << "\n"
        << "              %gbdz1_" << pfx << " = spirv.FMul %gbdz0_" << pfx << ", %gbz_" << pfx << " : " << fty << "\n"
        << "              %gbdz_" << pfx << " = spirv.FMul %gbdz1_" << pfx << ", %gbomz_" << pfx << " : " << fty << "\n"
        << "              %gbdr0_" << pfx << " = spirv.FMul %gbdn_" << pfx << ", %gbhgn_" << pfx << " : " << fty << "\n"
        << "              %gbdr1_" << pfx << " = spirv.FMul %gbdr0_" << pfx << ", %gbr_" << pfx << " : " << fty << "\n"
        << "              %gbdr_" << pfx << " = spirv.FMul %gbdr1_" << pfx << ", %gbomr_" << pfx << " : " << fty << "\n"
        << "              %gbdhn_" << pfx << " = spirv.FMul %gbdn_" << pfx << ", %gbr_" << pfx << " : " << fty << "\n"
        << "              %gbdhx_" << pfx << " = spirv.FMul %gbghf_" << pfx << ", %gbz_" << pfx << " : " << fty << "\n";
    st_g("gbi0_" + pfx, 0, ig_idx[0], "%gbdr_" + pfx);
    st_g("gbi1_" + pfx, 0, ig_idx[1], "%gbdz_" + pfx);
    st_g("gbi2_" + pfx, 0, ig_idx[2], "%gbdn_" + pfx);
    st_g("gbh0_" + pfx, 1, hg_idx[0], "%gbdr_" + pfx);
    st_g("gbh1_" + pfx, 1, hg_idx[1], "%gbdz_" + pfx);
    st_g("gbh2_" + pfx, 1, hg_idx[2], "%gbdhn_" + pfx);
    st_g("gbhx_" + pfx, 2, "%h_off", "%gbdhx_" + pfx);
    out << "              spirv.Branch ^gd_" << pfx << "\n"
        << "            ^gd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^lgd_" << pfx << "\n"
        << "          ^lgd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cm_d_" << pfx << "\n"
        // Modes 4..7: RNN-tanh fwd (4), RNN-relu fwd (5), RNN-tanh bwd (6), RNN-relu bwd (7)
        << "        ^rnn_" << pfx << ":\n"
        << "          %is_rb_" << pfx << " = spirv.UGreaterThanEqual %cm, %c6 : i32\n"
        << "          %is_rl_" << pfx << " = spirv.BitwiseAnd %cm, %c1 : i32\n"
        << "          %is_relu_" << pfx << " = spirv.INotEqual %is_rl_" << pfx << ", %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_rb_" << pfx << ", ^rb_" << pfx << ", ^rf_" << pfx << "\n"
        << "          ^rf_" << pfx << ":\n";
    ld_g("rfi_" + pfx, 3, "%ig_b", "%rfi_" + pfx);
    ld_g("rfh_" + pfx, 4, "%hg_b", "%rfh_" + pfx);
    out << "            %rfs_" << pfx << " = spirv.FAdd %rfi_" << pfx << ", %rfh_" << pfx << " : " << fty << "\n"
        << "            spirv.Store \"Function\" " << v_g[0] << ", %rfs_" << pfx << " : " << fty << "\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_bias, ^rfb_" << pfx << ", ^rfbd_" << pfx << "\n"
        << "            ^rfb_" << pfx << ":\n";
    ld_g("rfib_" + pfx, 6, "%h_i", "%rfib_" + pfx);
    ld_g("rfhb_" + pfx, 7, "%h_i", "%rfhb_" + pfx);
    out << "              %rfba_" << pfx << " = spirv.FAdd %rfib_" << pfx << ", %rfhb_" << pfx << " : " << fty << "\n"
        << "              %rfbs_" << pfx << " = spirv.FAdd %rfs_" << pfx << ", %rfba_" << pfx << " : " << fty << "\n"
        << "              spirv.Store \"Function\" " << v_g[0] << ", %rfbs_" << pfx << " : " << fty << "\n"
        << "              spirv.Branch ^rfbd_" << pfx << "\n"
        << "            ^rfbd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %rfx_" << pfx << " = spirv.Load \"Function\" " << v_g[0] << " : " << fty << "\n";
    emit_vop_th("rfth_" + pfx, "%rfx_" + pfx, "%rfth_" + pfx);
    emit_vop_relu("rfrl_" + pfx, "%rfx_" + pfx, "%rfrl_" + pfx);
    out << "            %rfy_" << pfx << " = spirv.Select %is_relu_" << pfx << ", %rfrl_" << pfx << ", %rfth_" << pfx << " : i1, " << fty << "\n";
    st_g("rfy_" + pfx, 0, "%h_off", "%rfy_" + pfx);
    out << "            spirv.Branch ^rd_" << pfx << "\n"
        << "          ^rb_" << pfx << ":\n"
        << "            spirv.Store \"Function\" " << v_ghs << ", " << zc << " : " << fty << "\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_ghy, ^rbgh_" << pfx << ", ^rbghd_" << pfx << "\n"
        << "            ^rbgh_" << pfx << ":\n";
    ld_g("rbgh_" + pfx, 3, "%h_off", "%rbgh_" + pfx);
    out << "              spirv.Store \"Function\" " << v_ghs << ", %rbgh_" << pfx << " : " << fty << "\n"
        << "              spirv.Branch ^rbghd_" << pfx << "\n"
        << "            ^rbghd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    ld_g("rbhy_" + pfx, 4, "%h_off", "%rbhy_" + pfx);
    out << "            %rbghf_" << pfx << " = spirv.Load \"Function\" " << v_ghs << " : " << fty << "\n"
        << "            %rbhy2_" << pfx << " = spirv.FMul %rbhy_" << pfx << ", %rbhy_" << pfx << " : " << fty << "\n"
        << "            %rb1h2_" << pfx << " = spirv.FSub " << one_s << ", %rbhy2_" << pfx << " : " << fty << "\n"
        << "            %rbth_" << pfx << " = spirv.FMul %rbghf_" << pfx << ", %rb1h2_" << pfx << " : " << fty << "\n";
    emit_vop_relub("rbrl_" + pfx, "%rbhy_" + pfx, "%rbghf_" + pfx, "%rbrl_" + pfx);
    out << "            %rbo_" << pfx << " = spirv.Select %is_relu_" << pfx << ", %rbrl_" << pfx << ", %rbth_" << pfx << " : i1, " << fty << "\n";
    st_g("rbo_" + pfx, 0, "%ig_b", "%rbo_" + pfx);
    out << "            spirv.Branch ^rd_" << pfx << "\n"
        << "          ^rd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cm_d_" << pfx << "\n"
        << "        ^cm_d_" << pfx << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eff_sh = spirv.Select %vec4_ok, %c2, %c0 : i1, i32\n"
      << "      %H_u = spirv.ShiftRightLogical %H_in, %eff_sh : i32, i32\n"
      << "      %igs_u = spirv.ShiftRightLogical %ig_st0, %eff_sh : i32, i32\n"
      << "      %hgs_u = spirv.ShiftRightLogical %hg_st0, %eff_sh : i32, i32\n"
      << "      %hs_u = spirv.ShiftRightLogical %h_st0, %eff_sh : i32, i32\n"
      << "      %wss_u = spirv.ShiftRightLogical %ws_st0, %eff_sh : i32, i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_b1, ^bi_1, ^bi_n\n"
      << "      ^bi_1:\n"
      << "        spirv.Store \"Function\" %v_q, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_r, %gidx : i32\n"
      << "        spirv.Branch ^bi_d\n"
      << "      ^bi_n:\n";
  b216::emit_divmod_fast(out, "bh", "%gidx", "%H_u", "%bh_b", "%bh_h");
  out << "        spirv.Store \"Function\" %v_q, %bh_b : i32\n"
      << "        spirv.Store \"Function\" %v_r, %bh_h : i32\n"
      << "        spirv.Branch ^bi_d\n"
      << "      ^bi_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %b_i = spirv.Load \"Function\" %v_q : i32\n"
      << "      %h_i = spirv.Load \"Function\" %v_r : i32\n"
      << "      %h_1 = spirv.IAdd %h_i, %H_u : i32\n"
      << "      %h_2 = spirv.IAdd %h_1, %H_u : i32\n"
      << "      %h_3 = spirv.IAdd %h_2, %H_u : i32\n"
      << "      %ig_r = spirv.IMul %b_i, %igs_u : i32\n"
      << "      %ig_b = spirv.IAdd %ig_r, %h_i : i32\n"
      << "      %ig_1 = spirv.IAdd %ig_b, %H_u : i32\n"
      << "      %ig_2 = spirv.IAdd %ig_1, %H_u : i32\n"
      << "      %ig_3 = spirv.IAdd %ig_2, %H_u : i32\n"
      << "      %hg_r = spirv.IMul %b_i, %hgs_u : i32\n"
      << "      %hg_b = spirv.IAdd %hg_r, %h_i : i32\n"
      << "      %hg_1 = spirv.IAdd %hg_b, %H_u : i32\n"
      << "      %hg_2 = spirv.IAdd %hg_1, %H_u : i32\n"
      << "      %hg_3 = spirv.IAdd %hg_2, %H_u : i32\n"
      << "      %h_r = spirv.IMul %b_i, %hs_u : i32\n"
      << "      %h_off = spirv.IAdd %h_r, %h_i : i32\n"
      << "      %ws_r = spirv.IMul %b_i, %wss_u : i32\n"
      << "      %ws_b = spirv.IAdd %ws_r, %h_i : i32\n"
      << "      %ws_1 = spirv.IAdd %ws_b, %H_u : i32\n"
      << "      %ws_2 = spirv.IAdd %ws_1, %H_u : i32\n"
      << "      %ws_3 = spirv.IAdd %ws_2, %H_u : i32\n"
      << "      %ws_4 = spirv.IAdd %ws_3, %H_u : i32\n"
      << "      %is_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %is_bf16 = spirv.IEqual %dt, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vec4_ok, ^path_v4, ^path_sc\n"
      << "      ^path_v4:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_f32, ^v4_f32, ^v4_16\n"
      << "        ^v4_f32:\n";
  emit_rnn_impl("v4f", 0, true);
  out << "          spirv.Branch ^v4_d\n"
      << "        ^v4_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_bf16, ^v4_bf, ^v4_f16\n"
      << "          ^v4_bf:\n";
  emit_rnn_impl("v4b", 1, true);
  out << "            spirv.Branch ^v4_16d\n"
      << "          ^v4_f16:\n";
  emit_rnn_impl("v4h", 2, true);
  out << "            spirv.Branch ^v4_16d\n"
      << "          ^v4_16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4_d\n"
      << "        ^v4_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_d\n"
      << "      ^path_sc:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_f32, ^sc_f32, ^sc_16\n"
      << "        ^sc_f32:\n";
  emit_rnn_impl("scf", 0, false);
  out << "          spirv.Branch ^sc_d\n"
      << "        ^sc_16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_bf16, ^sc_bf, ^sc_f16\n"
      << "          ^sc_bf:\n";
  emit_rnn_impl("scb", 1, false);
  out << "            spirv.Branch ^sc_16d\n"
      << "          ^sc_f16:\n";
  emit_rnn_impl("sch", 2, false);
  out << "            spirv.Branch ^sc_16d\n"
      << "          ^sc_16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sc_d\n"
      << "        ^sc_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^top_d\n"
      << "      ^top_d:\n"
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
    out << ", @arg" << i << "_f32, @arg" << i << "_i16, @arg" << i << "_v4f, @arg" << i << "_v2i";
  }
  for (std::size_t i = 8U; i < 16U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// NEW KERNEL #216: `metaflux_general_lpnorm_lds`
//   11 params = 2 SSBO (arg0 W dst, arg1 R src) + 9 PushConstant (36 B),
//   64 B LDS (`@shRed[16 x f32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//   Retires monolithic `general-lpnorm-f32` (removing global atomics & Int64!) across
//   p = 2, 1, +inf, -inf, 0, general_p; f32/bf16/f16; row_wg + 2-stage multi-WG + strided_inner!
// =============================================================================
std::string build_b216_lpnorm_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgRed = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";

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
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n";
  for (std::size_t i = 2U; i < 11U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_val = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_pinf_b = spirv.Constant 2139095040 : i32\n"
      << "    %pinf_f = spirv.Bitcast %c_pinf_b : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n";
  const char* const pnames[9] = {"rows", "cols", "flags", "row_st", "dst_st",
                                 "src_off", "dst_off", "p_bits", "invp_bits"};
  for (std::size_t i = 0U; i < 9U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 2U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %p_f = spirv.Bitcast %p_bits : i32 to f32\n"
      << "    %invp_f = spirv.Bitcast %invp_bits : i32 to f32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %pk_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %pk = spirv.BitwiseAnd %pk_s, %c7 : i32\n"
      << "    %sm_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %sub_m = spirv.BitwiseAnd %sm_s, %c3 : i32\n"
      << "    %vk_m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vk_m, %c0 : i32\n"
      << "    %od_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %out_dt = spirv.INotEqual %od_m, %c0 : i32\n"
      << "    %nr_m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %no_root = spirv.INotEqual %nr_m, %c0 : i32\n"
      << "    %is_l2 = spirv.IEqual %pk, %c0 : i32\n"
      << "    %is_l1 = spirv.IEqual %pk, %c1 : i32\n"
      << "    %is_linf = spirv.IEqual %pk, %c2 : i32\n"
      << "    %is_lninf = spirv.IEqual %pk, %c3 : i32\n"
      << "    %is_l0 = spirv.IEqual %pk, %c4 : i32\n"
      << "    %is_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %is_bf16 = spirv.IEqual %dt, %c1 : i32\n"
      << "    %acc_init = spirv.Select %is_lninf, %pinf_f, %z_f : i1, f32\n";

  // Helper: safe pow(a >= 0, e) with exact 0 / Inf / NaN handling
  auto emit_safe_pow = [&](const std::string& t, const std::string& a, const std::string& e,
                           const std::string& res) {
    out << "            %sp_an_" << t << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
        << "            %sp_az_" << t << " = spirv.FOrdEqual " << a << ", %z_f : f32\n"
        << "            %sp_ai_" << t << " = spirv.FOrdEqual " << a << ", %pinf_f : f32\n"
        << "            %sp_ep_" << t << " = spirv.FOrdGreaterThan " << e << ", %z_f : f32\n"
        << "            %sp_ez_" << t << " = spirv.FOrdEqual " << e << ", %z_f : f32\n"
        << "            %sp_as_" << t << " = spirv.LogicalOr %sp_az_" << t << ", %sp_ai_" << t << " : i1\n"
        << "            %sp_as2_" << t << " = spirv.LogicalOr %sp_as_" << t << ", %sp_an_" << t << " : i1\n"
        << "            %sp_safe_" << t << " = spirv.Select %sp_as2_" << t << ", %one_f, " << a << " : i1, f32\n"
        << "            %sp_pv_" << t << " = spirv.GL.Pow %sp_safe_" << t << ", " << e << " : f32\n"
        << "            %sp_zv0_" << t << " = spirv.Select %sp_ep_" << t << ", %z_f, %pinf_f : i1, f32\n"
        << "            %sp_zv_" << t << " = spirv.Select %sp_ez_" << t << ", %one_f, %sp_zv0_" << t << " : i1, f32\n"
        << "            %sp_iv0_" << t << " = spirv.Select %sp_ep_" << t << ", %pinf_f, %z_f : i1, f32\n"
        << "            %sp_iv_" << t << " = spirv.Select %sp_ez_" << t << ", %one_f, %sp_iv0_" << t << " : i1, f32\n"
        << "            %sp_r0_" << t << " = spirv.Select %sp_az_" << t << ", %sp_zv_" << t << ", %sp_pv_" << t << " : i1, f32\n"
        << "            %sp_r1_" << t << " = spirv.Select %sp_ai_" << t << ", %sp_iv_" << t << ", %sp_r0_" << t << " : i1, f32\n"
        << "            " << res << " = spirv.Select %sp_an_" << t << ", " << a << ", %sp_r1_" << t << " : i1, f32\n";
  };

  // Helper: combine two accumulators according to pk (sum for 0/1/4/5, nan_max for 2, nan_min for 3)
  auto emit_comb = [&](const std::string& t, const std::string& a, const std::string& b,
                       const std::string& out_v) {
    out << "            %cs_" << t << " = spirv.FAdd " << a << ", " << b << " : f32\n";
    b216::emit_nan_max(out, t + "_mx", a, b, "%cmx_" + t);
    b216::emit_nan_min(out, t + "_mn", a, b, "%cmn_" + t);
    out << "            %c0_" << t << " = spirv.Select %is_lninf, %cmn_" << t << ", %cs_" << t << " : i1, f32\n"
        << "            " << out_v << " = spirv.Select %is_linf, %cmx_" << t << ", %c0_" << t << " : i1, f32\n";
  };

  // Helper: fold 1 raw element x into %v_acc for the active p_kind
  auto emit_fold_x = [&](const std::string& t, const std::string& x_ssa) {
    out << "            %fx_a_" << t << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
        << "            %fx_ac_" << t << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "            %fx_l2_" << t << " = spirv.GL.Fma " << x_ssa << ", " << x_ssa << ", %fx_ac_" << t << " : f32\n"
        << "            %fx_l1_" << t << " = spirv.FAdd %fx_ac_" << t << ", %fx_a_" << t << " : f32\n";
    b216::emit_nan_max(out, t + "_mx", "%fx_ac_" + t, "%fx_a_" + t, "%fx_mx_" + t);
    b216::emit_nan_min(out, t + "_mn", "%fx_ac_" + t, "%fx_a_" + t, "%fx_mn_" + t);
    out << "            %fx_nz_" << t << " = spirv.FUnordNotEqual " << x_ssa << ", %z_f : f32\n"
        << "            %fx_1_" << t << " = spirv.Select %fx_nz_" << t << ", %one_f, %z_f : i1, f32\n"
        << "            %fx_l0_" << t << " = spirv.FAdd %fx_ac_" << t << ", %fx_1_" << t << " : f32\n"
        << "            %fx_gp_" << t << " = spirv.IEqual %pk, %c5 : i32\n"
        << "            spirv.Store \"Function\" %v_val, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fx_gp_" << t << ", ^fxgp_" << t << ", ^fxgd_" << t << "\n"
        << "            ^fxgp_" << t << ":\n";
    emit_safe_pow(t + "_p", "%fx_a_" + t, "%p_f", "%fx_pw_" + t);
    out << "              %fx_gpv_" << t << " = spirv.FAdd %fx_ac_" << t << ", %fx_pw_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_val, %fx_gpv_" << t << " : f32\n"
        << "              spirv.Branch ^fxgd_" << t << "\n"
        << "            ^fxgd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %fx_gpl_" << t << " = spirv.Load \"Function\" %v_val : f32\n"
        << "            %fx_s0_" << t << " = spirv.Select %is_l0, %fx_l0_" << t << ", %fx_gpl_" << t << " : i1, f32\n"
        << "            %fx_s1_" << t << " = spirv.Select %is_lninf, %fx_mn_" << t << ", %fx_s0_" << t << " : i1, f32\n"
        << "            %fx_s2_" << t << " = spirv.Select %is_linf, %fx_mx_" << t << ", %fx_s1_" << t << " : i1, f32\n"
        << "            %fx_s3_" << t << " = spirv.Select %is_l1, %fx_l1_" << t << ", %fx_s2_" << t << " : i1, f32\n"
        << "            %fx_sn_" << t << " = spirv.Select %is_l2, %fx_l2_" << t << ", %fx_s3_" << t << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_acc, %fx_sn_" << t << " : f32\n";
  };

  // Fast specialized fold for L2 / L1 / Linf / L-inf on a vector of N floats (no general_p branch!)
  auto emit_fold_vec_fast = [&](const std::string& t, const std::string* e, int count) {
    out << "            %fvf_gp_" << t << " = spirv.UGreaterThanEqual %pk, %c4 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fvf_gp_" << t << ", ^fvfg_" << t << ", ^fvff_" << t << "\n"
        << "            ^fvff_" << t << ":\n"
        << "              %fvf_c_" << t << " = spirv.Load \"Function\" %v_acc : f32\n";
    std::string l2c = "%fvf_c_" + t, l1c = "%fvf_c_" + t, mxc = "%fvf_c_" + t, mnc = "%fvf_c_" + t;
    for (int k = 0; k < count; ++k) {
      const std::string ks = t + "_" + std::to_string(k);
      out << "              %fa_" << ks << " = spirv.GL.FAbs " << e[k] << " : f32\n"
          << "              %fl2_" << ks << " = spirv.GL.Fma " << e[k] << ", " << e[k] << ", " << l2c << " : f32\n"
          << "              %fl1_" << ks << " = spirv.FAdd " << l1c << ", %fa_" << ks << " : f32\n";
      b216::emit_nan_max(out, ks + "_mx", mxc, "%fa_" + ks, "%fmx_" + ks);
      b216::emit_nan_min(out, ks + "_mn", mnc, "%fa_" + ks, "%fmn_" + ks);
      l2c = "%fl2_" + ks;
      l1c = "%fl1_" + ks;
      mxc = "%fmx_" + ks;
      mnc = "%fmn_" + ks;
    }
    out << "              %fs1_" << t << " = spirv.Select %is_lninf, " << mnc << ", " << mxc << " : i1, f32\n"
        << "              %fs2_" << t << " = spirv.Select %is_l1, " << l1c << ", %fs1_" << t << " : i1, f32\n"
        << "              %fs3_" << t << " = spirv.Select %is_l2, " << l2c << ", %fs2_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_acc, %fs3_" << t << " : f32\n"
        << "              spirv.Branch ^fvfd_" << t << "\n"
        << "            ^fvfg_" << t << ":\n";
    for (int k = 0; k < count; ++k) {
      emit_fold_x(t + "_g" + std::to_string(k), e[k]);
    }
    out << "              spirv.Branch ^fvfd_" << t << "\n"
        << "            ^fvfd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: load scalar element of dt (0=f32, 1=bf16, 2=f16) from arg1 at `idx` into %v_val
  auto emit_ld_dt_any = [&](const std::string& t, const std::string& idx) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_f32, ^ldf_" << t << ", ^ld16_" << t << "\n"
        << "            ^ldf_" << t << ":\n";
    b216::emit_load_f32_dt(out, t + "_0", 0, "%b1_f32", "%b1_i16", idx, "%lv0_" + t);
    out << "              spirv.Store \"Function\" %v_val, %lv0_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ld16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain %b1_i16[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh16_" << t << " : i16 to f16\n"
        << "              %lff_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lv16_" << t << " = spirv.Select %is_bf16, %lbf_" << t << ", %lff_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_val, %lv16_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: store final value `fv` to arg0 at `idx` (f32 if !out_dt || is_f32, else bf16/f16)
  auto emit_st_dst = [&](const std::string& t, const std::string& idx, const std::string& fv) {
    out << "            %st16_" << t << " = spirv.LogicalAnd %out_dt, %not_f32 : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %st16_" << t << ", ^st16b_" << t << ", ^st32b_" << t << "\n"
        << "            ^st16b_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_bf16, ^stbf_" << t << ", ^stf16_" << t << "\n"
        << "              ^stbf_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_b", 1, "%b0_f32", "%b0_i16", idx, fv);
    out << "                spirv.Branch ^st16d_" << t << "\n"
        << "              ^stf16_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_h", 2, "%b0_f32", "%b0_i16", idx, fv);
    out << "                spirv.Branch ^st16d_" << t << "\n"
        << "              ^st16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^std_" << t << "\n"
        << "            ^st32b_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_f", 0, "%b0_f32", "%b0_i16", idx, fv);
    out << "              spirv.Branch ^std_" << t << "\n"
        << "            ^std_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: WG reduction of %v_acc using emit_comb (Wave32/64 portable!)
  auto emit_wg_comb_p = [&](const std::string& t, const std::string& in_v,
                            const std::string& out_v) {
    out << "            %wm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
        << "            %w64s_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_v
        << ", %wm32_" << t << " : f32, i32\n";
    emit_comb(t + "_64", in_v, "%w64s_" + t, "%w64c_" + t);
    out << "            %w0_" << t << " = spirv.Select %is64, %w64c_" << t << ", " << in_v
        << " : i1, f32\n";
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cur = "%w0_" + t;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = t + "_s" + std::to_string(s);
      out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
          << ", " << masks[s] << " : f32, i32\n";
      emit_comb(sp, cur, "%" + sp + "_sh", "%" + sp + "_nx");
      cur = "%" + sp + "_nx";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ln0, ^ws_" << t << ", ^we_" << t << "\n"
        << "            ^ws_" << t << ":\n"
        << "              %wp_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %wp_" << t << ", " << cur << " : f32\n"
        << "              spirv.Branch ^we_" << t << "\n"
        << "            ^we_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %rp" << w << "_" << t << " = spirv.AccessChain %shRed[%c" << w << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %rv" << w << "_" << t << " = spirv.Load \"Workgroup\" %rp" << w << "_" << t << " : f32\n";
    }
    emit_comb(t + "_01", "%rv0_" + t, "%rv1_" + t, "%r01_" + t);
    emit_comb(t + "_23", "%rv2_" + t, "%rv3_" + t, "%r23_" + t);
    emit_comb(t + "_03", "%r01_" + t, "%r23_" + t, "%r03_" + t);
    out << "            " << out_v << " = spirv.Select %is64, %r01_" << t << ", %r03_" << t << " : i1, f32\n";
  };

  // Helper: apply final root (sqrt for L2, pow(inv_p) for general_p; handle empty len==0 -> 0.0f)
  auto emit_finalize = [&](const std::string& t, const std::string& raw_acc,
                           const std::string& len_ssa, const std::string& out_res) {
    out << "            %fn_em_" << t << " = spirv.IEqual " << len_ssa << ", %c0 : i32\n"
        << "            %fn_sq_" << t << " = spirv.GL.Sqrt " << raw_acc << " : f32\n"
        << "            %fn_gp_" << t << " = spirv.IEqual %pk, %c5 : i32\n"
        << "            spirv.Store \"Function\" %v_val, " << raw_acc << " : f32\n"
        << "            %fn_dor_" << t << " = spirv.LogicalNot %no_root : i1\n"
        << "            %fn_dgp_" << t << " = spirv.LogicalAnd %fn_gp_" << t << ", %fn_dor_" << t << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fn_dgp_" << t << ", ^fngp_" << t << ", ^fngd_" << t << "\n"
        << "            ^fngp_" << t << ":\n";
    emit_safe_pow(t + "_ip", raw_acc, "%invp_f", "%fn_ip_" + t);
    out << "              spirv.Store \"Function\" %v_val, %fn_ip_" << t << " : f32\n"
        << "              spirv.Branch ^fngd_" << t << "\n"
        << "            ^fngd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %fn_gpl_" << t << " = spirv.Load \"Function\" %v_val : f32\n"
        << "            %fn_l2v_" << t << " = spirv.Select %no_root, " << raw_acc << ", %fn_sq_" << t << " : i1, f32\n"
        << "            %fn_v0_" << t << " = spirv.Select %is_l2, %fn_l2v_" << t << ", %fn_gpl_" << t << " : i1, f32\n"
        << "            " << out_res << " = spirv.Select %fn_em_" << t << ", %z_f, %fn_v0_" << t << " : i1, f32\n";
  };

  // Helper: scan contiguous slice [base .. base + len - 1] with 2x-pipelined 16B loads when vec_ok!
  auto emit_scan_contig = [&](const std::string& t, const std::string& base_s,
                              const std::string& len_s) {
    out << "            spirv.Store \"Function\" %v_acc, %acc_init : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %vec_ok, ^scv_" << t << ", ^scs_" << t << "\n"
        << "            ^scv_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_f32, ^scvf_" << t << ", ^scv16_" << t << "\n"
        // F32 16B v4f 2x-pipelined scan + tail
        << "              ^scvf_" << t << ":\n"
        << "                %nv4_" << t << " = spirv.ShiftRightLogical " << len_s << ", %c2 : i32, i32\n"
        << "                %bv4_" << t << " = spirv.ShiftRightLogical " << base_s << ", %c2 : i32, i32\n"
        << "                %gt4_" << t << " = spirv.UGreaterThan %nv4_" << t << ", %c128 : i32\n"
        << "                %nm4_" << t << " = spirv.ISub %nv4_" << t << ", %c128 : i32\n"
        << "                %lm4_" << t << " = spirv.Select %gt4_" << t << ", %nm4_" << t << ", %c0 : i1, i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^sfq_h_" << t << "\n"
        << "                ^sfq_h_" << t << ":\n"
        << "                  %sfq_j_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %sfq_lt_" << t << " = spirv.ULessThan %sfq_j_" << t << ", %lm4_" << t << " : i32\n"
        << "                  spirv.BranchConditional %sfq_lt_" << t << ", ^sfq_b_" << t << ", ^sfq_e_" << t << "\n"
        << "                ^sfq_b_" << t << ":\n"
        << "                  %sfq_j1_" << t << " = spirv.IAdd %sfq_j_" << t << ", %c128 : i32\n"
        << "                  %sfq_g0_" << t << " = spirv.IAdd %bv4_" << t << ", %sfq_j_" << t << " : i32\n"
        << "                  %sfq_g1_" << t << " = spirv.IAdd %bv4_" << t << ", %sfq_j1_" << t << " : i32\n"
        << "                  %sfq_p0_" << t << " = spirv.AccessChain %b1_v4f[%c0, %sfq_g0_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %sfq_p1_" << t << " = spirv.AccessChain %b1_v4f[%c0, %sfq_g1_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %sfq_v0_" << t << " = spirv.Load \"StorageBuffer\" %sfq_p0_" << t << " : vector<4xf32>\n"
        << "                  %sfq_v1_" << t << " = spirv.Load \"StorageBuffer\" %sfq_p1_" << t << " : vector<4xf32>\n";
    std::string e8[8];
    for (int k = 0; k < 4; ++k) {
      e8[k] = "%sfqe" + std::to_string(k) + "_" + t;
      e8[k + 4] = "%sfqe" + std::to_string(k + 4) + "_" + t;
      out << "                  " << e8[k] << " = spirv.CompositeExtract %sfq_v0_" << t << "[" << k << " : i32] : vector<4xf32>\n"
          << "                  " << e8[k + 4] << " = spirv.CompositeExtract %sfq_v1_" << t << "[" << k << " : i32] : vector<4xf32>\n";
    }
    emit_fold_vec_fast(t + "_fq", e8, 8);
    out << "                  spirv.Branch ^sfq_c_" << t << "\n"
        << "                ^sfq_c_" << t << ":\n"
        << "                  %sfq_jn_" << t << " = spirv.IAdd %sfq_j_" << t << ", %c256 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %sfq_jn_" << t << " : i32\n"
        << "                  spirv.Branch ^sfq_h_" << t << "\n"
        << "                ^sfq_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %sft_j_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %sft_lt_" << t << " = spirv.ULessThan %sft_j_" << t << ", %nv4_" << t << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %sft_lt_" << t << ", ^sft_b_" << t << ", ^sft_e_" << t << "\n"
        << "                ^sft_b_" << t << ":\n"
        << "                  %sft_g_" << t << " = spirv.IAdd %bv4_" << t << ", %sft_j_" << t << " : i32\n"
        << "                  %sft_p_" << t << " = spirv.AccessChain %b1_v4f[%c0, %sft_g_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %sft_v_" << t << " = spirv.Load \"StorageBuffer\" %sft_p_" << t << " : vector<4xf32>\n";
    std::string e4[4];
    for (int k = 0; k < 4; ++k) {
      e4[k] = "%sfte" + std::to_string(k) + "_" + t;
      out << "                  " << e4[k] << " = spirv.CompositeExtract %sft_v_" << t << "[" << k << " : i32] : vector<4xf32>\n";
    }
    emit_fold_vec_fast(t + "_ft", e4, 4);
    out << "                  spirv.Branch ^sft_e_" << t << "\n"
        << "                ^sft_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        // Scalar tail (len & 3)
        << "                %ft_b_" << t << " = spirv.ShiftLeftLogical %nv4_" << t << ", %c2 : i32, i32\n"
        << "                %ft_i_" << t << " = spirv.IAdd %ft_b_" << t << ", %tid : i32\n"
        << "                %ft_ok_" << t << " = spirv.ULessThan %ft_i_" << t << ", " << len_s << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %ft_ok_" << t << ", ^ftt_b_" << t << ", ^ftt_e_" << t << "\n"
        << "                ^ftt_b_" << t << ":\n"
        << "                  %ft_gi_" << t << " = spirv.IAdd " << base_s << ", %ft_i_" << t << " : i32\n";
    b216::emit_load_f32_dt(out, t + "_ftx", 0, "%b1_f32", "%b1_i16", "%ft_gi_" + t, "%ft_x_" + t);
    emit_fold_x(t + "_ftf", "%ft_x_" + t);
    out << "                  spirv.Branch ^ftt_e_" << t << "\n"
        << "                ^ftt_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^scvd_" << t << "\n"
        // 16b 16B v4i (8x16b) scan + tail
        << "              ^scv16_" << t << ":\n"
        << "                %nv8_" << t << " = spirv.ShiftRightLogical " << len_s << ", %c3 : i32, i32\n"
        << "                %bv8_" << t << " = spirv.ShiftRightLogical " << base_s << ", %c3 : i32, i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^s16_h_" << t << "\n"
        << "                ^s16_h_" << t << ":\n"
        << "                  %s16_j_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %s16_lt_" << t << " = spirv.ULessThan %s16_j_" << t << ", %nv8_" << t << " : i32\n"
        << "                  spirv.BranchConditional %s16_lt_" << t << ", ^s16_b_" << t << ", ^s16_e_" << t << "\n"
        << "                ^s16_b_" << t << ":\n"
        << "                  %s16_g_" << t << " = spirv.IAdd %bv8_" << t << ", %s16_j_" << t << " : i32\n"
        << "                  %s16_p_" << t << " = spirv.AccessChain %b1_v4i[%c0, %s16_g_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %s16_v_" << t << " = spirv.Load \"StorageBuffer\" %s16_p_" << t << " : vector<4xi32>\n";
    std::string h8[8];
    for (int w = 0; w < 4; ++w) {
      const std::string ws = t + "_w" + std::to_string(w);
      out << "                  %sw_" << ws << " = spirv.CompositeExtract %s16_v_" << t << "[" << w << " : i32] : vector<4xi32>\n";
      b216::emit_unpack_i32_2f(out, ws + "_b", 1, "%sw_" + ws, "%sbf0_" + ws, "%sbf1_" + ws);
      b216::emit_unpack_i32_2f(out, ws + "_h", 2, "%sw_" + ws, "%sfh0_" + ws, "%sfh1_" + ws);
      h8[w * 2] = "%s16e" + std::to_string(w * 2) + "_" + t;
      h8[w * 2 + 1] = "%s16e" + std::to_string(w * 2 + 1) + "_" + t;
      out << "                  " << h8[w * 2] << " = spirv.Select %is_bf16, %sbf0_" << ws << ", %sfh0_" << ws << " : i1, f32\n"
          << "                  " << h8[w * 2 + 1] << " = spirv.Select %is_bf16, %sbf1_" << ws << ", %sfh1_" << ws << " : i1, f32\n";
    }
    emit_fold_vec_fast(t + "_16", h8, 8);
    out << "                  spirv.Branch ^s16_c_" << t << "\n"
        << "                ^s16_c_" << t << ":\n"
        << "                  %s16_jn_" << t << " = spirv.IAdd %s16_j_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %s16_jn_" << t << " : i32\n"
        << "                  spirv.Branch ^s16_h_" << t << "\n"
        << "                ^s16_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        // Scalar tail (len & 7)
        << "                %ht_b_" << t << " = spirv.ShiftLeftLogical %nv8_" << t << ", %c3 : i32, i32\n"
        << "                %ht_i_" << t << " = spirv.IAdd %ht_b_" << t << ", %tid : i32\n"
        << "                %ht_ok_" << t << " = spirv.ULessThan %ht_i_" << t << ", " << len_s << " : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %ht_ok_" << t << ", ^htt_b_" << t << ", ^htt_e_" << t << "\n"
        << "                ^htt_b_" << t << ":\n"
        << "                  %ht_gi_" << t << " = spirv.IAdd " << base_s << ", %ht_i_" << t << " : i32\n";
    emit_ld_dt_any(t + "_ht", "%ht_gi_" + t);
    out << "                  %ht_x_" << t << " = spirv.Load \"Function\" %v_val : f32\n";
    emit_fold_x(t + "_htf", "%ht_x_" + t);
    out << "                  spirv.Branch ^htt_e_" << t << "\n"
        << "                ^htt_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^scvd_" << t << "\n"
        << "              ^scvd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^scd_" << t << "\n"
        // Scalar scan
        << "            ^scs_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^ssc_h_" << t << "\n"
        << "              ^ssc_h_" << t << ":\n"
        << "                %ssc_j_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %ssc_lt_" << t << " = spirv.ULessThan %ssc_j_" << t << ", " << len_s << " : i32\n"
        << "                spirv.BranchConditional %ssc_lt_" << t << ", ^ssc_b_" << t << ", ^ssc_e_" << t << "\n"
        << "              ^ssc_b_" << t << ":\n"
        << "                %ssc_gi_" << t << " = spirv.IAdd " << base_s << ", %ssc_j_" << t << " : i32\n";
    emit_ld_dt_any(t + "_sc", "%ssc_gi_" + t);
    out << "                %ssc_x_" << t << " = spirv.Load \"Function\" %v_val : f32\n";
    emit_fold_x(t + "_scf", "%ssc_x_" + t);
    out << "                spirv.Branch ^ssc_c_" << t << "\n"
        << "              ^ssc_c_" << t << ":\n"
        << "                %ssc_jn_" << t << " = spirv.IAdd %ssc_j_" << t << ", %c128 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %ssc_jn_" << t << " : i32\n"
        << "                spirv.Branch ^ssc_h_" << t << "\n"
        << "              ^ssc_e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^scd_" << t << "\n"
        << "            ^scd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %not_f32 = spirv.LogicalNot %is_f32 : i1\n"
      << "    %is_s01 = spirv.ULessThan %sub_m, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s01, ^sub01, ^sub23\n"
      // sub_mode 0 (row_wg) & sub_mode 1 (multi_wg_tile)
      << "    ^sub01:\n"
      << "      %is_s0 = spirv.IEqual %sub_m, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s0, ^m0, ^m1\n"
      << "      ^m0:\n"
      << "        %m0_ok = spirv.ULessThan %wid, %rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m0_ok, ^m0_g, ^m0_d\n"
      << "        ^m0_g:\n"
      << "          %m0_rsz = spirv.IEqual %row_st, %c0 : i32\n"
      << "          %m0_rs = spirv.Select %m0_rsz, %cols, %row_st : i1, i32\n"
      << "          %m0_dsz = spirv.IEqual %dst_st, %c0 : i32\n"
      << "          %m0_ds = spirv.Select %m0_dsz, %c1, %dst_st : i1, i32\n"
      << "          %m0_ro = spirv.IMul %wid, %m0_rs : i32\n"
      << "          %m0_sb = spirv.IAdd %src_off, %m0_ro : i32\n";
  emit_scan_contig("m0", "%m0_sb", "%cols");
  out << "          %m0_ta = spirv.Load \"Function\" %v_acc : f32\n";
  emit_wg_comb_p("m0w", "%m0_ta", "%m0_wa");
  emit_finalize("m0f", "%m0_wa", "%cols", "%m0_res");
  out << "          %m0_t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m0_t0, ^m0_st, ^m0_sd\n"
      << "          ^m0_st:\n"
      << "            %m0_do = spirv.IMul %wid, %m0_ds : i32\n"
      << "            %m0_di = spirv.IAdd %dst_off, %m0_do : i32\n";
  emit_st_dst("m0s", "%m0_di", "%m0_res");
  out << "            spirv.Branch ^m0_sd\n"
      << "          ^m0_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m0_d\n"
      << "        ^m0_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s01_d\n"
      // sub_mode 1: multi_wg_tile (rows=total N, cols=tile_elems) -> writes raw f32 partial!
      << "      ^m1:\n"
      << "        %m1_st = spirv.IMul %wid, %cols : i32\n"
      << "        %m1_ok = spirv.ULessThan %m1_st, %rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m1_ok, ^m1_g, ^m1_d\n"
      << "        ^m1_g:\n"
      << "          %m1_rem = spirv.ISub %rows, %m1_st : i32\n"
      << "          %m1_len_lt = spirv.ULessThan %m1_rem, %cols : i32\n"
      << "          %m1_len = spirv.Select %m1_len_lt, %m1_rem, %cols : i1, i32\n"
      << "          %m1_sb = spirv.IAdd %src_off, %m1_st : i32\n";
  emit_scan_contig("m1", "%m1_sb", "%m1_len");
  out << "          %m1_ta = spirv.Load \"Function\" %v_acc : f32\n";
  emit_wg_comb_p("m1w", "%m1_ta", "%m1_wa");
  out << "          %m1_t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %m1_t0, ^m1_st, ^m1_sd\n"
      << "          ^m1_st:\n"
      << "            %m1_di = spirv.IAdd %dst_off, %wid : i32\n"
      << "            %m1_dp = spirv.AccessChain %b0_f32[%c0, %m1_di] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %m1_dp, %m1_wa : f32\n"
      << "            spirv.Branch ^m1_sd\n"
      << "          ^m1_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^m1_d\n"
      << "        ^m1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s01_d\n"
      << "      ^s01_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // sub_mode 2 (multi_wg_reduce) & sub_mode 3 (strided_inner)
      << "    ^sub23:\n"
      << "      %is_s2 = spirv.IEqual %sub_m, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s2, ^m2, ^m3\n"
      // sub_mode 2: reduce num_tiles (=rows) raw f32 partials from arg1 + finalize!
      << "      ^m2:\n"
      << "        spirv.Store \"Function\" %v_acc, %acc_init : f32\n"
      << "        spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^m2_h\n"
      << "        ^m2_h:\n"
      << "          %m2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "          %m2_lt = spirv.ULessThan %m2_j, %rows : i32\n"
      << "          spirv.BranchConditional %m2_lt, ^m2_b, ^m2_e\n"
      << "        ^m2_b:\n"
      << "          %m2_gi = spirv.IAdd %src_off, %m2_j : i32\n"
      << "          %m2_sp = spirv.AccessChain %b1_f32[%c0, %m2_gi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %m2_v = spirv.Load \"StorageBuffer\" %m2_sp : f32\n"
      << "          %m2_ac = spirv.Load \"Function\" %v_acc : f32\n";
  emit_comb("m2c", "%m2_ac", "%m2_v", "%m2_an");
  out << "          spirv.Store \"Function\" %v_acc, %m2_an : f32\n"
      << "          spirv.Branch ^m2_c\n"
      << "        ^m2_c:\n"
      << "          %m2_jn = spirv.IAdd %m2_j, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %m2_jn : i32\n"
      << "          spirv.Branch ^m2_h\n"
      << "        ^m2_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %m2_ta = spirv.Load \"Function\" %v_acc : f32\n";
  emit_wg_comb_p("m2w", "%m2_ta", "%m2_wa");
  emit_finalize("m2f", "%m2_wa", "%rows", "%m2_res");
  out << "        %m2_t0 = spirv.IEqual %tid, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m2_t0, ^m2_st, ^m2_sd\n"
      << "        ^m2_st:\n";
  emit_st_dst("m2s", "%dst_off", "%m2_res");
  out << "          spirv.Branch ^m2_sd\n"
      << "        ^m2_sd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s23_d\n"
      // sub_mode 3: strided_inner (rows = outer * inner, cols = K, row_st = inner, dst_st = src_outer_stride)
      << "      ^m3:\n"
      << "        %m3_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "        %m3_gi = spirv.IAdd %m3_wb, %tid : i32\n"
      << "        %m3_ok = spirv.ULessThan %m3_gi, %rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %m3_ok, ^m3_g, ^m3_d\n"
      << "        ^m3_g:\n"
      << "          %m3_iz = spirv.IEqual %row_st, %c0 : i32\n"
      << "          %m3_in = spirv.Select %m3_iz, %c1, %row_st : i1, i32\n";
  b216::emit_divmod_fast(out, "m3", "%m3_gi", "%m3_in", "%m3_o", "%m3_i");
  out << "          %m3_dost = spirv.IMul %cols, %m3_in : i32\n"
      << "          %m3_osz = spirv.IEqual %dst_st, %c0 : i32\n"
      << "          %m3_ost = spirv.Select %m3_osz, %m3_dost, %dst_st : i1, i32\n"
      << "          %m3_ob = spirv.IMul %m3_o, %m3_ost : i32\n"
      << "          %m3_b0 = spirv.IAdd %src_off, %m3_ob : i32\n"
      << "          %m3_sb = spirv.IAdd %m3_b0, %m3_i : i32\n"
      << "          spirv.Store \"Function\" %v_acc, %acc_init : f32\n"
      << "          spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^m3l_h\n"
      << "          ^m3l_h:\n"
      << "            %m3_k = spirv.Load \"Function\" %v_j : i32\n"
      << "            %m3_lt = spirv.ULessThan %m3_k, %cols : i32\n"
      << "            spirv.BranchConditional %m3_lt, ^m3l_b, ^m3l_e\n"
      << "          ^m3l_b:\n"
      << "            %m3_ko = spirv.IMul %m3_k, %m3_in : i32\n"
      << "            %m3_si = spirv.IAdd %m3_sb, %m3_ko : i32\n";
  emit_ld_dt_any("m3x", "%m3_si");
  out << "            %m3_xv = spirv.Load \"Function\" %v_val : f32\n";
  emit_fold_x("m3f", "%m3_xv");
  out << "            spirv.Branch ^m3l_c\n"
      << "          ^m3l_c:\n"
      << "            %m3_kn = spirv.IAdd %m3_k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %m3_kn : i32\n"
      << "            spirv.Branch ^m3l_h\n"
      << "          ^m3l_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %m3_ta = spirv.Load \"Function\" %v_acc : f32\n";
  emit_finalize("m3fin", "%m3_ta", "%cols", "%m3_res");
  out << "          %m3_di = spirv.IAdd %dst_off, %m3_gi : i32\n";
  emit_st_dst("m3s", "%m3_di", "%m3_res");
  out << "          spirv.Branch ^m3_d\n"
      << "        ^m3_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s23_d\n"
      << "      ^s23_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shRed, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v4i";
  for (std::size_t i = 2U; i < 11U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #217: `metaflux_general_cat_split_v2`
//   16 params = 5 SSBO (arg0..3 W/RW, arg4 R) + 11 PushConstant (44 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//   Fused up to 4-input cat/stack (is_split==0: arg0=dst, arg1..4=src0..3) OR
//   up to 4-output split/chunk/unbind (is_split==1: arg0..3=dst0..3, arg4=src),
//   raw 1B/2B/4B/8B + 16B v4i / 8B v2i inner vectorization + pow2 zero-div outer!
// =============================================================================
std::string build_b216_cat_split_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, "
      << "SPV_KHR_16bit_storage, SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 5U; ++i) {
    const char* const nw = (i == 4U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i8 bind(0, " << i << ")" << nw << " : " << b216::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : " << b216::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : " << b216::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : " << b216::kSbV4I32 << "\n";
  }
  for (std::size_t i = 5U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n";
  for (std::size_t i = 0U; i < 5U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << "_i8 : " << b216::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16 << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b216::kSbI32Arr << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b216::kSbV2I32 << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32 << "\n";
  }
  const char* const pnames[11] = {"outer", "inner", "flags", "total_dim", "base_off",
                                  "d0", "d1", "d2", "d3", "comb_ost_in", "total"};
  for (std::size_t i = 0U; i < 11U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 5U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %in_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "    %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %sp_b = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %is_split = spirv.INotEqual %sp_b, %c0 : i32\n"
      << "    %vm_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %vm = spirv.BitwiseAnd %vm_s, %c3 : i32\n"
      // Unified effective copy width code: 0=1B(i8), 1=2B(i16), 2=4B(i32), 3=8B(v2i), 4=16B(v4i)!
      << "    %vm_is1 = spirv.IEqual %vm, %c1 : i32\n"
      << "    %vm_is2 = spirv.IEqual %vm, %c2 : i32\n"
      << "    %cw0 = spirv.Select %vm_is2, %c3, %eb : i1, i32\n"
      << "    %cw = spirv.Select %vm_is1, %c4, %cw0 : i1, i32\n";

  // Helper: copy one element of type `ty` (sbTy, suf) between part_buf (0..3) and comb_buf (arg0 if cat, arg4 if split)
  auto emit_copy_width = [&](const std::string& t, const char* suf, const char* sbTy,
                             const char* elemTy) {
    // Copy between arg0 (cat dst) / arg4 (split src) and part_idx in {0,1,2,3}
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_split, ^sp_" << t << ", ^ct_" << t << "\n"
        // CAT: load from arg(part+1)[part_idx], store to arg0[comb_idx]
        << "            ^ct_" << t << ":\n"
        << "              %ct_p01_" << t << " = spirv.ULessThan %part, %c2 : i32\n"
        << "              %ct_dp_" << t << " = spirv.AccessChain %b0_" << suf << "[%c0, %comb_idx] : "
        << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ct_p01_" << t << ", ^ct01_" << t << ", ^ct23_" << t << "\n"
        << "              ^ct01_" << t << ":\n"
        << "                %ct_is0_" << t << " = spirv.IEqual %part, %c0 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %ct_is0_" << t << ", ^ct0_" << t << ", ^ct1_" << t << "\n"
        << "                ^ct0_" << t << ":\n"
        << "                  %c0p_" << t << " = spirv.AccessChain %b1_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  %c0v_" << t << " = spirv.Load \"StorageBuffer\" %c0p_" << t << " : " << elemTy << "\n"
        << "                  spirv.Store \"StorageBuffer\" %ct_dp_" << t << ", %c0v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^ct01d_" << t << "\n"
        << "                ^ct1_" << t << ":\n"
        << "                  %c1p_" << t << " = spirv.AccessChain %b2_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  %c1v_" << t << " = spirv.Load \"StorageBuffer\" %c1p_" << t << " : " << elemTy << "\n"
        << "                  spirv.Store \"StorageBuffer\" %ct_dp_" << t << ", %c1v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^ct01d_" << t << "\n"
        << "                ^ct01d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ctd_" << t << "\n"
        << "              ^ct23_" << t << ":\n"
        << "                %ct_is2_" << t << " = spirv.IEqual %part, %c2 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %ct_is2_" << t << ", ^ct2_" << t << ", ^ct3_" << t << "\n"
        << "                ^ct2_" << t << ":\n"
        << "                  %c2p_" << t << " = spirv.AccessChain %b3_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  %c2v_" << t << " = spirv.Load \"StorageBuffer\" %c2p_" << t << " : " << elemTy << "\n"
        << "                  spirv.Store \"StorageBuffer\" %ct_dp_" << t << ", %c2v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^ct23d_" << t << "\n"
        << "                ^ct3_" << t << ":\n"
        << "                  %c3p_" << t << " = spirv.AccessChain %b4_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  %c3v_" << t << " = spirv.Load \"StorageBuffer\" %c3p_" << t << " : " << elemTy << "\n"
        << "                  spirv.Store \"StorageBuffer\" %ct_dp_" << t << ", %c3v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^ct23d_" << t << "\n"
        << "                ^ct23d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ctd_" << t << "\n"
        << "              ^ctd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^csd_" << t << "\n"
        // SPLIT: load from arg4[comb_idx], store to arg(part)[part_idx]
        << "            ^sp_" << t << ":\n"
        << "              %sp_sp_" << t << " = spirv.AccessChain %b4_" << suf << "[%c0, %comb_idx] : "
        << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "              %sp_v_" << t << " = spirv.Load \"StorageBuffer\" %sp_sp_" << t << " : " << elemTy << "\n"
        << "              %sp_p01_" << t << " = spirv.ULessThan %part, %c2 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sp_p01_" << t << ", ^sp01_" << t << ", ^sp23_" << t << "\n"
        << "              ^sp01_" << t << ":\n"
        << "                %sp_is0_" << t << " = spirv.IEqual %part, %c0 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %sp_is0_" << t << ", ^sp0_" << t << ", ^sp1_" << t << "\n"
        << "                ^sp0_" << t << ":\n"
        << "                  %s0p_" << t << " = spirv.AccessChain %b0_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %s0p_" << t << ", %sp_v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^sp01d_" << t << "\n"
        << "                ^sp1_" << t << ":\n"
        << "                  %s1p_" << t << " = spirv.AccessChain %b1_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %s1p_" << t << ", %sp_v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^sp01d_" << t << "\n"
        << "                ^sp01d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^spd_" << t << "\n"
        << "              ^sp23_" << t << ":\n"
        << "                %sp_is2_" << t << " = spirv.IEqual %part, %c2 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %sp_is2_" << t << ", ^sp2_" << t << ", ^sp3_" << t << "\n"
        << "                ^sp2_" << t << ":\n"
        << "                  %s2p_" << t << " = spirv.AccessChain %b2_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %s2p_" << t << ", %sp_v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^sp23d_" << t << "\n"
        << "                ^sp3_" << t << ":\n"
        << "                  %s3p_" << t << " = spirv.AccessChain %b3_" << suf << "[%c0, %part_idx] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "                  spirv.Store \"StorageBuffer\" %s3p_" << t << ", %sp_v_" << t << " : " << elemTy << "\n"
        << "                  spirv.Branch ^sp23d_" << t << "\n"
        << "                ^sp23d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^spd_" << t << "\n"
        << "              ^spd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^csd_" << t << "\n"
        << "            ^csd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %p1 = spirv.IAdd %d0, %c0 : i32\n"
      << "      %p2 = spirv.IAdd %p1, %d1 : i32\n"
      << "      %p3 = spirv.IAdd %p2, %d2 : i32\n"
      << "      %sum_d = spirv.IAdd %p3, %d3 : i32\n"
      << "      %slice_w = spirv.IMul %sum_d, %inner : i32\n"
      << "      %out_is1 = spirv.IEqual %outer, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %out_is1, ^o1, ^on\n"
      << "      ^o1:\n"
      << "        spirv.Store \"Function\" %v_q, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_r, %gidx : i32\n"
      << "        spirv.Branch ^od\n"
      << "      ^on:\n";
  b216::emit_divmod_fast(out, "out", "%gidx", "%slice_w", "%oo", "%or");
  out << "        spirv.Store \"Function\" %v_q, %oo : i32\n"
      << "        spirv.Store \"Function\" %v_r, %or : i32\n"
      << "        spirv.Branch ^od\n"
      << "      ^od:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %o_idx = spirv.Load \"Function\" %v_q : i32\n"
      << "      %rem_s = spirv.Load \"Function\" %v_r : i32\n"
      << "      %in_is1 = spirv.IEqual %inner, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_is1, ^i1, ^in\n"
      << "      ^i1:\n"
      << "        spirv.Store \"Function\" %v_q, %rem_s : i32\n"
      << "        spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "        spirv.Branch ^id\n"
      << "      ^in:\n";
  b216::emit_divmod_fast(out, "inn", "%rem_s", "%inner", "%di", "%ii");
  out << "        spirv.Store \"Function\" %v_q, %di : i32\n"
      << "        spirv.Store \"Function\" %v_r, %ii : i32\n"
      << "        spirv.Branch ^id\n"
      << "      ^id:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %d_loc = spirv.Load \"Function\" %v_q : i32\n"
      << "      %in_i = spirv.Load \"Function\" %v_r : i32\n"
      // Branchless 4-part lookup (safe even when d0/d1/d2 == 0!)
      << "      %lt1 = spirv.ULessThan %d_loc, %p1 : i32\n"
      << "      %lt2 = spirv.ULessThan %d_loc, %p2 : i32\n"
      << "      %lt3 = spirv.ULessThan %d_loc, %p3 : i32\n"
      << "      %pt_a = spirv.Select %lt3, %c2, %c3 : i1, i32\n"
      << "      %pt_b = spirv.Select %lt2, %c1, %pt_a : i1, i32\n"
      << "      %part = spirv.Select %lt1, %c0, %pt_b : i1, i32\n"
      << "      %pw_a = spirv.Select %lt3, %d2, %d3 : i1, i32\n"
      << "      %pw_b = spirv.Select %lt2, %d1, %pw_a : i1, i32\n"
      << "      %part_w = spirv.Select %lt1, %d0, %pw_b : i1, i32\n"
      << "      %pb_a = spirv.Select %lt3, %p2, %p3 : i1, i32\n"
      << "      %pb_b = spirv.Select %lt2, %p1, %pb_a : i1, i32\n"
      << "      %part_b = spirv.Select %lt1, %c0, %pb_b : i1, i32\n"
      << "      %part_d = spirv.ISub %d_loc, %part_b : i32\n"
      << "      %def_cost = spirv.IMul %total_dim, %inner : i32\n"
      << "      %cost_z = spirv.IEqual %comb_ost_in, %c0 : i32\n"
      << "      %comb_ost = spirv.Select %cost_z, %def_cost, %comb_ost_in : i1, i32\n"
      << "      %comb_o = spirv.IMul %o_idx, %comb_ost : i32\n"
      << "      %comb_d0 = spirv.IAdd %base_off, %d_loc : i32\n"
      << "      %comb_di = spirv.IMul %comb_d0, %inner : i32\n"
      << "      %comb_a = spirv.IAdd %comb_o, %comb_di : i32\n"
      << "      %comb_idx = spirv.IAdd %comb_a, %in_i : i32\n"
      << "      %pt_ow = spirv.IMul %o_idx, %part_w : i32\n"
      << "      %pt_od = spirv.IAdd %pt_ow, %part_d : i32\n"
      << "      %pt_oi = spirv.IMul %pt_od, %inner : i32\n"
      << "      %part_idx = spirv.IAdd %pt_oi, %in_i : i32\n"
      // Dispatch by effective copy width: 4=16B, 3=8B, 2=4B, 1=2B, 0=1B
      << "      %is_16b = spirv.IEqual %cw, %c4 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_16b, ^w16, ^wn16\n"
      << "      ^w16:\n";
  emit_copy_width("16", "v4i", b216::kSbV4I32, "vector<4xi32>");
  out << "        spirv.Branch ^wd\n"
      << "      ^wn16:\n"
      << "        %is_8b = spirv.IEqual %cw, %c3 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_8b, ^w8, ^wn8\n"
      << "        ^w8:\n";
  emit_copy_width("8", "v2i", b216::kSbV2I32, "vector<2xi32>");
  out << "          spirv.Branch ^wn16d\n"
      << "        ^wn8:\n"
      << "          %is_4b = spirv.IEqual %cw, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_4b, ^w4, ^w12\n"
      << "          ^w4:\n";
  emit_copy_width("4", "i32", b216::kSbI32Arr, "i32");
  out << "            spirv.Branch ^wn8d\n"
      << "          ^w12:\n"
      << "            %is_2b = spirv.IEqual %cw, %c1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_2b, ^w2, ^w1\n"
      << "            ^w2:\n";
  emit_copy_width("2", "i16", b216::kSbI16, "i16");
  out << "              spirv.Branch ^w12d\n"
      << "            ^w1:\n";
  emit_copy_width("1", "i8", b216::kSbI8, "i8");
  out << "              spirv.Branch ^w12d\n"
      << "            ^w12d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^wn8d\n"
      << "          ^wn8d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^wn16d\n"
      << "        ^wn16d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^wd\n"
      << "      ^wd:\n"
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
  for (std::size_t i = 0U; i < 5U; ++i) {
    out << ", @arg" << i << "_i8, @arg" << i << "_i16, @arg" << i << "_i32, @arg" << i
        << "_v2i, @arg" << i << "_v4i";
  }
  for (std::size_t i = 5U; i < 16U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// NEW KERNEL #218: `metaflux_general_scatter_reduce_lds`
//   16 params = 4 SSBO (arg0 W/RW, arg1..3 R) + 12 PushConstant (48 B),
//   4,096 B LDS (`@shIdx[1024 x i32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 global/shared atomics, 0 Float64, 0 Int64.
//   Deterministic 0-atomic scatter_reduce & index_reduce (sum/prod/mean/amax/amin,
//   exact include_self & NaN propagation, f32/bf16/f16/i32/i64, LDS index cache,
//   vec4_inner) + 1-launch fused slice_scatter / select_scatter / diagonal_scatter
//   (f32/bf16/f16/i32/i64/u8)!
//   Note on diagonal_scatter (`op==4`): matches PyTorch `torch.diagonal_scatter`,
//   where `src` layout is `[outer, inner, diag_len]` (equivalent to `[outer, diag_len]`
//   when `inner == 1`).
// =============================================================================
std::string build_b216_scatter_reduce_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgIdx = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, "
      << "SPV_KHR_16bit_storage, SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shIdx : " << wgIdx << "\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    const char* const nw = (i >= 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i8 bind(0, " << i << ")" << nw << " : " << b216::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : " << b216::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : " << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : " << b216::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : " << b216::kSbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : " << b216::kSbV4F32 << "\n";
  }
  for (std::size_t i = 4U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hits = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_idxv = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_af = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_sf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ai = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_si = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_alo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ahi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_slo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_shi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_af4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_sf4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ai4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_si4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_drem = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dqlo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dcur = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c2048 = spirv.Constant 2048 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c8192 = spirv.Constant 8192 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shIdx = spirv.mlir.addressof @shIdx : " << wgIdx << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << "_i8 : " << b216::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16 << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b216::kSbI32Arr << "\n"
        << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32 << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b216::kSbV2I32 << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32 << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32 << "\n";
  }
  const char* const pnames[12] = {"total", "flags", "outer", "dst_dim", "idx_dim", "inner",
                                  "p0", "p1", "p2", "src_off", "dst_off", "base_off"};
  for (std::size_t i = 0U; i < 12U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 4U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %op_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_s, %c7 : i32\n"
      << "    %ro_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %red_op = spirv.BitwiseAnd %ro_s, %c7 : i32\n"
      << "    %inc_m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %inc_self = spirv.INotEqual %inc_m, %c0 : i32\n"
      << "    %i32_m = spirv.BitwiseAnd %flags, %c1024 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i32_m, %c0 : i32\n"
      << "    %ub_m = spirv.BitwiseAnd %flags, %c2048 : i32\n"
      << "    %use_base = spirv.INotEqual %ub_m, %c0 : i32\n"
      << "    %ib_m = spirv.BitwiseAnd %flags, %c4096 : i32\n"
      << "    %idx_bc = spirv.INotEqual %ib_m, %c0 : i32\n"
      << "    %v4_m = spirv.BitwiseAnd %flags, %c8192 : i32\n"
      << "    %vec4_in = spirv.INotEqual %v4_m, %c0 : i32\n"
      << "    %is_op0 = spirv.IEqual %op, %c0 : i32\n"
      << "    %is_op1 = spirv.IEqual %op, %c1 : i32\n"
      << "    %is_red = spirv.ULessThan %op, %c2 : i32\n"
      << "    %out_is1 = spirv.IEqual %outer, %c1 : i32\n"
      << "    %bc_u1 = spirv.LogicalAnd %idx_bc, %out_is1 : i1\n"
      << "    %lds_el0 = spirv.LogicalAnd %is_op0, %bc_u1 : i1\n"
      << "    %lds_el = spirv.LogicalOr %is_op1, %lds_el0 : i1\n"
      << "    %lds_fit = spirv.ULessThanEqual %idx_dim, %c1024 : i32\n"
      << "    %use_lds = spirv.LogicalAnd %lds_el, %lds_fit : i1\n"
      // Uniform cooperative LDS preload of normalized idx[0..idx_dim-1] BEFORE gidx bounds check!
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %use_lds, ^plds, ^plds_d\n"
      << "    ^plds:\n"
      << "      spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^pl_h\n"
      << "      ^pl_h:\n"
      << "        %pl_j = spirv.Load \"Function\" %v_j : i32\n"
      << "        %pl_lt = spirv.ULessThan %pl_j, %idx_dim : i32\n"
      << "        spirv.BranchConditional %pl_lt, ^pl_b, ^pl_e\n"
      << "      ^pl_b:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %idx_i32, ^pl_32, ^pl_64\n"
      << "        ^pl_32:\n"
      << "          %plp32 = spirv.AccessChain %b2_i32[%c0, %pl_j] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %plv32 = spirv.Load \"StorageBuffer\" %plp32 : i32\n"
      << "          spirv.Store \"Function\" %v_idxv, %plv32 : i32\n"
      << "          spirv.Branch ^pl_id\n"
      << "        ^pl_64:\n"
      << "          %plp64 = spirv.AccessChain %b2_v2i[%c0, %pl_j] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %plv64 = spirv.Load \"StorageBuffer\" %plp64 : vector<2xi32>\n"
      << "          %pllo = spirv.CompositeExtract %plv64[0 : i32] : vector<2xi32>\n"
      << "          spirv.Store \"Function\" %v_idxv, %pllo : i32\n"
      << "          spirv.Branch ^pl_id\n"
      << "        ^pl_id:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %pl_raw = spirv.Load \"Function\" %v_idxv : i32\n"
      << "        %pl_neg = spirv.SLessThan %pl_raw, %c0 : i32\n"
      << "        %pl_fix = spirv.IAdd %pl_raw, %dst_dim : i32\n"
      << "        %pl_nrm = spirv.Select %pl_neg, %pl_fix, %pl_raw : i1, i32\n"
      << "        %pl_sp = spirv.AccessChain %shIdx[%pl_j] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
      << "        spirv.Store \"Workgroup\" %pl_sp, %pl_nrm : i32\n"
      << "        spirv.Branch ^pl_c\n"
      << "      ^pl_c:\n"
      << "        %pl_jn = spirv.IAdd %pl_j, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_j, %pl_jn : i32\n"
      << "        spirv.Branch ^pl_h\n"
      << "      ^pl_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "      spirv.Branch ^plds_d\n"
      << "    ^plds_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n";

  // Helper: load normalized index at (o_i, j, in_i) into %v_idxv
  auto emit_get_idx = [&](const std::string& t, const std::string& o_i, const std::string& j_i,
                          const std::string& in_i) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %use_lds, ^gi_l_" << t << ", ^gi_g_" << t << "\n"
        << "            ^gi_l_" << t << ":\n"
        << "              %gilp_" << t << " = spirv.AccessChain %shIdx[" << j_i << "] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
        << "              %gilv_" << t << " = spirv.Load \"Workgroup\" %gilp_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_idxv, %gilv_" << t << " : i32\n"
        << "              spirv.Branch ^gi_d_" << t << "\n"
        << "            ^gi_g_" << t << ":\n"
        << "              %gio0_" << t << " = spirv.IMul " << o_i << ", %idx_ost : i32\n"
        << "              %gij_" << t << " = spirv.IMul " << j_i << ", %idx_ist : i32\n"
        << "              %gia_" << t << " = spirv.IAdd %gio0_" << t << ", %gij_" << t << " : i32\n"
        << "              %giin_" << t << " = spirv.Select %idx_bc, %c0, " << in_i << " : i1, i32\n"
        << "              %gib_" << t << " = spirv.IAdd %gia_" << t << ", %giin_" << t << " : i32\n"
        << "              %gii_" << t << " = spirv.Select %is_op1, " << j_i << ", %gib_" << t << " : i1, i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %idx_i32, ^gi32_" << t << ", ^gi64_" << t << "\n"
        << "              ^gi32_" << t << ":\n"
        << "                %gp32_" << t << " = spirv.AccessChain %b2_i32[%c0, %gii_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %gv32_" << t << " = spirv.Load \"StorageBuffer\" %gp32_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_idxv, %gv32_" << t << " : i32\n"
        << "                spirv.Branch ^gig_d_" << t << "\n"
        << "              ^gi64_" << t << ":\n"
        << "                %gp64_" << t << " = spirv.AccessChain %b2_v2i[%c0, %gii_" << t << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %gv64_" << t << " = spirv.Load \"StorageBuffer\" %gp64_" << t << " : vector<2xi32>\n"
        << "                %gvlo_" << t << " = spirv.CompositeExtract %gv64_" << t << "[0 : i32] : vector<2xi32>\n"
        << "                spirv.Store \"Function\" %v_idxv, %gvlo_" << t << " : i32\n"
        << "                spirv.Branch ^gig_d_" << t << "\n"
        << "              ^gig_d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %gr_" << t << " = spirv.Load \"Function\" %v_idxv : i32\n"
        << "              %gn_" << t << " = spirv.SLessThan %gr_" << t << ", %c0 : i32\n"
        << "              %gf_" << t << " = spirv.IAdd %gr_" << t << ", %dst_dim : i32\n"
        << "              %gnm_" << t << " = spirv.Select %gn_" << t << ", %gf_" << t << ", %gr_" << t << " : i1, i32\n"
        << "              spirv.Store \"Function\" %v_idxv, %gnm_" << t << " : i32\n"
        << "              spirv.Branch ^gi_d_" << t << "\n"
        << "            ^gi_d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: combine float acc with val according to red_op (0=sum, 1=prod, 2=mean, 3=amax, 4=amin)
  auto emit_red_f32 = [&](const std::string& t, const std::string& acc, const std::string& val,
                          const std::string& out_v) {
    out << "            %rf_s_" << t << " = spirv.FAdd " << acc << ", " << val << " : f32\n"
        << "            %rf_p_" << t << " = spirv.FMul " << acc << ", " << val << " : f32\n";
    b216::emit_nan_max(out, t + "_mx", acc, val, "%rf_mx_" + t);
    b216::emit_nan_min(out, t + "_mn", acc, val, "%rf_mn_" + t);
    out << "            %rf_1_" << t << " = spirv.IEqual %red_op, %c1 : i32\n"
        << "            %rf_3_" << t << " = spirv.IEqual %red_op, %c3 : i32\n"
        << "            %rf_4_" << t << " = spirv.IEqual %red_op, %c4 : i32\n"
        << "            %rf_a_" << t << " = spirv.Select %rf_4_" << t << ", %rf_mn_" << t << ", %rf_s_" << t << " : i1, f32\n"
        << "            %rf_b_" << t << " = spirv.Select %rf_3_" << t << ", %rf_mx_" << t << ", %rf_a_" << t << " : i1, f32\n"
        << "            " << out_v << " = spirv.Select %rf_1_" << t << ", %rf_p_" << t << ", %rf_b_" << t << " : i1, f32\n";
  };

  // Helper: combine i32 acc with val according to red_op
  auto emit_red_i32 = [&](const std::string& t, const std::string& acc, const std::string& val,
                          const std::string& out_v) {
    out << "            %ri_s_" << t << " = spirv.IAdd " << acc << ", " << val << " : i32\n"
        << "            %ri_p_" << t << " = spirv.IMul " << acc << ", " << val << " : i32\n"
        << "            %ri_mx_" << t << " = spirv.GL.SMax " << acc << ", " << val << " : i32\n"
        << "            %ri_mn_" << t << " = spirv.GL.SMin " << acc << ", " << val << " : i32\n"
        << "            %ri_1_" << t << " = spirv.IEqual %red_op, %c1 : i32\n"
        << "            %ri_3_" << t << " = spirv.IEqual %red_op, %c3 : i32\n"
        << "            %ri_4_" << t << " = spirv.IEqual %red_op, %c4 : i32\n"
        << "            %ri_a_" << t << " = spirv.Select %ri_4_" << t << ", %ri_mn_" << t << ", %ri_s_" << t << " : i1, i32\n"
        << "            %ri_b_" << t << " = spirv.Select %ri_3_" << t << ", %ri_mx_" << t << ", %ri_a_" << t << " : i1, i32\n"
        << "            " << out_v << " = spirv.Select %ri_1_" << t << ", %ri_p_" << t << ", %ri_b_" << t << " : i1, i32\n";
  };

  // Helper: load float scalar (dt=0/1/2) from buf_i (0,1,3) at idx into %v_sf
  auto emit_ld_flt = [&](const std::string& t, int bi, const std::string& idx) {
    const std::string bs = std::to_string(bi);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_f32, ^lf0_" << t << ", ^lf16_" << t << "\n"
        << "            ^lf0_" << t << ":\n";
    b216::emit_load_f32_dt(out, t + "_f", 0, ("%b" + bs + "_f32").c_str(), ("%b" + bs + "_i16").c_str(), idx, "%lf0v_" + t);
    out << "              spirv.Store \"Function\" %v_sf, %lf0v_" << t << " : f32\n"
        << "              spirv.Branch ^lfd_" << t << "\n"
        << "            ^lf16_" << t << ":\n"
        << "              %lfp_" << t << " = spirv.AccessChain %b" << bs << "_i16[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lfh_" << t << " = spirv.Load \"StorageBuffer\" %lfp_" << t << " : i16\n"
        << "              %lfu_" << t << " = spirv.UConvert %lfh_" << t << " : i16 to i32\n"
        << "              %lfs_" << t << " = spirv.ShiftLeftLogical %lfu_" << t << ", %c16 : i32, i32\n"
        << "              %lfb_" << t << " = spirv.Bitcast %lfs_" << t << " : i32 to f32\n"
        << "              %lfx_" << t << " = spirv.Bitcast %lfh_" << t << " : i16 to f16\n"
        << "              %lff_" << t << " = spirv.FConvert %lfx_" << t << " : f16 to f32\n"
        << "              %lf16v_" << t << " = spirv.Select %is_bf16, %lfb_" << t << ", %lff_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_sf, %lf16v_" << t << " : f32\n"
        << "              spirv.Branch ^lfd_" << t << "\n"
        << "            ^lfd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: store float scalar (dt=0/1/2) to arg0 at idx
  auto emit_st_flt = [&](const std::string& t, const std::string& idx, const std::string& fv) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_f32, ^sf0_" << t << ", ^sf16_" << t << "\n"
        << "            ^sf0_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_f", 0, "%b0_f32", "%b0_i16", idx, fv);
    out << "              spirv.Branch ^sfd_" << t << "\n"
        << "            ^sf16_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_bf16, ^sfb_" << t << ", ^sfh_" << t << "\n"
        << "              ^sfb_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_b", 1, "%b0_f32", "%b0_i16", idx, fv);
    out << "                spirv.Branch ^sf16d_" << t << "\n"
        << "              ^sfh_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_h", 2, "%b0_f32", "%b0_i16", idx, fv);
    out << "                spirv.Branch ^sf16d_" << t << "\n"
        << "              ^sf16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sfd_" << t << "\n"
        << "            ^sfd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: load v4f (dt=0/1/2) from buf_i at v4_idx into %v_sf4
  auto emit_ld_flt4 = [&](const std::string& t, int bi, const std::string& vidx) {
    const std::string bs = std::to_string(bi);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_f32, ^l4f_" << t << ", ^l416_" << t << "\n"
        << "            ^l4f_" << t << ":\n"
        << "              %l4fp_" << t << " = spirv.AccessChain %b" << bs << "_v4f[%c0, " << vidx << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %l4fv_" << t << " = spirv.Load \"StorageBuffer\" %l4fp_" << t << " : vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_sf4, %l4fv_" << t << " : vector<4xf32>\n"
        << "              spirv.Branch ^l4d_" << t << "\n"
        << "            ^l416_" << t << ":\n"
        << "              %l4up_" << t << " = spirv.AccessChain %b" << bs << "_v2i[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %l4uv_" << t << " = spirv.Load \"StorageBuffer\" %l4up_" << t << " : vector<2xi32>\n"
        << "              %l4w0_" << t << " = spirv.CompositeExtract %l4uv_" << t << "[0 : i32] : vector<2xi32>\n"
        << "              %l4w1_" << t << " = spirv.CompositeExtract %l4uv_" << t << "[1 : i32] : vector<2xi32>\n";
    b216::emit_unpack_i32_2f(out, t + "_b0", 1, "%l4w0_" + t, "%l4b0_" + t, "%l4b1_" + t);
    b216::emit_unpack_i32_2f(out, t + "_b1", 1, "%l4w1_" + t, "%l4b2_" + t, "%l4b3_" + t);
    b216::emit_unpack_i32_2f(out, t + "_h0", 2, "%l4w0_" + t, "%l4h0_" + t, "%l4h1_" + t);
    b216::emit_unpack_i32_2f(out, t + "_h1", 2, "%l4w1_" + t, "%l4h2_" + t, "%l4h3_" + t);
    for (int k = 0; k < 4; ++k) {
      out << "              %l4e" << k << "_" << t << " = spirv.Select %is_bf16, %l4b" << k << "_" << t << ", %l4h" << k << "_" << t << " : i1, f32\n";
    }
    out << "              %l416v_" << t << " = spirv.CompositeConstruct %l4e0_" << t << ", %l4e1_" << t << ", %l4e2_" << t << ", %l4e3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_sf4, %l416v_" << t << " : vector<4xf32>\n"
        << "              spirv.Branch ^l4d_" << t << "\n"
        << "            ^l4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: store v4f (dt=0/1/2) to arg0 at v4_idx
  auto emit_st_flt4 = [&](const std::string& t, const std::string& vidx, const std::string& vf) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_f32, ^s4f_" << t << ", ^s416_" << t << "\n"
        << "            ^s4f_" << t << ":\n"
        << "              %s4fp_" << t << " = spirv.AccessChain %b0_v4f[%c0, " << vidx << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %s4fp_" << t << ", " << vf << " : vector<4xf32>\n"
        << "              spirv.Branch ^s4d_" << t << "\n"
        << "            ^s416_" << t << ":\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %s4e" << k << "_" << t << " = spirv.CompositeExtract " << vf << "[" << k << " : i32] : vector<4xf32>\n";
    }
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_bf16, ^s4b_" << t << ", ^s4h_" << t << "\n"
        << "              ^s4b_" << t << ":\n";
    b216::emit_pack_2f_i32(out, t + "_b0", 1, "%s4e0_" + t, "%s4e1_" + t, "%s4bw0_" + t);
    b216::emit_pack_2f_i32(out, t + "_b1", 1, "%s4e2_" + t, "%s4e3_" + t, "%s4bw1_" + t);
    out << "                %s4bv_" << t << " = spirv.CompositeConstruct %s4bw0_" << t << ", %s4bw1_" << t << " : (i32, i32) -> vector<2xi32>\n"
        << "                %s4bp_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %s4bp_" << t << ", %s4bv_" << t << " : vector<2xi32>\n"
        << "                spirv.Branch ^s416d_" << t << "\n"
        << "              ^s4h_" << t << ":\n";
    b216::emit_pack_2f_i32(out, t + "_h0", 2, "%s4e0_" + t, "%s4e1_" + t, "%s4hw0_" + t);
    b216::emit_pack_2f_i32(out, t + "_h1", 2, "%s4e2_" + t, "%s4e3_" + t, "%s4hw1_" + t);
    out << "                %s4hv_" << t << " = spirv.CompositeConstruct %s4hw0_" << t << ", %s4hw1_" << t << " : (i32, i32) -> vector<2xi32>\n"
        << "                %s4hp_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %s4hp_" << t << ", %s4hv_" << t << " : vector<2xi32>\n"
        << "                spirv.Branch ^s416d_" << t << "\n"
        << "              ^s416d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^s4d_" << t << "\n"
        << "            ^s4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %in_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "    %is_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %is_bf16 = spirv.IEqual %dt, %c1 : i32\n"
      << "    %is_flt = spirv.ULessThan %dt, %c3 : i32\n"
      << "    %is_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %is_mean = spirv.IEqual %red_op, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_red, ^op_red, ^op_view\n"
      // =========================================================================
      // OP 0 (`scatter_reduce`) & OP 1 (`index_reduce`) — Zero Global Atomics!
      // =========================================================================
      << "      ^op_red:\n"
      << "        %def_sost = spirv.IMul %idx_dim, %inner : i32\n"
      << "        %p0_z = spirv.IEqual %p0, %c0 : i32\n"
      << "        %src_ost = spirv.Select %p0_z, %def_sost, %p0 : i1, i32\n"
      << "        %def_dost = spirv.IMul %dst_dim, %inner : i32\n"
      << "        %p1_z = spirv.IEqual %p1, %c0 : i32\n"
      << "        %dst_ost = spirv.Select %p1_z, %def_dost, %p1 : i1, i32\n"
      << "        %def_iost = spirv.Select %idx_bc, %idx_dim, %def_sost : i1, i32\n"
      << "        %p2_z = spirv.IEqual %p2, %c0 : i32\n"
      << "        %idx_ost = spirv.Select %p2_z, %def_iost, %p2 : i1, i32\n"
      << "        %idx_ist = spirv.Select %idx_bc, %c1, %inner : i1, i32\n"
      << "        %v4_el = spirv.LogicalOr %is_op1, %idx_bc : i1\n"
      << "        %v4_dt = spirv.ULessThan %dt, %c4 : i32\n"
      << "        %v4_ok0 = spirv.LogicalAnd %vec4_in, %v4_el : i1\n"
      << "        %use_v4 = spirv.LogicalAnd %v4_ok0, %v4_dt : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_v4, ^red_v4, ^red_sc\n"
      // Vectorized 4-elem inner path (amortizes idx scan 4x, 16B v4f/v4i or 8B v2i!)
      << "        ^red_v4:\n"
      << "          %in4 = spirv.ShiftRightLogical %inner, %c2 : i32, i32\n"
      << "          %di4 = spirv.IMul %dst_dim, %in4 : i32\n";
  b216::emit_divmod_fast(out, "rv4o", "%gidx", "%di4", "%rv4_o", "%rv4_rem");
  b216::emit_divmod_fast(out, "rv4d", "%rv4_rem", "%in4", "%rv4_d", "%rv4_i4");
  out << "          %rv4_do = spirv.IMul %rv4_o, %dst_ost : i32\n"
      << "          %rv4_dd = spirv.IMul %rv4_d, %inner : i32\n"
      << "          %rv4_dl0 = spirv.IAdd %rv4_do, %rv4_dd : i32\n"
      << "          %rv4_i0 = spirv.ShiftLeftLogical %rv4_i4, %c2 : i32, i32\n"
      << "          %rv4_dl = spirv.IAdd %rv4_dl0, %rv4_i0 : i32\n"
      << "          %rv4_dst4 = spirv.ShiftRightLogical %rv4_dl, %c2 : i32, i32\n"
      << "          %rv4_doff4 = spirv.ShiftRightLogical %dst_off, %c2 : i32, i32\n"
      << "          %rv4_boff4 = spirv.ShiftRightLogical %base_off, %c2 : i32, i32\n"
      << "          %rv4_soff4 = spirv.ShiftRightLogical %src_off, %c2 : i32, i32\n"
      << "          %rv4_di = spirv.IAdd %rv4_doff4, %rv4_dst4 : i32\n"
      << "          %rv4_bi = spirv.IAdd %rv4_boff4, %rv4_dst4 : i32\n"
      << "          %rv4_so = spirv.IMul %rv4_o, %src_ost : i32\n"
      << "          %rv4_so4 = spirv.ShiftRightLogical %rv4_so, %c2 : i32, i32\n"
      << "          %rv4_sb0 = spirv.IAdd %rv4_soff4, %rv4_so4 : i32\n"
      << "          %rv4_sb = spirv.IAdd %rv4_sb0, %rv4_i4 : i32\n"
      << "          spirv.Store \"Function\" %v_hits, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_flt, ^rv4_flt, ^rv4_i32\n"
      << "          ^rv4_flt:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_base, ^rv4fb, ^rv4fd\n"
      << "            ^rv4fb:\n";
  emit_ld_flt4("rv4fb", 3, "%rv4_bi");
  out << "              spirv.Branch ^rv4f_id\n"
      << "            ^rv4fd:\n";
  emit_ld_flt4("rv4fd", 0, "%rv4_di");
  out << "              spirv.Branch ^rv4f_id\n"
      << "            ^rv4f_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rv4f_init = spirv.Load \"Function\" %v_sf4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_af4, %rv4f_init : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^rv4fl_h\n"
      << "            ^rv4fl_h:\n"
      << "              %rv4f_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %rv4f_lt = spirv.ULessThan %rv4f_j, %idx_dim : i32\n"
      << "              spirv.BranchConditional %rv4f_lt, ^rv4fl_b, ^rv4fl_e\n"
      << "            ^rv4fl_b:\n";
  emit_get_idx("rv4f", "%rv4_o", "%rv4f_j", "%c0");
  out << "              %rv4f_tg = spirv.Load \"Function\" %v_idxv : i32\n"
      << "              %rv4f_eq = spirv.IEqual %rv4f_tg, %rv4_d : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %rv4f_eq, ^rv4f_m, ^rv4f_sk\n"
      << "              ^rv4f_m:\n"
      << "                %rv4f_jo = spirv.IMul %rv4f_j, %in4 : i32\n"
      << "                %rv4f_si = spirv.IAdd %rv4_sb, %rv4f_jo : i32\n";
  emit_ld_flt4("rv4fm", 1, "%rv4f_si");
  out << "                %rv4f_sv = spirv.Load \"Function\" %v_sf4 : vector<4xf32>\n"
      << "                %rv4f_h0 = spirv.Load \"Function\" %v_hits : i32\n"
      << "                %rv4f_av = spirv.Load \"Function\" %v_af4 : vector<4xf32>\n"
      << "                %rv4f_ni = spirv.LogicalNot %inc_self : i1\n"
      << "                %rv4f_h0z = spirv.IEqual %rv4f_h0, %c0 : i32\n"
      << "                %rv4f_fst = spirv.LogicalAnd %rv4f_ni, %rv4f_h0z : i1\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %rv4fa" << ks << " = spirv.CompositeExtract %rv4f_av[" << k << " : i32] : vector<4xf32>\n"
        << "                %rv4fs" << ks << " = spirv.CompositeExtract %rv4f_sv[" << k << " : i32] : vector<4xf32>\n";
    emit_red_f32("rv4f" + ks, "%rv4fa" + ks, "%rv4fs" + ks, "%rv4fc" + ks);
    out << "                %rv4fn" << ks << " = spirv.Select %rv4f_fst, %rv4fs" << ks << ", %rv4fc" << ks << " : i1, f32\n";
  }
  out << "                %rv4f_nv = spirv.CompositeConstruct %rv4fn0, %rv4fn1, %rv4fn2, %rv4fn3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_af4, %rv4f_nv : vector<4xf32>\n"
      << "                %rv4f_hn = spirv.IAdd %rv4f_h0, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_hits, %rv4f_hn : i32\n"
      << "                spirv.Branch ^rv4f_sk\n"
      << "              ^rv4f_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rv4fl_c\n"
      << "            ^rv4fl_c:\n"
      << "              %rv4f_jn = spirv.IAdd %rv4f_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %rv4f_jn : i32\n"
      << "              spirv.Branch ^rv4fl_h\n"
      << "            ^rv4fl_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rv4f_af = spirv.Load \"Function\" %v_af4 : vector<4xf32>\n"
      << "            %rv4f_hf = spirv.Load \"Function\" %v_hits : i32\n"
      << "            %rv4f_eb = spirv.Select %inc_self, %c1, %c0 : i1, i32\n"
      << "            %rv4f_cnt = spirv.IAdd %rv4f_hf, %rv4f_eb : i32\n"
      << "            %rv4f_cnz = spirv.INotEqual %rv4f_cnt, %c0 : i32\n"
      << "            %rv4f_dm = spirv.LogicalAnd %is_mean, %rv4f_cnz : i1\n"
      << "            %rv4f_cs = spirv.Select %rv4f_cnz, %rv4f_cnt, %c1 : i1, i32\n"
      << "            %rv4f_cf = spirv.ConvertUToF %rv4f_cs : i32 to f32\n"
      << "            %rv4f_cf4 = spirv.CompositeConstruct %rv4f_cf, %rv4f_cf, %rv4f_cf, %rv4f_cf : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %rv4f_dv = spirv.FDiv %rv4f_af, %rv4f_cf4 : vector<4xf32>\n"
      << "            %rv4f_out = spirv.Select %rv4f_dm, %rv4f_dv, %rv4f_af : i1, vector<4xf32>\n";
  emit_st_flt4("rv4fo", "%rv4_di", "%rv4f_out");
  out << "            spirv.Branch ^rv4_dtd\n"
      // Vectorized 4-elem i32 path
      << "          ^rv4_i32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_base, ^rv4ib, ^rv4id\n"
      << "            ^rv4ib:\n"
      << "              %rv4ibp = spirv.AccessChain %b3_v4i[%c0, %rv4_bi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %rv4ibv = spirv.Load \"StorageBuffer\" %rv4ibp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_si4, %rv4ibv : vector<4xi32>\n"
      << "              spirv.Branch ^rv4i_id\n"
      << "            ^rv4id:\n"
      << "              %rv4idp = spirv.AccessChain %b0_v4i[%c0, %rv4_di] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %rv4idv = spirv.Load \"StorageBuffer\" %rv4idp : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_si4, %rv4idv : vector<4xi32>\n"
      << "              spirv.Branch ^rv4i_id\n"
      << "            ^rv4i_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rv4i_init = spirv.Load \"Function\" %v_si4 : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ai4, %rv4i_init : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^rv4il_h\n"
      << "            ^rv4il_h:\n"
      << "              %rv4i_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %rv4i_lt = spirv.ULessThan %rv4i_j, %idx_dim : i32\n"
      << "              spirv.BranchConditional %rv4i_lt, ^rv4il_b, ^rv4il_e\n"
      << "            ^rv4il_b:\n";
  emit_get_idx("rv4i", "%rv4_o", "%rv4i_j", "%c0");
  out << "              %rv4i_tg = spirv.Load \"Function\" %v_idxv : i32\n"
      << "              %rv4i_eq = spirv.IEqual %rv4i_tg, %rv4_d : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %rv4i_eq, ^rv4i_m, ^rv4i_sk\n"
      << "              ^rv4i_m:\n"
      << "                %rv4i_jo = spirv.IMul %rv4i_j, %in4 : i32\n"
      << "                %rv4i_si = spirv.IAdd %rv4_sb, %rv4i_jo : i32\n"
      << "                %rv4i_sp = spirv.AccessChain %b1_v4i[%c0, %rv4i_si] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %rv4i_sv = spirv.Load \"StorageBuffer\" %rv4i_sp : vector<4xi32>\n"
      << "                %rv4i_h0 = spirv.Load \"Function\" %v_hits : i32\n"
      << "                %rv4i_av = spirv.Load \"Function\" %v_ai4 : vector<4xi32>\n"
      << "                %rv4i_ni = spirv.LogicalNot %inc_self : i1\n"
      << "                %rv4i_h0z = spirv.IEqual %rv4i_h0, %c0 : i32\n"
      << "                %rv4i_fst = spirv.LogicalAnd %rv4i_ni, %rv4i_h0z : i1\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %rv4ia" << ks << " = spirv.CompositeExtract %rv4i_av[" << k << " : i32] : vector<4xi32>\n"
        << "                %rv4is" << ks << " = spirv.CompositeExtract %rv4i_sv[" << k << " : i32] : vector<4xi32>\n";
    emit_red_i32("rv4i" + ks, "%rv4ia" + ks, "%rv4is" + ks, "%rv4ic" + ks);
    out << "                %rv4in" << ks << " = spirv.Select %rv4i_fst, %rv4is" << ks << ", %rv4ic" << ks << " : i1, i32\n";
  }
  out << "                %rv4i_nv = spirv.CompositeConstruct %rv4in0, %rv4in1, %rv4in2, %rv4in3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_ai4, %rv4i_nv : vector<4xi32>\n"
      << "                %rv4i_hn = spirv.IAdd %rv4i_h0, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_hits, %rv4i_hn : i32\n"
      << "                spirv.Branch ^rv4i_sk\n"
      << "              ^rv4i_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rv4il_c\n"
      << "            ^rv4il_c:\n"
      << "              %rv4i_jn = spirv.IAdd %rv4i_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %rv4i_jn : i32\n"
      << "              spirv.Branch ^rv4il_h\n"
      << "            ^rv4il_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rv4i_af = spirv.Load \"Function\" %v_ai4 : vector<4xi32>\n"
      << "            %rv4i_hf = spirv.Load \"Function\" %v_hits : i32\n"
      << "            %rv4i_eb = spirv.Select %inc_self, %c1, %c0 : i1, i32\n"
      << "            %rv4i_cnt = spirv.IAdd %rv4i_hf, %rv4i_eb : i32\n"
      << "            %rv4i_cnz = spirv.INotEqual %rv4i_cnt, %c0 : i32\n"
      << "            %rv4i_dm = spirv.LogicalAnd %is_mean, %rv4i_cnz : i1\n"
      << "            %rv4i_cs = spirv.Select %rv4i_cnz, %rv4i_cnt, %c1 : i1, i32\n"
      << "            %rv4i_cs4 = spirv.CompositeConstruct %rv4i_cs, %rv4i_cs, %rv4i_cs, %rv4i_cs : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %rv4i_dv = spirv.SDiv %rv4i_af, %rv4i_cs4 : vector<4xi32>\n"
      << "            %rv4i_out = spirv.Select %rv4i_dm, %rv4i_dv, %rv4i_af : i1, vector<4xi32>\n"
      << "            %rv4i_dp = spirv.AccessChain %b0_v4i[%c0, %rv4_di] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %rv4i_dp, %rv4i_out : vector<4xi32>\n"
      << "            spirv.Branch ^rv4_dtd\n"
      << "          ^rv4_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^red_d\n"
      // Scalar deterministic scatter_reduce / index_reduce (ALL 5 dtypes: f32/bf16/f16/i32/i64!)
      << "        ^red_sc:\n"
      << "          %rsc_di = spirv.IMul %dst_dim, %inner : i32\n";
  b216::emit_divmod_fast(out, "rsco", "%gidx", "%rsc_di", "%rsc_o", "%rsc_rem");
  b216::emit_divmod_fast(out, "rscd", "%rsc_rem", "%inner", "%rsc_d", "%rsc_i");
  out << "          %rsc_do = spirv.IMul %rsc_o, %dst_ost : i32\n"
      << "          %rsc_dd = spirv.IMul %rsc_d, %inner : i32\n"
      << "          %rsc_dl0 = spirv.IAdd %rsc_do, %rsc_dd : i32\n"
      << "          %rsc_dl = spirv.IAdd %rsc_dl0, %rsc_i : i32\n"
      << "          %rsc_dst = spirv.IAdd %dst_off, %rsc_dl : i32\n"
      << "          %rsc_bas = spirv.IAdd %base_off, %rsc_dl : i32\n"
      << "          %rsc_so = spirv.IMul %rsc_o, %src_ost : i32\n"
      << "          %rsc_sb0 = spirv.IAdd %src_off, %rsc_so : i32\n"
      << "          %rsc_sb = spirv.IAdd %rsc_sb0, %rsc_i : i32\n"
      << "          spirv.Store \"Function\" %v_hits, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_flt, ^rs_flt, ^rs_int\n"
      // Float scalar (f32 / bf16 / f16)
      << "          ^rs_flt:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_base, ^rsfb, ^rsfd\n"
      << "            ^rsfb:\n";
  emit_ld_flt("rsfb", 3, "%rsc_bas");
  out << "              spirv.Branch ^rsf_id\n"
      << "            ^rsfd:\n";
  emit_ld_flt("rsfd", 0, "%rsc_dst");
  out << "              spirv.Branch ^rsf_id\n"
      << "            ^rsf_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rsf_init = spirv.Load \"Function\" %v_sf : f32\n"
      << "            spirv.Store \"Function\" %v_af, %rsf_init : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^rsfl_h\n"
      << "            ^rsfl_h:\n"
      << "              %rsf_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %rsf_lt = spirv.ULessThan %rsf_j, %idx_dim : i32\n"
      << "              spirv.BranchConditional %rsf_lt, ^rsfl_b, ^rsfl_e\n"
      << "            ^rsfl_b:\n";
  emit_get_idx("rsf", "%rsc_o", "%rsf_j", "%rsc_i");
  out << "              %rsf_tg = spirv.Load \"Function\" %v_idxv : i32\n"
      << "              %rsf_eq = spirv.IEqual %rsf_tg, %rsc_d : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %rsf_eq, ^rsf_m, ^rsf_sk\n"
      << "              ^rsf_m:\n"
      << "                %rsf_jo = spirv.IMul %rsf_j, %inner : i32\n"
      << "                %rsf_si = spirv.IAdd %rsc_sb, %rsf_jo : i32\n";
  emit_ld_flt("rsfm", 1, "%rsf_si");
  out << "                %rsf_sv = spirv.Load \"Function\" %v_sf : f32\n"
      << "                %rsf_h0 = spirv.Load \"Function\" %v_hits : i32\n"
      << "                %rsf_av = spirv.Load \"Function\" %v_af : f32\n"
      << "                %rsf_ni = spirv.LogicalNot %inc_self : i1\n"
      << "                %rsf_h0z = spirv.IEqual %rsf_h0, %c0 : i32\n"
      << "                %rsf_fst = spirv.LogicalAnd %rsf_ni, %rsf_h0z : i1\n";
  emit_red_f32("rsfc", "%rsf_av", "%rsf_sv", "%rsf_cm");
  out << "                %rsf_nv = spirv.Select %rsf_fst, %rsf_sv, %rsf_cm : i1, f32\n"
      << "                spirv.Store \"Function\" %v_af, %rsf_nv : f32\n"
      << "                %rsf_hn = spirv.IAdd %rsf_h0, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_hits, %rsf_hn : i32\n"
      << "                spirv.Branch ^rsf_sk\n"
      << "              ^rsf_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rsfl_c\n"
      << "            ^rsfl_c:\n"
      << "              %rsf_jn = spirv.IAdd %rsf_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %rsf_jn : i32\n"
      << "              spirv.Branch ^rsfl_h\n"
      << "            ^rsfl_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rsf_af = spirv.Load \"Function\" %v_af : f32\n"
      << "            %rsf_hf = spirv.Load \"Function\" %v_hits : i32\n"
      << "            %rsf_eb = spirv.Select %inc_self, %c1, %c0 : i1, i32\n"
      << "            %rsf_cnt = spirv.IAdd %rsf_hf, %rsf_eb : i32\n"
      << "            %rsf_cnz = spirv.INotEqual %rsf_cnt, %c0 : i32\n"
      << "            %rsf_dm = spirv.LogicalAnd %is_mean, %rsf_cnz : i1\n"
      << "            %rsf_cs = spirv.Select %rsf_cnz, %rsf_cnt, %c1 : i1, i32\n"
      << "            %rsf_cf = spirv.ConvertUToF %rsf_cs : i32 to f32\n"
      << "            %rsf_dv = spirv.FDiv %rsf_af, %rsf_cf : f32\n"
      << "            %rsf_out = spirv.Select %rsf_dm, %rsf_dv, %rsf_af : i1, f32\n";
  emit_st_flt("rsfo", "%rsc_dst", "%rsf_out");
  out << "            spirv.Branch ^rs_dtd\n"
      // Int scalar (i32 or i64 emulated in pure 32-bit!)
      << "          ^rs_int:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_i32, ^rs_i32, ^rs_i64\n"
      << "            ^rs_i32:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_base, ^rsib, ^rsid\n"
      << "              ^rsib:\n"
      << "                %rsibp = spirv.AccessChain %b3_i32[%c0, %rsc_bas] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %rsibv = spirv.Load \"StorageBuffer\" %rsibp : i32\n"
      << "                spirv.Store \"Function\" %v_si, %rsibv : i32\n"
      << "                spirv.Branch ^rsi_id\n"
      << "              ^rsid:\n"
      << "                %rsidp = spirv.AccessChain %b0_i32[%c0, %rsc_dst] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %rsidv = spirv.Load \"StorageBuffer\" %rsidp : i32\n"
      << "                spirv.Store \"Function\" %v_si, %rsidv : i32\n"
      << "                spirv.Branch ^rsi_id\n"
      << "              ^rsi_id:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %rsi_init = spirv.Load \"Function\" %v_si : i32\n"
      << "              spirv.Store \"Function\" %v_ai, %rsi_init : i32\n"
      << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^rsil_h\n"
      << "              ^rsil_h:\n"
      << "                %rsi_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %rsi_lt = spirv.ULessThan %rsi_j, %idx_dim : i32\n"
      << "                spirv.BranchConditional %rsi_lt, ^rsil_b, ^rsil_e\n"
      << "              ^rsil_b:\n";
  emit_get_idx("rsi", "%rsc_o", "%rsi_j", "%rsc_i");
  out << "                %rsi_tg = spirv.Load \"Function\" %v_idxv : i32\n"
      << "                %rsi_eq = spirv.IEqual %rsi_tg, %rsc_d : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %rsi_eq, ^rsi_m, ^rsi_sk\n"
      << "                ^rsi_m:\n"
      << "                  %rsi_jo = spirv.IMul %rsi_j, %inner : i32\n"
      << "                  %rsi_si = spirv.IAdd %rsc_sb, %rsi_jo : i32\n"
      << "                  %rsi_sp = spirv.AccessChain %b1_i32[%c0, %rsi_si] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %rsi_sv = spirv.Load \"StorageBuffer\" %rsi_sp : i32\n"
      << "                  %rsi_h0 = spirv.Load \"Function\" %v_hits : i32\n"
      << "                  %rsi_av = spirv.Load \"Function\" %v_ai : i32\n"
      << "                  %rsi_ni = spirv.LogicalNot %inc_self : i1\n"
      << "                  %rsi_h0z = spirv.IEqual %rsi_h0, %c0 : i32\n"
      << "                  %rsi_fst = spirv.LogicalAnd %rsi_ni, %rsi_h0z : i1\n";
  emit_red_i32("rsic", "%rsi_av", "%rsi_sv", "%rsi_cm");
  out << "                  %rsi_nv = spirv.Select %rsi_fst, %rsi_sv, %rsi_cm : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_ai, %rsi_nv : i32\n"
      << "                  %rsi_hn = spirv.IAdd %rsi_h0, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_hits, %rsi_hn : i32\n"
      << "                  spirv.Branch ^rsi_sk\n"
      << "                ^rsi_sk:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^rsil_c\n"
      << "              ^rsil_c:\n"
      << "                %rsi_jn = spirv.IAdd %rsi_j, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %rsi_jn : i32\n"
      << "                spirv.Branch ^rsil_h\n"
      << "              ^rsil_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %rsi_af = spirv.Load \"Function\" %v_ai : i32\n"
      << "              %rsi_hf = spirv.Load \"Function\" %v_hits : i32\n"
      << "              %rsi_eb = spirv.Select %inc_self, %c1, %c0 : i1, i32\n"
      << "              %rsi_cnt = spirv.IAdd %rsi_hf, %rsi_eb : i32\n"
      << "              %rsi_cnz = spirv.INotEqual %rsi_cnt, %c0 : i32\n"
      << "              %rsi_dm = spirv.LogicalAnd %is_mean, %rsi_cnz : i1\n"
      << "              %rsi_cs = spirv.Select %rsi_cnz, %rsi_cnt, %c1 : i1, i32\n"
      << "              %rsi_dv = spirv.SDiv %rsi_af, %rsi_cs : i32\n"
      << "              %rsi_out = spirv.Select %rsi_dm, %rsi_dv, %rsi_af : i1, i32\n"
      << "              %rsi_dp = spirv.AccessChain %b0_i32[%c0, %rsc_dst] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %rsi_dp, %rsi_out : i32\n"
      << "              spirv.Branch ^rs_id\n"
      // i64 emulated in pure 32-bit (0 Int64 capability!)
      << "            ^rs_i64:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_base, ^rs6b, ^rs6d\n"
      << "              ^rs6b:\n"
      << "                %rs6bp = spirv.AccessChain %b3_v2i[%c0, %rsc_bas] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %rs6bv = spirv.Load \"StorageBuffer\" %rs6bp : vector<2xi32>\n"
      << "                %rs6bl = spirv.CompositeExtract %rs6bv[0 : i32] : vector<2xi32>\n"
      << "                %rs6bh = spirv.CompositeExtract %rs6bv[1 : i32] : vector<2xi32>\n"
      << "                spirv.Store \"Function\" %v_slo, %rs6bl : i32\n"
      << "                spirv.Store \"Function\" %v_shi, %rs6bh : i32\n"
      << "                spirv.Branch ^rs6_id\n"
      << "              ^rs6d:\n"
      << "                %rs6dp = spirv.AccessChain %b0_v2i[%c0, %rsc_dst] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %rs6dv = spirv.Load \"StorageBuffer\" %rs6dp : vector<2xi32>\n"
      << "                %rs6dl = spirv.CompositeExtract %rs6dv[0 : i32] : vector<2xi32>\n"
      << "                %rs6dh = spirv.CompositeExtract %rs6dv[1 : i32] : vector<2xi32>\n"
      << "                spirv.Store \"Function\" %v_slo, %rs6dl : i32\n"
      << "                spirv.Store \"Function\" %v_shi, %rs6dh : i32\n"
      << "                spirv.Branch ^rs6_id\n"
      << "              ^rs6_id:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %rs6_il = spirv.Load \"Function\" %v_slo : i32\n"
      << "              %rs6_ih = spirv.Load \"Function\" %v_shi : i32\n"
      << "              spirv.Store \"Function\" %v_alo, %rs6_il : i32\n"
      << "              spirv.Store \"Function\" %v_ahi, %rs6_ih : i32\n"
      << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^rs6l_h\n"
      << "              ^rs6l_h:\n"
      << "                %rs6_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %rs6_lt = spirv.ULessThan %rs6_j, %idx_dim : i32\n"
      << "                spirv.BranchConditional %rs6_lt, ^rs6l_b, ^rs6l_e\n"
      << "              ^rs6l_b:\n";
  emit_get_idx("rs6", "%rsc_o", "%rs6_j", "%rsc_i");
  out << "                %rs6_tg = spirv.Load \"Function\" %v_idxv : i32\n"
      << "                %rs6_eq = spirv.IEqual %rs6_tg, %rsc_d : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %rs6_eq, ^rs6_m, ^rs6_sk\n"
      << "                ^rs6_m:\n"
      << "                  %rs6_jo = spirv.IMul %rs6_j, %inner : i32\n"
      << "                  %rs6_si = spirv.IAdd %rsc_sb, %rs6_jo : i32\n"
      << "                  %rs6_sp = spirv.AccessChain %b1_v2i[%c0, %rs6_si] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %rs6_sv = spirv.Load \"StorageBuffer\" %rs6_sp : vector<2xi32>\n"
      << "                  %rs6_sl = spirv.CompositeExtract %rs6_sv[0 : i32] : vector<2xi32>\n"
      << "                  %rs6_sh = spirv.CompositeExtract %rs6_sv[1 : i32] : vector<2xi32>\n"
      << "                  %rs6_al = spirv.Load \"Function\" %v_alo : i32\n"
      << "                  %rs6_ah = spirv.Load \"Function\" %v_ahi : i32\n"
      << "                  %rs6_h0 = spirv.Load \"Function\" %v_hits : i32\n"
      << "                  %rs6_ni = spirv.LogicalNot %inc_self : i1\n"
      << "                  %rs6_h0z = spirv.IEqual %rs6_h0, %c0 : i32\n"
      << "                  %rs6_fst = spirv.LogicalAnd %rs6_ni, %rs6_h0z : i1\n"
      // 64-bit add
      << "                  %r6_addl = spirv.IAdd %rs6_al, %rs6_sl : i32\n"
      << "                  %r6_cyb = spirv.ULessThan %r6_addl, %rs6_al : i32\n"
      << "                  %r6_cy = spirv.Select %r6_cyb, %c1, %c0 : i1, i32\n"
      << "                  %r6_ah0 = spirv.IAdd %rs6_ah, %rs6_sh : i32\n"
      << "                  %r6_addh = spirv.IAdd %r6_ah0, %r6_cy : i32\n"
      // 64-bit mul
      << "                  %r6_me = spirv.UMulExtended %rs6_al, %rs6_sl : !spirv.struct<(i32, i32)>\n"
      << "                  %r6_mull = spirv.CompositeExtract %r6_me[0 : i32] : !spirv.struct<(i32, i32)>\n"
      << "                  %r6_mhi0 = spirv.CompositeExtract %r6_me[1 : i32] : !spirv.struct<(i32, i32)>\n"
      << "                  %r6_mc1 = spirv.IMul %rs6_al, %rs6_sh : i32\n"
      << "                  %r6_mc2 = spirv.IMul %rs6_ah, %rs6_sl : i32\n"
      << "                  %r6_mhi1 = spirv.IAdd %r6_mhi0, %r6_mc1 : i32\n"
      << "                  %r6_mulh = spirv.IAdd %r6_mhi1, %r6_mc2 : i32\n"
      // 64-bit signed compare (a > s)
      << "                  %r6_hgt = spirv.SGreaterThan %rs6_ah, %rs6_sh : i32\n"
      << "                  %r6_heq = spirv.IEqual %rs6_ah, %rs6_sh : i32\n"
      << "                  %r6_lgt = spirv.UGreaterThan %rs6_al, %rs6_sl : i32\n"
      << "                  %r6_tgt = spirv.LogicalAnd %r6_heq, %r6_lgt : i1\n"
      << "                  %r6_agt = spirv.LogicalOr %r6_hgt, %r6_tgt : i1\n"
      << "                  %r6_mxl = spirv.Select %r6_agt, %rs6_al, %rs6_sl : i1, i32\n"
      << "                  %r6_mxh = spirv.Select %r6_agt, %rs6_ah, %rs6_sh : i1, i32\n"
      << "                  %r6_mnl = spirv.Select %r6_agt, %rs6_sl, %rs6_al : i1, i32\n"
      << "                  %r6_mnh = spirv.Select %r6_agt, %rs6_sh, %rs6_ah : i1, i32\n"
      << "                  %r6_1 = spirv.IEqual %red_op, %c1 : i32\n"
      << "                  %r6_3 = spirv.IEqual %red_op, %c3 : i32\n"
      << "                  %r6_4 = spirv.IEqual %red_op, %c4 : i32\n"
      << "                  %r6_la = spirv.Select %r6_4, %r6_mnl, %r6_addl : i1, i32\n"
      << "                  %r6_lb = spirv.Select %r6_3, %r6_mxl, %r6_la : i1, i32\n"
      << "                  %r6_lc = spirv.Select %r6_1, %r6_mull, %r6_lb : i1, i32\n"
      << "                  %r6_ha = spirv.Select %r6_4, %r6_mnh, %r6_addh : i1, i32\n"
      << "                  %r6_hb = spirv.Select %r6_3, %r6_mxh, %r6_ha : i1, i32\n"
      << "                  %r6_hc = spirv.Select %r6_1, %r6_mulh, %r6_hb : i1, i32\n"
      << "                  %r6_nl = spirv.Select %rs6_fst, %rs6_sl, %r6_lc : i1, i32\n"
      << "                  %r6_nh = spirv.Select %rs6_fst, %rs6_sh, %r6_hc : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_alo, %r6_nl : i32\n"
      << "                  spirv.Store \"Function\" %v_ahi, %r6_nh : i32\n"
      << "                  %rs6_hn = spirv.IAdd %rs6_h0, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_hits, %rs6_hn : i32\n"
      << "                  spirv.Branch ^rs6_sk\n"
      << "                ^rs6_sk:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^rs6l_c\n"
      << "              ^rs6l_c:\n"
      << "                %rs6_jn = spirv.IAdd %rs6_j, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %rs6_jn : i32\n"
      << "                spirv.Branch ^rs6l_h\n"
      << "              ^rs6l_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Exact 32-bit-emulated signed 64-bit / u32 trunc-toward-zero division when is_mean!
      << "              %rs6_hf = spirv.Load \"Function\" %v_hits : i32\n"
      << "              %rs6_eb = spirv.Select %inc_self, %c1, %c0 : i1, i32\n"
      << "              %rs6_cnt = spirv.IAdd %rs6_hf, %rs6_eb : i32\n"
      << "              %rs6_gt1 = spirv.UGreaterThan %rs6_cnt, %c1 : i32\n"
      << "              %rs6_dm = spirv.LogicalAnd %is_mean, %rs6_gt1 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %rs6_dm, ^d64_g, ^d64_d\n"
      << "              ^d64_g:\n"
      << "                %d6_al = spirv.Load \"Function\" %v_alo : i32\n"
      << "                %d6_ah = spirv.Load \"Function\" %v_ahi : i32\n"
      << "                %d6_neg = spirv.SLessThan %d6_ah, %c0 : i32\n"
      << "                %d6_nl = spirv.ISub %c0, %d6_al : i32\n"
      << "                %d6_bwb = spirv.INotEqual %d6_al, %c0 : i32\n"
      << "                %d6_bw = spirv.Select %d6_bwb, %c1, %c0 : i1, i32\n"
      << "                %d6_nh0 = spirv.ISub %c0, %d6_ah : i32\n"
      << "                %d6_nh = spirv.ISub %d6_nh0, %d6_bw : i32\n"
      << "                %d6_ul = spirv.Select %d6_neg, %d6_nl, %d6_al : i1, i32\n"
      << "                %d6_uh = spirv.Select %d6_neg, %d6_nh, %d6_ah : i1, i32\n"
      << "                %d6_qh = spirv.UDiv %d6_uh, %rs6_cnt : i32\n"
      << "                %d6_rh = spirv.UMod %d6_uh, %rs6_cnt : i32\n"
      << "                spirv.Store \"Function\" %v_drem, %d6_rh : i32\n"
      << "                spirv.Store \"Function\" %v_dqlo, %c0 : i32\n"
      << "                spirv.Store \"Function\" %v_dcur, %d6_ul : i32\n"
      << "                spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^d6l_h\n"
      << "                ^d6l_h:\n"
      << "                  %d6_k = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %d6_lt = spirv.ULessThan %d6_k, %c32 : i32\n"
      << "                  spirv.BranchConditional %d6_lt, ^d6l_b, ^d6l_e\n"
      << "                ^d6l_b:\n"
      << "                  %d6_rm = spirv.Load \"Function\" %v_drem : i32\n"
      << "                  %d6_ql = spirv.Load \"Function\" %v_dqlo : i32\n"
      << "                  %d6_cu = spirv.Load \"Function\" %v_dcur : i32\n"
      << "                  %d6_top = spirv.ShiftRightLogical %d6_cu, %c31 : i32, i32\n"
      << "                  %d6_c2 = spirv.ShiftLeftLogical %d6_cu, %c1 : i32, i32\n"
      << "                  %d6_ov = spirv.ShiftRightLogical %d6_rm, %c31 : i32, i32\n"
      << "                  %d6_r2 = spirv.ShiftLeftLogical %d6_rm, %c1 : i32, i32\n"
      << "                  %d6_r3 = spirv.BitwiseOr %d6_r2, %d6_top : i32\n"
      << "                  %d6_ovb = spirv.INotEqual %d6_ov, %c0 : i32\n"
      << "                  %d6_ge = spirv.UGreaterThanEqual %d6_r3, %rs6_cnt : i32\n"
      << "                  %d6_sub = spirv.LogicalOr %d6_ovb, %d6_ge : i1\n"
      << "                  %d6_rs = spirv.ISub %d6_r3, %rs6_cnt : i32\n"
      << "                  %d6_rn = spirv.Select %d6_sub, %d6_rs, %d6_r3 : i1, i32\n"
      << "                  %d6_q2 = spirv.ShiftLeftLogical %d6_ql, %c1 : i32, i32\n"
      << "                  %d6_qb = spirv.Select %d6_sub, %c1, %c0 : i1, i32\n"
      << "                  %d6_qn = spirv.BitwiseOr %d6_q2, %d6_qb : i32\n"
      << "                  spirv.Store \"Function\" %v_drem, %d6_rn : i32\n"
      << "                  spirv.Store \"Function\" %v_dqlo, %d6_qn : i32\n"
      << "                  spirv.Store \"Function\" %v_dcur, %d6_c2 : i32\n"
      << "                  spirv.Branch ^d6l_c\n"
      << "                ^d6l_c:\n"
      << "                  %d6_kn = spirv.IAdd %d6_k, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %d6_kn : i32\n"
      << "                  spirv.Branch ^d6l_h\n"
      << "                ^d6l_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %d6_qlf = spirv.Load \"Function\" %v_dqlo : i32\n"
      << "                %d6_rnl = spirv.ISub %c0, %d6_qlf : i32\n"
      << "                %d6_rbwb = spirv.INotEqual %d6_qlf, %c0 : i32\n"
      << "                %d6_rbw = spirv.Select %d6_rbwb, %c1, %c0 : i1, i32\n"
      << "                %d6_rnh0 = spirv.ISub %c0, %d6_qh : i32\n"
      << "                %d6_rnh = spirv.ISub %d6_rnh0, %d6_rbw : i32\n"
      << "                %d6_fl = spirv.Select %d6_neg, %d6_rnl, %d6_qlf : i1, i32\n"
      << "                %d6_fh = spirv.Select %d6_neg, %d6_rnh, %d6_qh : i1, i32\n"
      << "                spirv.Store \"Function\" %v_alo, %d6_fl : i32\n"
      << "                spirv.Store \"Function\" %v_ahi, %d6_fh : i32\n"
      << "                spirv.Branch ^d64_d\n"
      << "              ^d64_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %rs6_fl = spirv.Load \"Function\" %v_alo : i32\n"
      << "              %rs6_fh = spirv.Load \"Function\" %v_ahi : i32\n"
      << "              %rs6_ov = spirv.CompositeConstruct %rs6_fl, %rs6_fh : (i32, i32) -> vector<2xi32>\n"
      << "              %rs6_dp = spirv.AccessChain %b0_v2i[%c0, %rsc_dst] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %rs6_dp, %rs6_ov : vector<2xi32>\n"
      << "              spirv.Branch ^rs_id\n"
      << "            ^rs_id:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rs_dtd\n"
      << "          ^rs_dtd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^red_d\n"
      << "        ^red_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op_d\n"
      // =========================================================================
      // OP 2 (`slice_scatter`), OP 3 (`select_scatter`), OP 4 (`diagonal_scatter`)
      //   1-launch fused out-of-place raw-bytes copy (1B/2B/4B/8B)!
      // =========================================================================
      << "      ^op_view:\n"
      << "        %is_op4 = spirv.IEqual %op, %c4 : i32\n"
      << "        spirv.Store \"Function\" %v_hits, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_op4, ^vw_diag, ^vw_slsel\n"
      << "        ^vw_diag:\n"
      // diagonal_scatter: [outer, H=dst_dim, W=idx_dim, inner], p0=signed offset, p1=diag_len, p2=dst_ost
      << "          %dg_wi = spirv.IMul %idx_dim, %inner : i32\n"
      << "          %dg_hwi = spirv.IMul %dst_dim, %dg_wi : i32\n";
  b216::emit_divmod_fast(out, "dgo", "%gidx", "%dg_hwi", "%dg_o", "%dg_r0");
  b216::emit_divmod_fast(out, "dgh", "%dg_r0", "%dg_wi", "%dg_h", "%dg_r1");
  b216::emit_divmod_fast(out, "dgw", "%dg_r1", "%inner", "%dg_w", "%dg_i");
  out << "          %dg_p2z = spirv.IEqual %p2, %c0 : i32\n"
      << "          %dg_dost = spirv.Select %dg_p2z, %dg_hwi, %p2 : i1, i32\n"
      << "          %dg_oo = spirv.IMul %dg_o, %dg_dost : i32\n"
      << "          %dg_dl = spirv.IAdd %dg_oo, %dg_r0 : i32\n"
      << "          %dg_diff = spirv.ISub %dg_w, %dg_h : i32\n"
      << "          %dg_hit = spirv.IEqual %dg_diff, %p0 : i32\n"
      << "          %dg_pos = spirv.SGreaterThanEqual %p0, %c0 : i32\n"
      << "          %dg_k = spirv.Select %dg_pos, %dg_h, %dg_w : i1, i32\n"
      // PyTorch diagonal_scatter src layout: [outer, inner, diag_len]
      << "          %dg_oi = spirv.IMul %dg_o, %inner : i32\n"
      << "          %dg_oi2 = spirv.IAdd %dg_oi, %dg_i : i32\n"
      << "          %dg_sl0 = spirv.IMul %dg_oi2, %p1 : i32\n"
      << "          %dg_sl = spirv.IAdd %dg_sl0, %dg_k : i32\n"
      << "          %dg_hb = spirv.Select %dg_hit, %c1, %c0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_hits, %dg_hb : i32\n"
      << "          spirv.Store \"Function\" %v_j, %dg_sl : i32\n"
      << "          spirv.Store \"Function\" %v_k, %dg_dl : i32\n"
      << "          spirv.Branch ^vw_idx_d\n"
      << "        ^vw_slsel:\n"
      << "          %ss_di = spirv.IMul %dst_dim, %inner : i32\n";
  b216::emit_divmod_fast(out, "sso", "%gidx", "%ss_di", "%ss_o", "%ss_r0");
  b216::emit_divmod_fast(out, "ssd", "%ss_r0", "%inner", "%ss_d", "%ss_i");
  out << "          %ss_p2z = spirv.IEqual %p2, %c0 : i32\n"
      << "          %ss_dost = spirv.Select %ss_p2z, %ss_di, %p2 : i1, i32\n"
      << "          %ss_oo = spirv.IMul %ss_o, %ss_dost : i32\n"
      << "          %ss_dl = spirv.IAdd %ss_oo, %ss_r0 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %ss_dl : i32\n"
      << "          %is_op2 = spirv.IEqual %op, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_op2, ^vw_sl, ^vw_sel\n"
      // op == 2: slice_scatter (idx_dim=start, p0=end, p1=step>=1)
      << "          ^vw_sl:\n"
      << "            %sl_ge = spirv.UGreaterThanEqual %ss_d, %idx_dim : i32\n"
      << "            %sl_lt = spirv.ULessThan %ss_d, %p0 : i32\n"
      << "            %sl_in = spirv.LogicalAnd %sl_ge, %sl_lt : i1\n"
      << "            %sl_df = spirv.ISub %ss_d, %idx_dim : i32\n"
      << "            %sl_stz = spirv.IEqual %p1, %c0 : i32\n"
      << "            %sl_st = spirv.Select %sl_stz, %c1, %p1 : i1, i32\n"
      << "            %sl_q = spirv.UDiv %sl_df, %sl_st : i32\n"
      << "            %sl_r = spirv.UMod %sl_df, %sl_st : i32\n"
      << "            %sl_rz = spirv.IEqual %sl_r, %c0 : i32\n"
      << "            %sl_hit = spirv.LogicalAnd %sl_in, %sl_rz : i1\n"
      << "            %sl_len0 = spirv.ISub %p0, %idx_dim : i32\n"
      << "            %sl_stm1 = spirv.ISub %sl_st, %c1 : i32\n"
      << "            %sl_num = spirv.IAdd %sl_len0, %sl_stm1 : i32\n"
      << "            %sl_sd = spirv.UDiv %sl_num, %sl_st : i32\n"
      << "            %sl_so0 = spirv.IMul %ss_o, %sl_sd : i32\n"
      << "            %sl_so1 = spirv.IAdd %sl_so0, %sl_q : i32\n"
      << "            %sl_so2 = spirv.IMul %sl_so1, %inner : i32\n"
      << "            %sl_si = spirv.IAdd %sl_so2, %ss_i : i32\n"
      << "            %sl_hb = spirv.Select %sl_hit, %c1, %c0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_hits, %sl_hb : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sl_si : i32\n"
      << "            spirv.Branch ^vw_ssd\n"
      // op == 3: select_scatter (idx_dim=select_idx)
      << "          ^vw_sel:\n"
      << "            %sel_hit = spirv.IEqual %ss_d, %idx_dim : i32\n"
      << "            %sel_so = spirv.IMul %ss_o, %inner : i32\n"
      << "            %sel_si = spirv.IAdd %sel_so, %ss_i : i32\n"
      << "            %sel_hb = spirv.Select %sel_hit, %c1, %c0 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_hits, %sel_hb : i32\n"
      << "            spirv.Store \"Function\" %v_j, %sel_si : i32\n"
      << "            spirv.Branch ^vw_ssd\n"
      << "          ^vw_ssd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vw_idx_d\n"
      << "        ^vw_idx_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Copy 1 element of raw byte width from src (if hit) or base (if !hit) to dst!
      << "        %vw_hb = spirv.Load \"Function\" %v_hits : i32\n"
      << "        %vw_hit = spirv.INotEqual %vw_hb, %c0 : i32\n"
      << "        %vw_sl = spirv.Load \"Function\" %v_j : i32\n"
      << "        %vw_dl = spirv.Load \"Function\" %v_k : i32\n"
      << "        %vw_si = spirv.IAdd %src_off, %vw_sl : i32\n"
      << "        %vw_bi = spirv.IAdd %base_off, %vw_dl : i32\n"
      << "        %vw_di = spirv.IAdd %dst_off, %vw_dl : i32\n"
      // Map dt (0=4B, 1=2B, 2=2B, 3=4B, 4=8B, 5=1B)
      << "        %vw_is4b = spirv.LogicalOr %is_f32, %is_i32 : i1\n"
      << "        %vw_is2b_0 = spirv.IEqual %dt, %c1 : i32\n"
      << "        %vw_is2b_1 = spirv.IEqual %dt, %c2 : i32\n"
      << "        %vw_is2b = spirv.LogicalOr %vw_is2b_0, %vw_is2b_1 : i1\n"
      << "        %vw_is8b = spirv.IEqual %dt, %c4 : i32\n";
  auto emit_vw_copy = [&](const std::string& t, const char* suf, const char* sbTy,
                          const char* elemTy) {
    out << "          %vwd_" << t << " = spirv.AccessChain %b0_" << suf << "[%c0, %vw_di] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %vw_hit, ^vwh_" << t << ", ^vwb_" << t << "\n"
        << "          ^vwh_" << t << ":\n"
        << "            %vws_" << t << " = spirv.AccessChain %b1_" << suf << "[%c0, %vw_si] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "            %vwsv_" << t << " = spirv.Load \"StorageBuffer\" %vws_" << t << " : " << elemTy << "\n"
        << "            spirv.Store \"StorageBuffer\" %vwd_" << t << ", %vwsv_" << t << " : " << elemTy << "\n"
        << "            spirv.Branch ^vwc_" << t << "\n"
        << "          ^vwb_" << t << ":\n"
        << "            %vwbp_" << t << " = spirv.AccessChain %b3_" << suf << "[%c0, %vw_bi] : " << sbTy << ", i32, i32 -> !spirv.ptr<" << elemTy << ", StorageBuffer>\n"
        << "            %vwbv_" << t << " = spirv.Load \"StorageBuffer\" %vwbp_" << t << " : " << elemTy << "\n"
        << "            spirv.Store \"StorageBuffer\" %vwd_" << t << ", %vwbv_" << t << " : " << elemTy << "\n"
        << "            spirv.Branch ^vwc_" << t << "\n"
        << "          ^vwc_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vw_is4b, ^vc4, ^vcn4\n"
      << "        ^vc4:\n";
  emit_vw_copy("4", "i32", b216::kSbI32Arr, "i32");
  out << "          spirv.Branch ^vcd\n"
      << "        ^vcn4:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vw_is2b, ^vc2, ^vc81\n"
      << "          ^vc2:\n";
  emit_vw_copy("2", "i16", b216::kSbI16, "i16");
  out << "            spirv.Branch ^vcn4d\n"
      << "          ^vc81:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %vw_is8b, ^vc8, ^vc1\n"
      << "            ^vc8:\n";
  emit_vw_copy("8", "v2i", b216::kSbV2I32, "vector<2xi32>");
  out << "              spirv.Branch ^vc81d\n"
      << "            ^vc1:\n";
  emit_vw_copy("1", "i8", b216::kSbI8, "i8");
  out << "              spirv.Branch ^vc81d\n"
      << "            ^vc81d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vcn4d\n"
      << "          ^vcn4d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vcd\n"
      << "        ^vcd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^op_d\n"
      << "      ^op_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shIdx";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << ", @arg" << i << "_i8, @arg" << i << "_i16, @arg" << i << "_i32, @arg" << i
        << "_f32, @arg" << i << "_v2i, @arg" << i << "_v4i, @arg" << i << "_v4f";
  }
  for (std::size_t i = 4U; i < 16U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #219: `metaflux_general_batchnorm_bwd_lds`
//   16 params = 10 SSBO (arg0..3 W/RW, arg4..9 R) + 6 PushConstant (24 B),
//   64 B LDS (`@shRed[16 x f32]`), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//   Retires ALL 18 remaining BatchNorm call sites of monolithic `general-batchnorm`:
//     sub 0: bwd_red_1s        (1 WG/channel, 1-barrier dual sum_dy + sum_dy_xmu + dgamma/dbeta)
//     sub 1: bwd_red_stage1    (grid=(num_tiles, C), split-N partial reductions!)
//     sub 2: bwd_red_stage2    (grid=(C, 1), merge partials -> sum_dy/sum_dy_xmu/dgamma/dbeta)
//     sub 3: bwd_dx            (vectorized v4f/v4i/v2i + scalar train/eval dx!)
//     sub 4: fwd_stats_1s      (single-pass Chan/Welford 1-barrier + running stats update!)
//     sub 5: fwd_stats_stage1  (grid=(num_tiles, C), split-N Chan/Welford partials!)
//     sub 6: fwd_stats_stage2  (grid=(C, 1), merge Chan/Welford partials + running stats!)
//     sub 7: fwd_transform     (vectorized v4f/v4i/v2i + scalar forward normalize+affine!).
// =============================================================================
std::string build_b216_batchnorm_bwd_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgRed = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";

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
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n";
  for (std::size_t i = 0U; i < 10U; ++i) {
    const char* const nw = (i >= 4U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : " << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : " << b216::kSbI16 << "\n";
    if (i == 0U || i == 4U || i == 5U) {
      out << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : " << b216::kSbV4F32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : " << b216::kSbV2I32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : " << b216::kSbV4I32 << "\n";
    }
  }
  for (std::size_t i = 10U; i < 16U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_n = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_val = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c2048 = spirv.Constant 2048 : i32\n"
      << "    %c4095 = spirv.Constant 4095 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sgsz = spirv.Load \"Input\" %sgs_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %widx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %widy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %is64 = spirv.IEqual %sgsz, %c64 : i32\n"
      << "    %wsh = spirv.Select %is64, %c6, %c5 : i1, i32\n"
      << "    %wp = spirv.ShiftRightLogical %tid, %wsh : i32, i32\n"
      << "    %lnm = spirv.ISub %sgsz, %c1 : i32\n"
      << "    %ln = spirv.BitwiseAnd %tid, %lnm : i32\n"
      << "    %ln0 = spirv.IEqual %ln, %c0 : i32\n";
  for (std::size_t i = 0U; i < 10U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16 << "\n";
    if (i == 0U || i == 4U || i == 5U) {
      out << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32 << "\n"
          << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b216::kSbV2I32 << "\n"
          << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32 << "\n";
    }
  }
  const char* const pnames[6] = {"flags", "N", "C", "S", "eps_bits", "arg15"};
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << "    %pp" << i << " = spirv.mlir.addressof @arg" << (i + 10U) << " : " << b216::kSbI32 << "\n"
        << "    %pp" << i << "_0 = spirv.AccessChain %pp" << i << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %pp" << i << "_0 : i32\n";
  }
  out << "    %eps_f = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %mom_f = spirv.Bitcast %arg15 : i32 to f32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %sm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub_m = spirv.BitwiseAnd %sm_s, %c7 : i32\n"
      << "    %hw_m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %has_w = spirv.INotEqual %hw_m, %c0 : i32\n"
      << "    %hb_m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %has_b = spirv.INotEqual %hb_m, %c0 : i32\n"
      << "    %af_m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %aff_f32 = spirv.INotEqual %af_m, %c0 : i32\n"
      << "    %tr_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %tr_flag = spirv.INotEqual %tr_m, %c0 : i32\n"
      << "    %ur_m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %upd_run = spirv.INotEqual %ur_m, %c0 : i32\n"
      << "    %v4_m = spirv.BitwiseAnd %flags, %c1024 : i32\n"
      << "    %vec4_ok = spirv.INotEqual %v4_m, %c0 : i32\n"
      << "    %v8_m = spirv.BitwiseAnd %flags, %c2048 : i32\n"
      << "    %vec8_ok = spirv.INotEqual %v8_m, %c0 : i32\n"
      << "    %sd_m = spirv.BitwiseAnd %flags, %c4096 : i32\n"
      << "    %want_sdy = spirv.INotEqual %sd_m, %c0 : i32\n"
      << "    %nt_s = spirv.ShiftRightLogical %flags, %c16 : i32, i32\n"
      << "    %num_tiles = spirv.BitwiseAnd %nt_s, %c4095 : i32\n"
      << "    %is_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %is_bf16 = spirv.IEqual %dt, %c1 : i32\n"
      << "    %aff_use32 = spirv.LogicalOr %is_f32, %aff_f32 : i1\n"
      << "    %CS = spirv.IMul %C, %S : i32\n"
      << "    %NS = spirv.IMul %N, %S : i32\n";

  // Helpers: load/store scalar element of dt (0/1/2) or affine (aff_use32)
  auto emit_ld_dt = [&](const std::string& t, int bi, const std::string& idx,
                        const std::string& use32_flag) {
    const std::string bs = std::to_string(bi);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << use32_flag << ", ^ld32_" << t << ", ^ld16_" << t << "\n"
        << "            ^ld32_" << t << ":\n";
    b216::emit_load_f32_dt(out, t + "_f", 0, ("%b" + bs + "_f32").c_str(), ("%b" + bs + "_i16").c_str(), idx, "%lf32_" + t);
    out << "              spirv.Store \"Function\" %v_val, %lf32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ld16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain %b" << bs << "_i16[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh16_" << t << " : i16 to f16\n"
        << "              %lff_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lv16_" << t << " = spirv.Select %is_bf16, %lbf_" << t << ", %lff_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_val, %lv16_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  auto emit_st_dt = [&](const std::string& t, int bi, const std::string& idx,
                        const std::string& fv, const std::string& use32_flag) {
    const std::string bs = std::to_string(bi);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << use32_flag << ", ^st32_" << t << ", ^st16_" << t << "\n"
        << "            ^st32_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_f", 0, ("%b" + bs + "_f32").c_str(), ("%b" + bs + "_i16").c_str(), idx, fv);
    out << "              spirv.Branch ^std_" << t << "\n"
        << "            ^st16_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_bf16, ^stb_" << t << ", ^sth_" << t << "\n"
        << "              ^stb_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_b", 1, ("%b" + bs + "_f32").c_str(), ("%b" + bs + "_i16").c_str(), idx, fv);
    out << "                spirv.Branch ^st16d_" << t << "\n"
        << "              ^sth_" << t << ":\n";
    b216::emit_store_f32_dt(out, t + "_h", 2, ("%b" + bs + "_f32").c_str(), ("%b" + bs + "_i16").c_str(), idx, fv);
    out << "                spirv.Branch ^st16d_" << t << "\n"
        << "              ^st16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^std_" << t << "\n"
        << "            ^std_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: 1-barrier Wave32/64 portable dual WG sum (s0 -> @shRed[0..3], s1 -> @shRed[4..7])!
  auto emit_wg_dual_sum = [&](const std::string& t, const std::string& i0, const std::string& i1,
                              const std::string& o0, const std::string& o1) {
    out << "            %dm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
        << "            %d64_0_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << i0 << ", %dm32_" << t << " : f32, i32\n"
        << "            %d64_1_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << i1 << ", %dm32_" << t << " : f32, i32\n"
        << "            %da64_0_" << t << " = spirv.FAdd " << i0 << ", %d64_0_" << t << " : f32\n"
        << "            %da64_1_" << t << " = spirv.FAdd " << i1 << ", %d64_1_" << t << " : f32\n"
        << "            %dc0_" << t << " = spirv.Select %is64, %da64_0_" << t << ", " << i0 << " : i1, f32\n"
        << "            %dc1_" << t << " = spirv.Select %is64, %da64_1_" << t << ", " << i1 << " : i1, f32\n";
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string c0 = "%dc0_" + t, c1 = "%dc1_" + t;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = t + "_s" + std::to_string(s);
      out << "            %" << sp << "_0 = spirv.GroupNonUniformShuffleXor <Subgroup> " << c0 << ", " << masks[s] << " : f32, i32\n"
          << "            %" << sp << "_1 = spirv.GroupNonUniformShuffleXor <Subgroup> " << c1 << ", " << masks[s] << " : f32, i32\n"
          << "            %" << sp << "_n0 = spirv.FAdd " << c0 << ", %" << sp << "_0 : f32\n"
          << "            %" << sp << "_n1 = spirv.FAdd " << c1 << ", %" << sp << "_1 : f32\n";
      c0 = "%" + sp + "_n0";
      c1 = "%" + sp + "_n1";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ln0, ^dws_" << t << ", ^dwe_" << t << "\n"
        << "            ^dws_" << t << ":\n"
        << "              %dwp0_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %dwp0_" << t << ", " << c0 << " : f32\n"
        << "              %dw1i_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
        << "              %dwp1_" << t << " = spirv.AccessChain %shRed[%dw1i_" << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %dwp1_" << t << ", " << c1 << " : f32\n"
        << "              spirv.Branch ^dwe_" << t << "\n"
        << "            ^dwe_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %drc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
          << "            %dp0_" << w << "_" << t << " = spirv.AccessChain %shRed[%c" << w << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %dp1_" << w << "_" << t << " = spirv.AccessChain %shRed[%drc" << w << "_" << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "            %dv0_" << w << "_" << t << " = spirv.Load \"Workgroup\" %dp0_" << w << "_" << t << " : f32\n"
          << "            %dv1_" << w << "_" << t << " = spirv.Load \"Workgroup\" %dp1_" << w << "_" << t << " : f32\n";
    }
    out << "            %ds0a_" << t << " = spirv.FAdd %dv0_0_" << t << ", %dv0_1_" << t << " : f32\n"
        << "            %ds0b_" << t << " = spirv.FAdd %dv0_2_" << t << ", %dv0_3_" << t << " : f32\n"
        << "            %ds0c_" << t << " = spirv.FAdd %ds0a_" << t << ", %ds0b_" << t << " : f32\n"
        << "            " << o0 << " = spirv.Select %is64, %ds0a_" << t << ", %ds0c_" << t << " : i1, f32\n"
        << "            %ds1a_" << t << " = spirv.FAdd %dv1_0_" << t << ", %dv1_1_" << t << " : f32\n"
        << "            %ds1b_" << t << " = spirv.FAdd %dv1_2_" << t << ", %dv1_3_" << t << " : f32\n"
        << "            %ds1c_" << t << " = spirv.FAdd %ds1a_" << t << ", %ds1b_" << t << " : f32\n"
        << "            " << o1 << " = spirv.Select %is64, %ds1a_" << t << ", %ds1c_" << t << " : i1, f32\n";
  };

  // Helper: emit bwd_red scan over n in [n_start, n_end) for channel `c_ssa` & `mean_ssa`
  // Accumulates into %v_a0 (sum_dy) and %v_a1 (sum_dy_xmu) using 16B v4f / 16B v4i / scalar!
  auto emit_bwd_red_scan = [&](const std::string& t, const std::string& c_s,
                               const std::string& n0_s, const std::string& n1_s,
                               const std::string& mean_s) {
    out << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
        << "            %br_v4f_" << t << " = spirv.LogicalAnd %is_f32, %vec4_ok : i1\n"
        << "            %br_nf32_" << t << " = spirv.LogicalNot %is_f32 : i1\n"
        << "            %br_v8h_" << t << " = spirv.LogicalAnd %br_nf32_" << t << ", %vec8_ok : i1\n"
        << "            %br_cs_" << t << " = spirv.IMul " << c_s << ", %S : i32\n"
        << "            spirv.Store \"Function\" %v_n, " << n0_s << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %br_v4f_" << t << ", ^br4_" << t << ", ^brn4_" << t << "\n"
        // F32 16B v4f path
        << "            ^br4_" << t << ":\n"
        << "              %br4_S4_" << t << " = spirv.ShiftRightLogical %S, %c2 : i32, i32\n"
        << "              %br4_CS4_" << t << " = spirv.ShiftRightLogical %CS, %c2 : i32, i32\n"
        << "              %br4_cb_" << t << " = spirv.ShiftRightLogical %br_cs_" << t << ", %c2 : i32, i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^br4n_h_" << t << "\n"
        << "              ^br4n_h_" << t << ":\n"
        << "                %br4_n_" << t << " = spirv.Load \"Function\" %v_n : i32\n"
        << "                %br4_nlt_" << t << " = spirv.ULessThan %br4_n_" << t << ", " << n1_s << " : i32\n"
        << "                spirv.BranchConditional %br4_nlt_" << t << ", ^br4n_b_" << t << ", ^br4n_e_" << t << "\n"
        << "              ^br4n_b_" << t << ":\n"
        << "                %br4_no_" << t << " = spirv.IMul %br4_n_" << t << ", %br4_CS4_" << t << " : i32\n"
        << "                %br4_nb_" << t << " = spirv.IAdd %br4_no_" << t << ", %br4_cb_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^br4s_h_" << t << "\n"
        << "                ^br4s_h_" << t << ":\n"
        << "                  %br4_s_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %br4_slt_" << t << " = spirv.ULessThan %br4_s_" << t << ", %br4_S4_" << t << " : i32\n"
        << "                  spirv.BranchConditional %br4_slt_" << t << ", ^br4s_b_" << t << ", ^br4s_e_" << t << "\n"
        << "                ^br4s_b_" << t << ":\n"
        << "                  %br4_vi_" << t << " = spirv.IAdd %br4_nb_" << t << ", %br4_s_" << t << " : i32\n"
        << "                  %br4_xp_" << t << " = spirv.AccessChain %b4_v4f[%c0, %br4_vi_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %br4_dp_" << t << " = spirv.AccessChain %b5_v4f[%c0, %br4_vi_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %br4_xv_" << t << " = spirv.Load \"StorageBuffer\" %br4_xp_" << t << " : vector<4xf32>\n"
        << "                  %br4_dv_" << t << " = spirv.Load \"StorageBuffer\" %br4_dp_" << t << " : vector<4xf32>\n"
        << "                  %br4_a0_" << t << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %br4_a1_" << t << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string a0 = "%br4_a0_" + t, a1 = "%br4_a1_" + t;
    for (int k = 0; k < 4; ++k) {
      const std::string ks = t + "_" + std::to_string(k);
      out << "                  %br4x_" << ks << " = spirv.CompositeExtract %br4_xv_" << t << "[" << k << " : i32] : vector<4xf32>\n"
          << "                  %br4d_" << ks << " = spirv.CompositeExtract %br4_dv_" << t << "[" << k << " : i32] : vector<4xf32>\n"
          << "                  %br4xm_" << ks << " = spirv.FSub %br4x_" << ks << ", " << mean_s << " : f32\n"
          << "                  %br4n0_" << ks << " = spirv.FAdd " << a0 << ", %br4d_" << ks << " : f32\n"
          << "                  %br4n1_" << ks << " = spirv.GL.Fma %br4d_" << ks << ", %br4xm_" << ks << ", " << a1 << " : f32\n";
      a0 = "%br4n0_" + ks;
      a1 = "%br4n1_" + ks;
    }
    out << "                  spirv.Store \"Function\" %v_a0, " << a0 << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a1, " << a1 << " : f32\n"
        << "                  spirv.Branch ^br4s_c_" << t << "\n"
        << "                ^br4s_c_" << t << ":\n"
        << "                  %br4_sn_" << t << " = spirv.IAdd %br4_s_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %br4_sn_" << t << " : i32\n"
        << "                  spirv.Branch ^br4s_h_" << t << "\n"
        << "                ^br4s_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^br4n_c_" << t << "\n"
        << "              ^br4n_c_" << t << ":\n"
        << "                %br4_nn_" << t << " = spirv.IAdd %br4_n_" << t << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_n, %br4_nn_" << t << " : i32\n"
        << "                spirv.Branch ^br4n_h_" << t << "\n"
        << "              ^br4n_e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^brd_" << t << "\n"
        // 16b 16B v4i (8x16b) or scalar
        << "            ^brn4_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %br_v8h_" << t << ", ^br8_" << t << ", ^brsc_" << t << "\n"
        << "              ^br8_" << t << ":\n"
        << "                %br8_S8_" << t << " = spirv.ShiftRightLogical %S, %c3 : i32, i32\n"
        << "                %br8_CS8_" << t << " = spirv.ShiftRightLogical %CS, %c3 : i32, i32\n"
        << "                %br8_cb_" << t << " = spirv.ShiftRightLogical %br_cs_" << t << ", %c3 : i32, i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^br8n_h_" << t << "\n"
        << "                ^br8n_h_" << t << ":\n"
        << "                  %br8_n_" << t << " = spirv.Load \"Function\" %v_n : i32\n"
        << "                  %br8_nlt_" << t << " = spirv.ULessThan %br8_n_" << t << ", " << n1_s << " : i32\n"
        << "                  spirv.BranchConditional %br8_nlt_" << t << ", ^br8n_b_" << t << ", ^br8n_e_" << t << "\n"
        << "                ^br8n_b_" << t << ":\n"
        << "                  %br8_no_" << t << " = spirv.IMul %br8_n_" << t << ", %br8_CS8_" << t << " : i32\n"
        << "                  %br8_nb_" << t << " = spirv.IAdd %br8_no_" << t << ", %br8_cb_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^br8s_h_" << t << "\n"
        << "                  ^br8s_h_" << t << ":\n"
        << "                    %br8_s_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %br8_slt_" << t << " = spirv.ULessThan %br8_s_" << t << ", %br8_S8_" << t << " : i32\n"
        << "                    spirv.BranchConditional %br8_slt_" << t << ", ^br8s_b_" << t << ", ^br8s_e_" << t << "\n"
        << "                  ^br8s_b_" << t << ":\n"
        << "                    %br8_vi_" << t << " = spirv.IAdd %br8_nb_" << t << ", %br8_s_" << t << " : i32\n"
        << "                    %br8_xp_" << t << " = spirv.AccessChain %b4_v4i[%c0, %br8_vi_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                    %br8_dp_" << t << " = spirv.AccessChain %b5_v4i[%c0, %br8_vi_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                    %br8_xv_" << t << " = spirv.Load \"StorageBuffer\" %br8_xp_" << t << " : vector<4xi32>\n"
        << "                    %br8_dv_" << t << " = spirv.Load \"StorageBuffer\" %br8_dp_" << t << " : vector<4xi32>\n"
        << "                    %br8_a0_" << t << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %br8_a1_" << t << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string ba0 = "%br8_a0_" + t, ba1 = "%br8_a1_" + t;
    for (int w = 0; w < 4; ++w) {
      const std::string ws = t + "_w" + std::to_string(w);
      out << "                    %br8xw_" << ws << " = spirv.CompositeExtract %br8_xv_" << t << "[" << w << " : i32] : vector<4xi32>\n"
          << "                    %br8dw_" << ws << " = spirv.CompositeExtract %br8_dv_" << t << "[" << w << " : i32] : vector<4xi32>\n";
      b216::emit_unpack_i32_2f(out, ws + "xb", 1, "%br8xw_" + ws, "%br8xb0_" + ws, "%br8xb1_" + ws);
      b216::emit_unpack_i32_2f(out, ws + "xh", 2, "%br8xw_" + ws, "%br8xh0_" + ws, "%br8xh1_" + ws);
      b216::emit_unpack_i32_2f(out, ws + "db", 1, "%br8dw_" + ws, "%br8db0_" + ws, "%br8db1_" + ws);
      b216::emit_unpack_i32_2f(out, ws + "dh", 2, "%br8dw_" + ws, "%br8dh0_" + ws, "%br8dh1_" + ws);
      for (int h = 0; h < 2; ++h) {
        const std::string hs = ws + "_" + std::to_string(h);
        out << "                    %br8x_" << hs << " = spirv.Select %is_bf16, %br8xb" << h << "_" << ws << ", %br8xh" << h << "_" << ws << " : i1, f32\n"
            << "                    %br8d_" << hs << " = spirv.Select %is_bf16, %br8db" << h << "_" << ws << ", %br8dh" << h << "_" << ws << " : i1, f32\n"
            << "                    %br8xm_" << hs << " = spirv.FSub %br8x_" << hs << ", " << mean_s << " : f32\n"
            << "                    %br8n0_" << hs << " = spirv.FAdd " << ba0 << ", %br8d_" << hs << " : f32\n"
            << "                    %br8n1_" << hs << " = spirv.GL.Fma %br8d_" << hs << ", %br8xm_" << hs << ", " << ba1 << " : f32\n";
        ba0 = "%br8n0_" + hs;
        ba1 = "%br8n1_" + hs;
      }
    }
    out << "                    spirv.Store \"Function\" %v_a0, " << ba0 << " : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, " << ba1 << " : f32\n"
        << "                    spirv.Branch ^br8s_c_" << t << "\n"
        << "                  ^br8s_c_" << t << ":\n"
        << "                    %br8_sn_" << t << " = spirv.IAdd %br8_s_" << t << ", %c128 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %br8_sn_" << t << " : i32\n"
        << "                    spirv.Branch ^br8s_h_" << t << "\n"
        << "                  ^br8s_e_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^br8n_c_" << t << "\n"
        << "                ^br8n_c_" << t << ":\n"
        << "                  %br8_nn_" << t << " = spirv.IAdd %br8_n_" << t << ", %c1 : i32\n"
        << "                  spirv.Store \"Function\" %v_n, %br8_nn_" << t << " : i32\n"
        << "                  spirv.Branch ^br8n_h_" << t << "\n"
        << "                ^br8n_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^brn4d_" << t << "\n"
        // Scalar flattened [n0..n1) x [0..S) scan (coalesced across 128 threads even when S < 128!)
        << "              ^brsc_" << t << ":\n"
        << "                %brs_dn_" << t << " = spirv.ISub " << n1_s << ", " << n0_s << " : i32\n"
        << "                %brs_tot_" << t << " = spirv.IMul %brs_dn_" << t << ", %S : i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^brsl_h_" << t << "\n"
        << "                ^brsl_h_" << t << ":\n"
        << "                  %brs_k_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %brs_lt_" << t << " = spirv.ULessThan %brs_k_" << t << ", %brs_tot_" << t << " : i32\n"
        << "                  spirv.BranchConditional %brs_lt_" << t << ", ^brsl_b_" << t << ", ^brsl_e_" << t << "\n"
        << "                ^brsl_b_" << t << ":\n";
    b216::emit_divmod_fast(out, "brs_" + t, "%brs_k_" + t, "%S", "%brs_nl_" + t, "%brs_si_" + t);
    out << "                  %brs_n_" << t << " = spirv.IAdd " << n0_s << ", %brs_nl_" << t << " : i32\n"
        << "                  %brs_no_" << t << " = spirv.IMul %brs_n_" << t << ", %CS : i32\n"
        << "                  %brs_b0_" << t << " = spirv.IAdd %brs_no_" << t << ", %br_cs_" << t << " : i32\n"
        << "                  %brs_gi_" << t << " = spirv.IAdd %brs_b0_" << t << ", %brs_si_" << t << " : i32\n";
    emit_ld_dt("brsx_" + t, 4, "%brs_gi_" + t, "%is_f32");
    out << "                  %brs_x_" << t << " = spirv.Load \"Function\" %v_val : f32\n";
    emit_ld_dt("brsd_" + t, 5, "%brs_gi_" + t, "%is_f32");
    out << "                  %brs_d_" << t << " = spirv.Load \"Function\" %v_val : f32\n"
        << "                  %brs_xm_" << t << " = spirv.FSub %brs_x_" << t << ", " << mean_s << " : f32\n"
        << "                  %brs_a0_" << t << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %brs_a1_" << t << " = spirv.Load \"Function\" %v_a1 : f32\n"
        << "                  %brs_n0_" << t << " = spirv.FAdd %brs_a0_" << t << ", %brs_d_" << t << " : f32\n"
        << "                  %brs_n1_" << t << " = spirv.GL.Fma %brs_d_" << t << ", %brs_xm_" << t << ", %brs_a1_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a0, %brs_n0_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a1, %brs_n1_" << t << " : f32\n"
        << "                  spirv.Branch ^brsl_c_" << t << "\n"
        << "                ^brsl_c_" << t << ":\n"
        << "                  %brs_kn_" << t << " = spirv.IAdd %brs_k_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %brs_kn_" << t << " : i32\n"
        << "                  spirv.Branch ^brsl_h_" << t << "\n"
        << "                ^brsl_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^brn4d_" << t << "\n"
        << "              ^brn4d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^brd_" << t << "\n"
        << "            ^brd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: write final bwd_red outputs (sub 0 & sub 2) on thread 0
  auto emit_bwd_red_store = [&](const std::string& t, const std::string& c_s,
                                const std::string& sdy_s, const std::string& sdyx_s) {
    out << "            %bws_t0_" << t << " = spirv.IEqual %tid, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %bws_t0_" << t << ", ^bws_g_" << t << ", ^bws_e_" << t << "\n"
        << "            ^bws_g_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %want_sdy, ^bws_sd_" << t << ", ^bws_sdd_" << t << "\n"
        << "              ^bws_sd_" << t << ":\n"
        << "                %bws_p0_" << t << " = spirv.AccessChain %b0_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %bws_p1_" << t << " = spirv.AccessChain %b1_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %bws_p0_" << t << ", " << sdy_s << " : f32\n"
        << "                spirv.Store \"StorageBuffer\" %bws_p1_" << t << ", " << sdyx_s << " : f32\n"
        << "                spirv.Branch ^bws_sdd_" << t << "\n"
        << "              ^bws_sdd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_w, ^bws_dw_" << t << ", ^bws_dwd_" << t << "\n"
        << "              ^bws_dw_" << t << ":\n"
        << "                %bws_ip_" << t << " = spirv.AccessChain %b7_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %bws_iv_" << t << " = spirv.Load \"StorageBuffer\" %bws_ip_" << t << " : f32\n"
        << "                %bws_dwv_" << t << " = spirv.FMul " << sdyx_s << ", %bws_iv_" << t << " : f32\n";
    emit_st_dt("bwsdw_" + t, 2, c_s, "%bws_dwv_" + t, "%aff_use32");
    out << "                spirv.Branch ^bws_dwd_" << t << "\n"
        << "              ^bws_dwd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_b, ^bws_db_" << t << ", ^bws_dbd_" << t << "\n"
        << "              ^bws_db_" << t << ":\n";
    emit_st_dt("bwsdb_" + t, 3, c_s, sdy_s, "%aff_use32");
    out << "                spirv.Branch ^bws_dbd_" << t << "\n"
        << "              ^bws_dbd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bws_e_" << t << "\n"
        << "            ^bws_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper: single-pass x0-shifted Chan/Welford scan over n in [n0, n1) for channel c
  auto emit_fwd_stats_scan = [&](const std::string& t, const std::string& c_s,
                                 const std::string& n0_s, const std::string& n1_s,
                                 const std::string& out_n, const std::string& out_m,
                                 const std::string& out_m2) {
    out << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_x0, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
        << "            %fs_v4f_" << t << " = spirv.LogicalAnd %is_f32, %vec4_ok : i1\n"
        << "            %fs_nf32_" << t << " = spirv.LogicalNot %is_f32 : i1\n"
        << "            %fs_v8h_" << t << " = spirv.LogicalAnd %fs_nf32_" << t << ", %vec8_ok : i1\n"
        << "            %fs_cs_" << t << " = spirv.IMul " << c_s << ", %S : i32\n"
        << "            spirv.Store \"Function\" %v_n, " << n0_s << " : i32\n";
    auto emit_welf_add = [&](const std::string& wt, const std::string* e, int cnt) {
      out << "                  %wc0_" << wt << " = spirv.Load \"Function\" %v_cnt : i32\n"
          << "                  %wf0_" << wt << " = spirv.IEqual %wc0_" << wt << ", %c0 : i32\n"
          << "                  %wxp_" << wt << " = spirv.Load \"Function\" %v_x0 : f32\n"
          << "                  %wx0_" << wt << " = spirv.Select %wf0_" << wt << ", " << e[0] << ", %wxp_" << wt << " : i1, f32\n"
          << "                  spirv.Store \"Function\" %v_x0, %wx0_" << wt << " : f32\n"
          << "                  %ws1_" << wt << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                  %ws2_" << wt << " = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string s1 = "%ws1_" + wt, s2 = "%ws2_" + wt;
      for (int k = 0; k < cnt; ++k) {
        const std::string ks = wt + "_" + std::to_string(k);
        out << "                  %wd_" << ks << " = spirv.FSub " << e[k] << ", %wx0_" << wt << " : f32\n"
            << "                  %wn1_" << ks << " = spirv.FAdd " << s1 << ", %wd_" << ks << " : f32\n"
            << "                  %wn2_" << ks << " = spirv.GL.Fma %wd_" << ks << ", %wd_" << ks << ", " << s2 << " : f32\n";
        s1 = "%wn1_" + ks;
        s2 = "%wn2_" + ks;
      }
      out << "                  %wck_" << wt << " = spirv.Constant " << cnt << " : i32\n"
          << "                  %wcn_" << wt << " = spirv.IAdd %wc0_" << wt << ", %wck_" << wt << " : i32\n"
          << "                  spirv.Store \"Function\" %v_a0, " << s1 << " : f32\n"
          << "                  spirv.Store \"Function\" %v_a1, " << s2 << " : f32\n"
          << "                  spirv.Store \"Function\" %v_cnt, %wcn_" << wt << " : i32\n";
    };
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fs_v4f_" << t << ", ^fs4_" << t << ", ^fsn4_" << t << "\n"
        << "            ^fs4_" << t << ":\n"
        << "              %fs4_S4_" << t << " = spirv.ShiftRightLogical %S, %c2 : i32, i32\n"
        << "              %fs4_CS4_" << t << " = spirv.ShiftRightLogical %CS, %c2 : i32, i32\n"
        << "              %fs4_cb_" << t << " = spirv.ShiftRightLogical %fs_cs_" << t << ", %c2 : i32, i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^fs4n_h_" << t << "\n"
        << "              ^fs4n_h_" << t << ":\n"
        << "                %fs4_n_" << t << " = spirv.Load \"Function\" %v_n : i32\n"
        << "                %fs4_nlt_" << t << " = spirv.ULessThan %fs4_n_" << t << ", " << n1_s << " : i32\n"
        << "                spirv.BranchConditional %fs4_nlt_" << t << ", ^fs4n_b_" << t << ", ^fs4n_e_" << t << "\n"
        << "              ^fs4n_b_" << t << ":\n"
        << "                %fs4_no_" << t << " = spirv.IMul %fs4_n_" << t << ", %fs4_CS4_" << t << " : i32\n"
        << "                %fs4_nb_" << t << " = spirv.IAdd %fs4_no_" << t << ", %fs4_cb_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^fs4s_h_" << t << "\n"
        << "                ^fs4s_h_" << t << ":\n"
        << "                  %fs4_s_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %fs4_slt_" << t << " = spirv.ULessThan %fs4_s_" << t << ", %fs4_S4_" << t << " : i32\n"
        << "                  spirv.BranchConditional %fs4_slt_" << t << ", ^fs4s_b_" << t << ", ^fs4s_e_" << t << "\n"
        << "                ^fs4s_b_" << t << ":\n"
        << "                  %fs4_vi_" << t << " = spirv.IAdd %fs4_nb_" << t << ", %fs4_s_" << t << " : i32\n"
        << "                  %fs4_xp_" << t << " = spirv.AccessChain %b4_v4f[%c0, %fs4_vi_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                  %fs4_xv_" << t << " = spirv.Load \"StorageBuffer\" %fs4_xp_" << t << " : vector<4xf32>\n";
    std::string fe4[4];
    for (int k = 0; k < 4; ++k) {
      fe4[k] = "%fs4x" + std::to_string(k) + "_" + t;
      out << "                  " << fe4[k] << " = spirv.CompositeExtract %fs4_xv_" << t << "[" << k << " : i32] : vector<4xf32>\n";
    }
    emit_welf_add("fs4_" + t, fe4, 4);
    out << "                  spirv.Branch ^fs4s_c_" << t << "\n"
        << "                ^fs4s_c_" << t << ":\n"
        << "                  %fs4_sn_" << t << " = spirv.IAdd %fs4_s_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %fs4_sn_" << t << " : i32\n"
        << "                  spirv.Branch ^fs4s_h_" << t << "\n"
        << "                ^fs4s_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fs4n_c_" << t << "\n"
        << "              ^fs4n_c_" << t << ":\n"
        << "                %fs4_nn_" << t << " = spirv.IAdd %fs4_n_" << t << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_n, %fs4_nn_" << t << " : i32\n"
        << "                spirv.Branch ^fs4n_h_" << t << "\n"
        << "              ^fs4n_e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^fsd_" << t << "\n"
        << "            ^fsn4_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fs_v8h_" << t << ", ^fs8_" << t << ", ^fssc_" << t << "\n"
        << "              ^fs8_" << t << ":\n"
        << "                %fs8_S8_" << t << " = spirv.ShiftRightLogical %S, %c3 : i32, i32\n"
        << "                %fs8_CS8_" << t << " = spirv.ShiftRightLogical %CS, %c3 : i32, i32\n"
        << "                %fs8_cb_" << t << " = spirv.ShiftRightLogical %fs_cs_" << t << ", %c3 : i32, i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^fs8n_h_" << t << "\n"
        << "                ^fs8n_h_" << t << ":\n"
        << "                  %fs8_n_" << t << " = spirv.Load \"Function\" %v_n : i32\n"
        << "                  %fs8_nlt_" << t << " = spirv.ULessThan %fs8_n_" << t << ", " << n1_s << " : i32\n"
        << "                  spirv.BranchConditional %fs8_nlt_" << t << ", ^fs8n_b_" << t << ", ^fs8n_e_" << t << "\n"
        << "                ^fs8n_b_" << t << ":\n"
        << "                  %fs8_no_" << t << " = spirv.IMul %fs8_n_" << t << ", %fs8_CS8_" << t << " : i32\n"
        << "                  %fs8_nb_" << t << " = spirv.IAdd %fs8_no_" << t << ", %fs8_cb_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^fs8s_h_" << t << "\n"
        << "                  ^fs8s_h_" << t << ":\n"
        << "                    %fs8_s_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %fs8_slt_" << t << " = spirv.ULessThan %fs8_s_" << t << ", %fs8_S8_" << t << " : i32\n"
        << "                    spirv.BranchConditional %fs8_slt_" << t << ", ^fs8s_b_" << t << ", ^fs8s_e_" << t << "\n"
        << "                  ^fs8s_b_" << t << ":\n"
        << "                    %fs8_vi_" << t << " = spirv.IAdd %fs8_nb_" << t << ", %fs8_s_" << t << " : i32\n"
        << "                    %fs8_xp_" << t << " = spirv.AccessChain %b4_v4i[%c0, %fs8_vi_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                    %fs8_xv_" << t << " = spirv.Load \"StorageBuffer\" %fs8_xp_" << t << " : vector<4xi32>\n";
    std::string fe8[8];
    for (int w = 0; w < 4; ++w) {
      const std::string ws = t + "_w" + std::to_string(w);
      out << "                    %fs8w_" << ws << " = spirv.CompositeExtract %fs8_xv_" << t << "[" << w << " : i32] : vector<4xi32>\n";
      b216::emit_unpack_i32_2f(out, ws + "b", 1, "%fs8w_" + ws, "%fs8b0_" + ws, "%fs8b1_" + ws);
      b216::emit_unpack_i32_2f(out, ws + "h", 2, "%fs8w_" + ws, "%fs8h0_" + ws, "%fs8h1_" + ws);
      fe8[w * 2] = "%fs8e" + std::to_string(w * 2) + "_" + t;
      fe8[w * 2 + 1] = "%fs8e" + std::to_string(w * 2 + 1) + "_" + t;
      out << "                    " << fe8[w * 2] << " = spirv.Select %is_bf16, %fs8b0_" << ws << ", %fs8h0_" << ws << " : i1, f32\n"
          << "                    " << fe8[w * 2 + 1] << " = spirv.Select %is_bf16, %fs8b1_" << ws << ", %fs8h1_" << ws << " : i1, f32\n";
    }
    emit_welf_add("fs8_" + t, fe8, 8);
    out << "                    spirv.Branch ^fs8s_c_" << t << "\n"
        << "                  ^fs8s_c_" << t << ":\n"
        << "                    %fs8_sn_" << t << " = spirv.IAdd %fs8_s_" << t << ", %c128 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %fs8_sn_" << t << " : i32\n"
        << "                    spirv.Branch ^fs8s_h_" << t << "\n"
        << "                  ^fs8s_e_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^fs8n_c_" << t << "\n"
        << "                ^fs8n_c_" << t << ":\n"
        << "                  %fs8_nn_" << t << " = spirv.IAdd %fs8_n_" << t << ", %c1 : i32\n"
        << "                  spirv.Store \"Function\" %v_n, %fs8_nn_" << t << " : i32\n"
        << "                  spirv.Branch ^fs8n_h_" << t << "\n"
        << "                ^fs8n_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fsn4d_" << t << "\n"
        << "              ^fssc_" << t << ":\n"
        << "                %fss_dn_" << t << " = spirv.ISub " << n1_s << ", " << n0_s << " : i32\n"
        << "                %fss_tot_" << t << " = spirv.IMul %fss_dn_" << t << ", %S : i32\n"
        << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^fssl_h_" << t << "\n"
        << "                ^fssl_h_" << t << ":\n"
        << "                  %fss_k_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %fss_lt_" << t << " = spirv.ULessThan %fss_k_" << t << ", %fss_tot_" << t << " : i32\n"
        << "                  spirv.BranchConditional %fss_lt_" << t << ", ^fssl_b_" << t << ", ^fssl_e_" << t << "\n"
        << "                ^fssl_b_" << t << ":\n";
    b216::emit_divmod_fast(out, "fss_" + t, "%fss_k_" + t, "%S", "%fss_nl_" + t, "%fss_si_" + t);
    out << "                  %fss_n_" << t << " = spirv.IAdd " << n0_s << ", %fss_nl_" << t << " : i32\n"
        << "                  %fss_no_" << t << " = spirv.IMul %fss_n_" << t << ", %CS : i32\n"
        << "                  %fss_b0_" << t << " = spirv.IAdd %fss_no_" << t << ", %fs_cs_" << t << " : i32\n"
        << "                  %fss_gi_" << t << " = spirv.IAdd %fss_b0_" << t << ", %fss_si_" << t << " : i32\n";
    emit_ld_dt("fssx_" + t, 4, "%fss_gi_" + t, "%is_f32");
    out << "                  %fss_x_" << t << " = spirv.Load \"Function\" %v_val : f32\n";
    std::string fse1[1] = {"%fss_x_" + t};
    emit_welf_add("fss_" + t, fse1, 1);
    out << "                  spirv.Branch ^fssl_c_" << t << "\n"
        << "                ^fssl_c_" << t << ":\n"
        << "                  %fss_kn_" << t << " = spirv.IAdd %fss_k_" << t << ", %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %fss_kn_" << t << " : i32\n"
        << "                  spirv.Branch ^fssl_h_" << t << "\n"
        << "                ^fssl_e_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fsn4d_" << t << "\n"
        << "              ^fsn4d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^fsd_" << t << "\n"
        << "            ^fsd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        // Finalize thread (n, m, M2) and 1-barrier WG Chan merge!
        << "            %fsc_i_" << t << " = spirv.Load \"Function\" %v_cnt : i32\n"
        << "            %fsc_z_" << t << " = spirv.IEqual %fsc_i_" << t << ", %c0 : i32\n"
        << "            %fsc_n_" << t << " = spirv.ConvertUToF %fsc_i_" << t << " : i32 to f32\n"
        << "            %fsc_d_" << t << " = spirv.Select %fsc_z_" << t << ", %one_f, %fsc_n_" << t << " : i1, f32\n"
        << "            %fsc_s1_" << t << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "            %fsc_s2_" << t << " = spirv.Load \"Function\" %v_a1 : f32\n"
        << "            %fsc_x0_" << t << " = spirv.Load \"Function\" %v_x0 : f32\n"
        << "            %fsc_md_" << t << " = spirv.FDiv %fsc_s1_" << t << ", %fsc_d_" << t << " : f32\n"
        << "            %fsc_m0_" << t << " = spirv.FAdd %fsc_x0_" << t << ", %fsc_md_" << t << " : f32\n"
        << "            %fsc_m_" << t << " = spirv.Select %fsc_z_" << t << ", %z_f, %fsc_m0_" << t << " : i1, f32\n"
        << "            %fsc_sm_" << t << " = spirv.FMul %fsc_s1_" << t << ", %fsc_md_" << t << " : f32\n"
        << "            %fsc_v0_" << t << " = spirv.FSub %fsc_s2_" << t << ", %fsc_sm_" << t << " : f32\n"
        << "            %fsc_vn_" << t << " = spirv.FOrdLessThan %fsc_v0_" << t << ", %z_f : f32\n"
        << "            %fsc_v1_" << t << " = spirv.Select %fsc_vn_" << t << ", %z_f, %fsc_v0_" << t << " : i1, f32\n"
        << "            %fsc_v_" << t << " = spirv.Select %fsc_z_" << t << ", %z_f, %fsc_v1_" << t << " : i1, f32\n";
    b216::emit_wg_chan_merge_p(out, "fs_" + t, "%fsc_n_" + t, "%fsc_m_" + t, "%fsc_v_" + t, wgRed,
                               out_n, out_m, out_m2);
  };

  // Helper: write fwd_stats outputs (sub 4 & sub 6) on thread 0
  auto emit_fwd_stats_store = [&](const std::string& t, const std::string& c_s,
                                  const std::string& wn_s, const std::string& wm_s,
                                  const std::string& wm2_s) {
    out << "            %fws_t0_" << t << " = spirv.IEqual %tid, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %fws_t0_" << t << ", ^fws_g_" << t << ", ^fws_e_" << t << "\n"
        << "            ^fws_g_" << t << ":\n"
        << "              %fws_nz_" << t << " = spirv.FOrdGreaterThan " << wn_s << ", %z_f : f32\n"
        << "              %fws_ns_" << t << " = spirv.Select %fws_nz_" << t << ", " << wn_s << ", %one_f : i1, f32\n"
        << "              %fws_var_" << t << " = spirv.FDiv " << wm2_s << ", %fws_ns_" << t << " : f32\n"
        << "              %fws_ve_" << t << " = spirv.FAdd %fws_var_" << t << ", %eps_f : f32\n"
        << "              %fws_sd_" << t << " = spirv.GL.Sqrt %fws_ve_" << t << " : f32\n"
        << "              %fws_inv_" << t << " = spirv.FDiv %one_f, %fws_sd_" << t << " : f32\n"
        << "              %fws_o1_" << t << " = spirv.Select %tr_flag, %fws_var_" << t << ", %fws_inv_" << t << " : i1, f32\n"
        << "              %fws_p0_" << t << " = spirv.AccessChain %b0_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %fws_p1_" << t << " = spirv.AccessChain %b1_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %fws_p0_" << t << ", " << wm_s << " : f32\n"
        << "              spirv.Store \"StorageBuffer\" %fws_p1_" << t << ", %fws_o1_" << t << " : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %upd_run, ^fws_r_" << t << ", ^fws_rd_" << t << "\n"
        << "              ^fws_r_" << t << ":\n"
        << "                %fws_gt1_" << t << " = spirv.FOrdGreaterThan " << wn_s << ", %one_f : f32\n"
        << "                %fws_nm1_" << t << " = spirv.FSub " << wn_s << ", %one_f : f32\n"
        << "                %fws_uds_" << t << " = spirv.Select %fws_gt1_" << t << ", %fws_nm1_" << t << ", %one_f : i1, f32\n"
        << "                %fws_uv0_" << t << " = spirv.FDiv " << wm2_s << ", %fws_uds_" << t << " : f32\n"
        << "                %fws_uv_" << t << " = spirv.Select %fws_gt1_" << t << ", %fws_uv0_" << t << ", %z_f : i1, f32\n"
        << "                %fws_om_" << t << " = spirv.FSub %one_f, %mom_f : f32\n"
        << "                %fws_rmp_" << t << " = spirv.AccessChain %b2_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %fws_rvp_" << t << " = spirv.AccessChain %b3_f32[%c0, " << c_s << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %fws_rm0_" << t << " = spirv.Load \"StorageBuffer\" %fws_rmp_" << t << " : f32\n"
        << "                %fws_rv0_" << t << " = spirv.Load \"StorageBuffer\" %fws_rvp_" << t << " : f32\n"
        << "                %fws_rm1_" << t << " = spirv.FMul %fws_om_" << t << ", %fws_rm0_" << t << " : f32\n"
        << "                %fws_rmn_" << t << " = spirv.GL.Fma %mom_f, " << wm_s << ", %fws_rm1_" << t << " : f32\n"
        << "                %fws_rv1_" << t << " = spirv.FMul %fws_om_" << t << ", %fws_rv0_" << t << " : f32\n"
        << "                %fws_rvn_" << t << " = spirv.GL.Fma %mom_f, %fws_uv_" << t << ", %fws_rv1_" << t << " : f32\n"
        << "                spirv.Store \"StorageBuffer\" %fws_rmp_" << t << ", %fws_rmn_" << t << " : f32\n"
        << "                spirv.Store \"StorageBuffer\" %fws_rvp_" << t << ", %fws_rvn_" << t << " : f32\n"
        << "                spirv.Branch ^fws_rd_" << t << "\n"
        << "              ^fws_rd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^fws_e_" << t << "\n"
        << "            ^fws_e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Dispatch sub_mode 0..3 (BWD) vs 4..7 (FWD)
  out << "    %is_fwd = spirv.UGreaterThanEqual %sub_m, %c4 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_fwd, ^grp_fwd, ^grp_bwd\n"
      // =========================================================================
      // BACKWARD SUB-MODES 0..3
      // =========================================================================
      << "    ^grp_bwd:\n"
      << "      %is_b01 = spirv.ULessThan %sub_m, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_b01, ^b01, ^b23\n"
      << "      ^b01:\n"
      << "        %is_b0 = spirv.IEqual %sub_m, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_b0, ^sub0, ^sub1\n"
      // sub 0: bwd_red_1s (grid=(C,1,1))
      << "        ^sub0:\n"
      << "          %s0_ok = spirv.ULessThan %widx, %C : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s0_ok, ^s0_g, ^s0_d\n"
      << "          ^s0_g:\n"
      << "            %s0_mp = spirv.AccessChain %b6_f32[%c0, %widx] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s0_m = spirv.Load \"StorageBuffer\" %s0_mp : f32\n";
  emit_bwd_red_scan("s0", "%widx", "%c0", "%N", "%s0_m");
  out << "            %s0_t0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %s0_t1 = spirv.Load \"Function\" %v_a1 : f32\n";
  emit_wg_dual_sum("s0", "%s0_t0", "%s0_t1", "%s0_w0", "%s0_w1");
  emit_bwd_red_store("s0", "%widx", "%s0_w0", "%s0_w1");
  out << "            spirv.Branch ^s0_d\n"
      << "          ^s0_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b01_d\n"
      // sub 1: bwd_red_stage1 (grid=(num_tiles, C, 1), arg15=tile_n)
      << "        ^sub1:\n"
      << "          %s1_c = spirv.IAdd %widy, %c0 : i32\n"
      << "          %s1_t = spirv.IAdd %widx, %c0 : i32\n"
      << "          %s1_cok = spirv.ULessThan %s1_c, %C : i32\n"
      << "          %s1_tok = spirv.ULessThan %s1_t, %num_tiles : i32\n"
      << "          %s1_ok = spirv.LogicalAnd %s1_cok, %s1_tok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s1_ok, ^s1_g, ^s1_d\n"
      << "          ^s1_g:\n"
      << "            %s1_n0 = spirv.IMul %s1_t, %arg15 : i32\n"
      << "            %s1_n1r = spirv.IAdd %s1_n0, %arg15 : i32\n"
      << "            %s1_n1_lt = spirv.ULessThan %s1_n1r, %N : i32\n"
      << "            %s1_n1 = spirv.Select %s1_n1_lt, %s1_n1r, %N : i1, i32\n"
      << "            %s1_n0_lt = spirv.ULessThan %s1_n0, %N : i32\n"
      << "            %s1_n0c = spirv.Select %s1_n0_lt, %s1_n0, %N : i1, i32\n"
      << "            %s1_mp = spirv.AccessChain %b6_f32[%c0, %s1_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s1_m = spirv.Load \"StorageBuffer\" %s1_mp : f32\n";
  emit_bwd_red_scan("s1", "%s1_c", "%s1_n0c", "%s1_n1", "%s1_m");
  out << "            %s1_t0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %s1_t1 = spirv.Load \"Function\" %v_a1 : f32\n";
  emit_wg_dual_sum("s1", "%s1_t0", "%s1_t1", "%s1_w0", "%s1_w1");
  out << "            %s1_t0b = spirv.IEqual %tid, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s1_t0b, ^s1_st, ^s1_sd\n"
      << "            ^s1_st:\n"
      << "              %s1_co = spirv.IMul %s1_c, %num_tiles : i32\n"
      << "              %s1_pi = spirv.IAdd %s1_co, %s1_t : i32\n"
      << "              %s1_p0 = spirv.AccessChain %b0_f32[%c0, %s1_pi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s1_p1 = spirv.AccessChain %b1_f32[%c0, %s1_pi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s1_p0, %s1_w0 : f32\n"
      << "              spirv.Store \"StorageBuffer\" %s1_p1, %s1_w1 : f32\n"
      << "              spirv.Branch ^s1_sd\n"
      << "            ^s1_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s1_d\n"
      << "          ^s1_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b01_d\n"
      << "        ^b01_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^gb_d\n"
      << "      ^b23:\n"
      << "        %is_b2 = spirv.IEqual %sub_m, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_b2, ^sub2, ^sub3\n"
      // sub 2: bwd_red_stage2 (grid=(C,1,1))
      << "        ^sub2:\n"
      << "          %s2_ok = spirv.ULessThan %widx, %C : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s2_ok, ^s2_g, ^s2_d\n"
      << "          ^s2_g:\n"
      << "            %s2_cb = spirv.IMul %widx, %num_tiles : i32\n"
      << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^s2l_h\n"
      << "            ^s2l_h:\n"
      << "              %s2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %s2_lt = spirv.ULessThan %s2_j, %num_tiles : i32\n"
      << "              spirv.BranchConditional %s2_lt, ^s2l_b, ^s2l_e\n"
      << "            ^s2l_b:\n"
      << "              %s2_gi = spirv.IAdd %s2_cb, %s2_j : i32\n"
      << "              %s2_p0 = spirv.AccessChain %b4_f32[%c0, %s2_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s2_p1 = spirv.AccessChain %b5_f32[%c0, %s2_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s2_v0 = spirv.Load \"StorageBuffer\" %s2_p0 : f32\n"
      << "              %s2_v1 = spirv.Load \"StorageBuffer\" %s2_p1 : f32\n"
      << "              %s2_c0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %s2_c1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "              %s2_n0 = spirv.FAdd %s2_c0, %s2_v0 : f32\n"
      << "              %s2_n1 = spirv.FAdd %s2_c1, %s2_v1 : f32\n"
      << "              spirv.Store \"Function\" %v_a0, %s2_n0 : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %s2_n1 : f32\n"
      << "              spirv.Branch ^s2l_c\n"
      << "            ^s2l_c:\n"
      << "              %s2_jn = spirv.IAdd %s2_j, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %s2_jn : i32\n"
      << "              spirv.Branch ^s2l_h\n"
      << "            ^s2l_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2_t0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %s2_t1 = spirv.Load \"Function\" %v_a1 : f32\n";
  emit_wg_dual_sum("s2", "%s2_t0", "%s2_t1", "%s2_w0", "%s2_w1");
  emit_bwd_red_store("s2", "%widx", "%s2_w0", "%s2_w1");
  out << "            spirv.Branch ^s2_d\n"
      << "          ^s2_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b23_d\n"
      // sub 3: bwd_dx (16B v4f / 16B v4i / scalar; train & eval!)
      << "        ^sub3:\n"
      << "          %s3_wb = spirv.ShiftLeftLogical %widx, %c7 : i32, i32\n"
      << "          %s3_gi = spirv.IAdd %s3_wb, %tid : i32\n"
      << "          %s3_v4f = spirv.LogicalAnd %is_f32, %vec4_ok : i1\n"
      << "          %s3_nf = spirv.LogicalNot %is_f32 : i1\n"
      << "          %s3_v8h = spirv.LogicalAnd %s3_nf, %vec8_ok : i1\n"
      << "          %s3_sh0 = spirv.Select %s3_v8h, %c3, %c0 : i1, i32\n"
      << "          %s3_sh = spirv.Select %s3_v4f, %c2, %s3_sh0 : i1, i32\n"
      << "          %s3_tot0 = spirv.IMul %N, %CS : i32\n"
      << "          %s3_tot = spirv.ShiftRightLogical %s3_tot0, %s3_sh : i32, i32\n"
      << "          %s3_ok = spirv.ULessThan %s3_gi, %s3_tot : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s3_ok, ^s3_g, ^s3_d\n"
      << "          ^s3_g:\n"
      << "            %s3_Su = spirv.ShiftRightLogical %S, %s3_sh : i32, i32\n";
  b216::emit_divmod_fast(out, "s3s", "%s3_gi", "%s3_Su", "%s3_nc", "%s3_su");
  b216::emit_divmod_fast(out, "s3c", "%s3_nc", "%C", "%s3_n", "%s3_c");
  out << "            %s3_mp = spirv.AccessChain %b6_f32[%c0, %s3_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s3_ip = spirv.AccessChain %b7_f32[%c0, %s3_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s3_m = spirv.Load \"StorageBuffer\" %s3_mp : f32\n"
      << "            %s3_inv = spirv.Load \"StorageBuffer\" %s3_ip : f32\n"
      << "            spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_w, ^s3_gw, ^s3_gwd\n"
      << "            ^s3_gw:\n";
  emit_ld_dt("s3g", 8, "%s3_c", "%aff_use32");
  out << "              %s3_gv = spirv.Load \"Function\" %v_val : f32\n"
      << "              spirv.Store \"Function\" %v_g, %s3_gv : f32\n"
      << "              spirv.Branch ^s3_gwd\n"
      << "            ^s3_gwd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s3_gl = spirv.Load \"Function\" %v_g : f32\n"
      << "            %s3_sc = spirv.FMul %s3_gl, %s3_inv : f32\n"
      << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %tr_flag, ^s3_tr, ^s3_trd\n"
      << "            ^s3_tr:\n"
      << "              %s3_p1 = spirv.AccessChain %b1_f32[%c0, %s3_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s3_p2 = spirv.AccessChain %b2_f32[%c0, %s3_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s3_sd = spirv.Load \"StorageBuffer\" %s3_p1 : f32\n"
      << "              %s3_sx = spirv.Load \"StorageBuffer\" %s3_p2 : f32\n"
      << "              %s3_nsf = spirv.ConvertUToF %NS : i32 to f32\n"
      << "              %s3_im = spirv.FDiv %one_f, %s3_nsf : f32\n"
      << "              %s3_k0 = spirv.FMul %s3_sd, %s3_im : f32\n"
      << "              %s3_i2 = spirv.FMul %s3_inv, %s3_inv : f32\n"
      << "              %s3_k1a = spirv.FMul %s3_sx, %s3_im : f32\n"
      << "              %s3_k1 = spirv.FMul %s3_k1a, %s3_i2 : f32\n"
      << "              spirv.Store \"Function\" %v_a0, %s3_k0 : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %s3_k1 : f32\n"
      << "              spirv.Branch ^s3_trd\n"
      << "            ^s3_trd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s3_k0f = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %s3_k1f = spirv.Load \"Function\" %v_a1 : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s3_v4f, ^s3v4, ^s3n4\n"
      << "            ^s3v4:\n"
      << "              %s3v4_xp = spirv.AccessChain %b4_v4f[%c0, %s3_gi] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %s3v4_dp = spirv.AccessChain %b5_v4f[%c0, %s3_gi] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %s3v4_xv = spirv.Load \"StorageBuffer\" %s3v4_xp : vector<4xf32>\n"
      << "              %s3v4_dv = spirv.Load \"StorageBuffer\" %s3v4_dp : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %s3v4x" << ks << " = spirv.CompositeExtract %s3v4_xv[" << k << " : i32] : vector<4xf32>\n"
        << "              %s3v4d" << ks << " = spirv.CompositeExtract %s3v4_dv[" << k << " : i32] : vector<4xf32>\n"
        << "              %s3v4xm" << ks << " = spirv.FSub %s3v4x" << ks << ", %s3_m : f32\n"
        << "              %s3v4c" << ks << " = spirv.GL.Fma %s3v4xm" << ks << ", %s3_k1f, %s3_k0f : f32\n"
        << "              %s3v4df" << ks << " = spirv.FSub %s3v4d" << ks << ", %s3v4c" << ks << " : f32\n"
        << "              %s3v4o" << ks << " = spirv.FMul %s3v4df" << ks << ", %s3_sc : f32\n";
  }
  out << "              %s3v4_ov = spirv.CompositeConstruct %s3v4o0, %s3v4o1, %s3v4o2, %s3v4o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %s3v4_op = spirv.AccessChain %b0_v4f[%c0, %s3_gi] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s3v4_op, %s3v4_ov : vector<4xf32>\n"
      << "              spirv.Branch ^s3_vd\n"
      << "            ^s3n4:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s3_v8h, ^s3v8, ^s3sc\n"
      << "              ^s3v8:\n"
      << "                %s3v8_xp = spirv.AccessChain %b4_v4i[%c0, %s3_gi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %s3v8_dp = spirv.AccessChain %b5_v4i[%c0, %s3_gi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %s3v8_xv = spirv.Load \"StorageBuffer\" %s3v8_xp : vector<4xi32>\n"
      << "                %s3v8_dv = spirv.Load \"StorageBuffer\" %s3v8_dp : vector<4xi32>\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                %s3v8xw" << ws << " = spirv.CompositeExtract %s3v8_xv[" << w << " : i32] : vector<4xi32>\n"
        << "                %s3v8dw" << ws << " = spirv.CompositeExtract %s3v8_dv[" << w << " : i32] : vector<4xi32>\n";
    b216::emit_unpack_i32_2f(out, "s3xb" + ws, 1, "%s3v8xw" + ws, "%s3xb0_" + ws, "%s3xb1_" + ws);
    b216::emit_unpack_i32_2f(out, "s3xh" + ws, 2, "%s3v8xw" + ws, "%s3xh0_" + ws, "%s3xh1_" + ws);
    b216::emit_unpack_i32_2f(out, "s3db" + ws, 1, "%s3v8dw" + ws, "%s3db0_" + ws, "%s3db1_" + ws);
    b216::emit_unpack_i32_2f(out, "s3dh" + ws, 2, "%s3v8dw" + ws, "%s3dh0_" + ws, "%s3dh1_" + ws);
    for (int h = 0; h < 2; ++h) {
      const std::string hs = ws + "_" + std::to_string(h);
      out << "                %s3x_" << hs << " = spirv.Select %is_bf16, %s3xb" << h << "_" << ws << ", %s3xh" << h << "_" << ws << " : i1, f32\n"
          << "                %s3d_" << hs << " = spirv.Select %is_bf16, %s3db" << h << "_" << ws << ", %s3dh" << h << "_" << ws << " : i1, f32\n"
          << "                %s3xm_" << hs << " = spirv.FSub %s3x_" << hs << ", %s3_m : f32\n"
          << "                %s3c_" << hs << " = spirv.GL.Fma %s3xm_" << hs << ", %s3_k1f, %s3_k0f : f32\n"
          << "                %s3df_" << hs << " = spirv.FSub %s3d_" << hs << ", %s3c_" << hs << " : f32\n"
          << "                %s3o_" << hs << " = spirv.FMul %s3df_" << hs << ", %s3_sc : f32\n";
    }
    b216::emit_pack_2f_i32(out, "s3pb" + ws, 1, "%s3o_" + ws + "_0", "%s3o_" + ws + "_1", "%s3pb_" + ws);
    b216::emit_pack_2f_i32(out, "s3ph" + ws, 2, "%s3o_" + ws + "_0", "%s3o_" + ws + "_1", "%s3ph_" + ws);
    out << "                %s3pw_" << ws << " = spirv.Select %is_bf16, %s3pb_" << ws << ", %s3ph_" << ws << " : i1, i32\n";
  }
  out << "                %s3v8_ov = spirv.CompositeConstruct %s3pw_0, %s3pw_1, %s3pw_2, %s3pw_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %s3v8_op = spirv.AccessChain %b0_v4i[%c0, %s3_gi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %s3v8_op, %s3v8_ov : vector<4xi32>\n"
      << "                spirv.Branch ^s3n4d\n"
      << "              ^s3sc:\n";
  emit_ld_dt("s3sx", 4, "%s3_gi", "%is_f32");
  out << "                %s3s_x = spirv.Load \"Function\" %v_val : f32\n";
  emit_ld_dt("s3sd", 5, "%s3_gi", "%is_f32");
  out << "                %s3s_d = spirv.Load \"Function\" %v_val : f32\n"
      << "                %s3s_xm = spirv.FSub %s3s_x, %s3_m : f32\n"
      << "                %s3s_c = spirv.GL.Fma %s3s_xm, %s3_k1f, %s3_k0f : f32\n"
      << "                %s3s_df = spirv.FSub %s3s_d, %s3s_c : f32\n"
      << "                %s3s_o = spirv.FMul %s3s_df, %s3_sc : f32\n";
  emit_st_dt("s3so", 0, "%s3_gi", "%s3s_o", "%is_f32");
  out << "                spirv.Branch ^s3n4d\n"
      << "              ^s3n4d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s3_vd\n"
      << "            ^s3_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_d\n"
      << "          ^s3_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^b23_d\n"
      << "        ^b23_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^gb_d\n"
      << "      ^gb_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // =========================================================================
      // FORWARD SUB-MODES 4..7
      // =========================================================================
      << "    ^grp_fwd:\n"
      << "      %is_f45 = spirv.ULessThan %sub_m, %c6 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_f45, ^f45, ^f67\n"
      << "      ^f45:\n"
      << "        %is_f4 = spirv.IEqual %sub_m, %c4 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_f4, ^sub4, ^sub5\n"
      // sub 4: fwd_stats_1s (grid=(C,1,1), single-pass Chan/Welford + running stats!)
      << "        ^sub4:\n"
      << "          %s4_ok = spirv.ULessThan %widx, %C : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s4_ok, ^s4_g, ^s4_d\n"
      << "          ^s4_g:\n";
  emit_fwd_stats_scan("s4", "%widx", "%c0", "%N", "%s4_wn", "%s4_wm", "%s4_wm2");
  emit_fwd_stats_store("s4", "%widx", "%s4_wn", "%s4_wm", "%s4_wm2");
  out << "            spirv.Branch ^s4_d\n"
      << "          ^s4_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f45_d\n"
      // sub 5: fwd_stats_stage1 (grid=(num_tiles, C, 1), arg15=tile_n)
      << "        ^sub5:\n"
      << "          %s5_c = spirv.IAdd %widy, %c0 : i32\n"
      << "          %s5_t = spirv.IAdd %widx, %c0 : i32\n"
      << "          %s5_cok = spirv.ULessThan %s5_c, %C : i32\n"
      << "          %s5_tok = spirv.ULessThan %s5_t, %num_tiles : i32\n"
      << "          %s5_ok = spirv.LogicalAnd %s5_cok, %s5_tok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s5_ok, ^s5_g, ^s5_d\n"
      << "          ^s5_g:\n"
      << "            %s5_n0 = spirv.IMul %s5_t, %arg15 : i32\n"
      << "            %s5_n1r = spirv.IAdd %s5_n0, %arg15 : i32\n"
      << "            %s5_n1_lt = spirv.ULessThan %s5_n1r, %N : i32\n"
      << "            %s5_n1 = spirv.Select %s5_n1_lt, %s5_n1r, %N : i1, i32\n"
      << "            %s5_n0_lt = spirv.ULessThan %s5_n0, %N : i32\n"
      << "            %s5_n0c = spirv.Select %s5_n0_lt, %s5_n0, %N : i1, i32\n";
  emit_fwd_stats_scan("s5", "%s5_c", "%s5_n0c", "%s5_n1", "%s5_wn", "%s5_wm", "%s5_wm2");
  out << "            %s5_t0b = spirv.IEqual %tid, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s5_t0b, ^s5_st, ^s5_sd\n"
      << "            ^s5_st:\n"
      << "              %s5_co = spirv.IMul %s5_c, %num_tiles : i32\n"
      << "              %s5_pi = spirv.IAdd %s5_co, %s5_t : i32\n"
      << "              %s5_p0 = spirv.AccessChain %b0_f32[%c0, %s5_pi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s5_p1 = spirv.AccessChain %b1_f32[%c0, %s5_pi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s5_p2 = spirv.AccessChain %b2_f32[%c0, %s5_pi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s5_p0, %s5_wm : f32\n"
      << "              spirv.Store \"StorageBuffer\" %s5_p1, %s5_wm2 : f32\n"
      << "              spirv.Store \"StorageBuffer\" %s5_p2, %s5_wn : f32\n"
      << "              spirv.Branch ^s5_sd\n"
      << "            ^s5_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s5_d\n"
      << "          ^s5_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f45_d\n"
      << "        ^f45_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^gf_d\n"
      << "      ^f67:\n"
      << "        %is_f6 = spirv.IEqual %sub_m, %c6 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_f6, ^sub6, ^sub7\n"
      // sub 6: fwd_stats_stage2 (grid=(C,1,1), merges Chan/Welford tile partials!)
      << "        ^sub6:\n"
      << "          %s6_ok = spirv.ULessThan %widx, %C : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s6_ok, ^s6_g, ^s6_d\n"
      << "          ^s6_g:\n"
      << "            %s6_cb = spirv.IMul %widx, %num_tiles : i32\n"
      << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_a2, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^s6l_h\n"
      << "            ^s6l_h:\n"
      << "              %s6_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %s6_lt = spirv.ULessThan %s6_j, %num_tiles : i32\n"
      << "              spirv.BranchConditional %s6_lt, ^s6l_b, ^s6l_e\n"
      << "            ^s6l_b:\n"
      << "              %s6_gi = spirv.IAdd %s6_cb, %s6_j : i32\n"
      << "              %s6_pm = spirv.AccessChain %b4_f32[%c0, %s6_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s6_pv = spirv.AccessChain %b5_f32[%c0, %s6_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s6_pn = spirv.AccessChain %b6_f32[%c0, %s6_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %s6_bm = spirv.Load \"StorageBuffer\" %s6_pm : f32\n"
      << "              %s6_bv = spirv.Load \"StorageBuffer\" %s6_pv : f32\n"
      << "              %s6_bn = spirv.Load \"StorageBuffer\" %s6_pn : f32\n"
      << "              %s6_an = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %s6_am = spirv.Load \"Function\" %v_a1 : f32\n"
      << "              %s6_av = spirv.Load \"Function\" %v_a2 : f32\n";
  b216::emit_chan_merge(out, "s6m", "%s6_an", "%s6_am", "%s6_av", "%s6_bn", "%s6_bm", "%s6_bv",
                        "%s6_nn", "%s6_nm", "%s6_nv");
  out << "              spirv.Store \"Function\" %v_a0, %s6_nn : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %s6_nm : f32\n"
      << "              spirv.Store \"Function\" %v_a2, %s6_nv : f32\n"
      << "              spirv.Branch ^s6l_c\n"
      << "            ^s6l_c:\n"
      << "              %s6_jn = spirv.IAdd %s6_j, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %s6_jn : i32\n"
      << "              spirv.Branch ^s6l_h\n"
      << "            ^s6l_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s6_tn = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %s6_tm = spirv.Load \"Function\" %v_a1 : f32\n"
      << "            %s6_tv = spirv.Load \"Function\" %v_a2 : f32\n";
  b216::emit_wg_chan_merge_p(out, "s6w", "%s6_tn", "%s6_tm", "%s6_tv", wgRed, "%s6_wn", "%s6_wm",
                             "%s6_wm2");
  emit_fwd_stats_store("s6", "%widx", "%s6_wn", "%s6_wm", "%s6_wm2");
  out << "            spirv.Branch ^s6_d\n"
      << "          ^s6_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f67_d\n"
      // sub 7: fwd_transform (16B v4f / 16B v4i / scalar; supports invstd or var in arg7!)
      << "        ^sub7:\n"
      << "          %s7_wb = spirv.ShiftLeftLogical %widx, %c7 : i32, i32\n"
      << "          %s7_gi = spirv.IAdd %s7_wb, %tid : i32\n"
      << "          %s7_v4f = spirv.LogicalAnd %is_f32, %vec4_ok : i1\n"
      << "          %s7_nf = spirv.LogicalNot %is_f32 : i1\n"
      << "          %s7_v8h = spirv.LogicalAnd %s7_nf, %vec8_ok : i1\n"
      << "          %s7_sh0 = spirv.Select %s7_v8h, %c3, %c0 : i1, i32\n"
      << "          %s7_sh = spirv.Select %s7_v4f, %c2, %s7_sh0 : i1, i32\n"
      << "          %s7_tot0 = spirv.IMul %N, %CS : i32\n"
      << "          %s7_tot = spirv.ShiftRightLogical %s7_tot0, %s7_sh : i32, i32\n"
      << "          %s7_ok = spirv.ULessThan %s7_gi, %s7_tot : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s7_ok, ^s7_g, ^s7_d\n"
      << "          ^s7_g:\n"
      << "            %s7_Su = spirv.ShiftRightLogical %S, %s7_sh : i32, i32\n";
  b216::emit_divmod_fast(out, "s7s", "%s7_gi", "%s7_Su", "%s7_nc", "%s7_su");
  b216::emit_divmod_fast(out, "s7c", "%s7_nc", "%C", "%s7_n", "%s7_c");
  out << "            %s7_mp = spirv.AccessChain %b6_f32[%c0, %s7_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s7_vp = spirv.AccessChain %b7_f32[%c0, %s7_c] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %s7_m = spirv.Load \"StorageBuffer\" %s7_mp : f32\n"
      << "            %s7_vr = spirv.Load \"StorageBuffer\" %s7_vp : f32\n"
      << "            %s7_ve = spirv.FAdd %s7_vr, %eps_f : f32\n"
      << "            %s7_sd = spirv.GL.Sqrt %s7_ve : f32\n"
      << "            %s7_iv = spirv.FDiv %one_f, %s7_sd : f32\n"
      << "            %s7_inv = spirv.Select %tr_flag, %s7_vr, %s7_iv : i1, f32\n"
      << "            spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "            spirv.Store \"Function\" %v_b, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_w, ^s7_gw, ^s7_gwd\n"
      << "            ^s7_gw:\n";
  emit_ld_dt("s7g", 8, "%s7_c", "%aff_use32");
  out << "              %s7_gv = spirv.Load \"Function\" %v_val : f32\n"
      << "              spirv.Store \"Function\" %v_g, %s7_gv : f32\n"
      << "              spirv.Branch ^s7_gwd\n"
      << "            ^s7_gwd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_b, ^s7_gb, ^s7_gbd\n"
      << "            ^s7_gb:\n";
  emit_ld_dt("s7b", 9, "%s7_c", "%aff_use32");
  out << "              %s7_bv = spirv.Load \"Function\" %v_val : f32\n"
      << "              spirv.Store \"Function\" %v_b, %s7_bv : f32\n"
      << "              spirv.Branch ^s7_gbd\n"
      << "            ^s7_gbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s7_gl = spirv.Load \"Function\" %v_g : f32\n"
      << "            %s7_bl = spirv.Load \"Function\" %v_b : f32\n"
      << "            %s7_sc = spirv.FMul %s7_inv, %s7_gl : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s7_v4f, ^s7v4, ^s7n4\n"
      << "            ^s7v4:\n"
      << "              %s7v4_xp = spirv.AccessChain %b4_v4f[%c0, %s7_gi] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %s7v4_xv = spirv.Load \"StorageBuffer\" %s7v4_xp : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %s7v4x" << ks << " = spirv.CompositeExtract %s7v4_xv[" << k << " : i32] : vector<4xf32>\n"
        << "              %s7v4d" << ks << " = spirv.FSub %s7v4x" << ks << ", %s7_m : f32\n"
        << "              %s7v4o" << ks << " = spirv.GL.Fma %s7v4d" << ks << ", %s7_sc, %s7_bl : f32\n";
  }
  out << "              %s7v4_ov = spirv.CompositeConstruct %s7v4o0, %s7v4o1, %s7v4o2, %s7v4o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %s7v4_op = spirv.AccessChain %b0_v4f[%c0, %s7_gi] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s7v4_op, %s7v4_ov : vector<4xf32>\n"
      << "              spirv.Branch ^s7_vd\n"
      << "            ^s7n4:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s7_v8h, ^s7v8, ^s7sc\n"
      << "              ^s7v8:\n"
      << "                %s7v8_xp = spirv.AccessChain %b4_v4i[%c0, %s7_gi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %s7v8_xv = spirv.Load \"StorageBuffer\" %s7v8_xp : vector<4xi32>\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                %s7v8w" << ws << " = spirv.CompositeExtract %s7v8_xv[" << w << " : i32] : vector<4xi32>\n";
    b216::emit_unpack_i32_2f(out, "s7xb" + ws, 1, "%s7v8w" + ws, "%s7xb0_" + ws, "%s7xb1_" + ws);
    b216::emit_unpack_i32_2f(out, "s7xh" + ws, 2, "%s7v8w" + ws, "%s7xh0_" + ws, "%s7xh1_" + ws);
    for (int h = 0; h < 2; ++h) {
      const std::string hs = ws + "_" + std::to_string(h);
      out << "                %s7x_" << hs << " = spirv.Select %is_bf16, %s7xb" << h << "_" << ws << ", %s7xh" << h << "_" << ws << " : i1, f32\n"
          << "                %s7d_" << hs << " = spirv.FSub %s7x_" << hs << ", %s7_m : f32\n"
          << "                %s7o_" << hs << " = spirv.GL.Fma %s7d_" << hs << ", %s7_sc, %s7_bl : f32\n";
    }
    b216::emit_pack_2f_i32(out, "s7pb" + ws, 1, "%s7o_" + ws + "_0", "%s7o_" + ws + "_1", "%s7pb_" + ws);
    b216::emit_pack_2f_i32(out, "s7ph" + ws, 2, "%s7o_" + ws + "_0", "%s7o_" + ws + "_1", "%s7ph_" + ws);
    out << "                %s7pw_" << ws << " = spirv.Select %is_bf16, %s7pb_" << ws << ", %s7ph_" << ws << " : i1, i32\n";
  }
  out << "                %s7v8_ov = spirv.CompositeConstruct %s7pw_0, %s7pw_1, %s7pw_2, %s7pw_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %s7v8_op = spirv.AccessChain %b0_v4i[%c0, %s7_gi] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %s7v8_op, %s7v8_ov : vector<4xi32>\n"
      << "                spirv.Branch ^s7n4d\n"
      << "              ^s7sc:\n";
  emit_ld_dt("s7sx", 4, "%s7_gi", "%is_f32");
  out << "                %s7s_x = spirv.Load \"Function\" %v_val : f32\n"
      << "                %s7s_d = spirv.FSub %s7s_x, %s7_m : f32\n"
      << "                %s7s_o = spirv.GL.Fma %s7s_d, %s7_sc, %s7_bl : f32\n";
  emit_st_dt("s7so", 0, "%s7_gi", "%s7s_o", "%is_f32");
  out << "                spirv.Branch ^s7n4d\n"
      << "              ^s7n4d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s7_vd\n"
      << "            ^s7_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s7_d\n"
      << "          ^s7_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f67_d\n"
      << "        ^f67_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^gf_d\n"
      << "      ^gf_d:\n"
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
      << "@__builtin_var_SubgroupSize__, @shRed";
  for (std::size_t i = 0U; i < 10U; ++i) {
    out << ", @arg" << i << "_f32, @arg" << i << "_i16";
    if (i == 0U || i == 4U || i == 5U) {
      out << ", @arg" << i << "_v4f, @arg" << i << "_v2i, @arg" << i << "_v4i";
    }
  }
  for (std::size_t i = 10U; i < 16U; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
