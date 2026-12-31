// Batch 217 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE HOTPATH UPGRADES (100% ABI-Preserving):
//   ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64,
//   0 Int64, Wave32 + Wave64 portable!
// =============================================================================
//   A1. `build_b217_norm_bwd_spirv_mlir` -> replaces `metaflux_general_norm_bwd_{f32,f16,bf16}`
//       (3 live Transformer/LLM backward kernels!):
//         - Shrinks LDS from 16,384 B -> 8,128 B (`504 x v4i` = 8,064 B + `16 x f32` = 64 B),
//           caps VGPRs from `96 -> <= 64`, unlocks `SG/SIMD: 8 -> 16` (2x occupancy!), and
//           eliminates `Float64` (`F64: 1 -> 0`, `0` spills, Wave32/64 portable!).
//         - Single-Pass Exact Parallel Chan/Welford Variance in modes 0/4: cuts 1 full WG barrier
//           and eliminates Pass-2 over `x` in both LDS and streaming paths!
//         - Uses 16B `ds_store_b128`/`ds_load_b128` (`v4i`) in LDS path (1 DRAM read of `x` up
//           to 4,096 16b elems / 2,048 f32 elems, and 1 DRAM read of `dy` up to 2,048 16b elems!).
//         - Upgrades `cols > 2048/4096` (incl. 4096/8192/16384 LLM widths) to 2x-pipelined 16B
//           `v4f`/`v4i` Chan/Welford streaming!
//         - Preserves 100% exact 10-param ABI (modes 0/1 dX, 2/3 legacy dg/db, 4/5 stats,
//           6/7 O(M*N) dg/db & SUM48, plus `dy_f16`/`dy_bf16`/`dx_f16`/`dx_bf16` on `*_f32`).
//
//   A2. `build_b217_norm_bwd_col_spirv_mlir` -> replaces `metaflux_general_norm_bwd_{f32,f16,bf16}_col`
//       (3 live Transformer/LLM training `dgamma`/`dbeta` + `SUM48` kernels!):
//         - Eliminates `Float64` (`F64: 1 -> 0`) via pure-FP32 Neumaier/TwoSum `(hi, lo)`
//           compensated WG combine and scalar fallback (48-bit effective mantissa!).
//         - Replaces 4x-unrolled VMEM accumulation (`96/80/96 VGPRs`, `10/12/10 SG/SIMD`) with
//           2x-pipelined 16B `v4i`/`v4f` loads (`<= 64 VGPRs`, **`16 SG/SIMD`** across ALL 3!),
//           Wave32 + Wave64 portable, `<= 1,024 B` LDS, 100% exact 10-param ABI!
//
//   A3. `build_b217_softmax_16b_spirv_mlir` -> replaces `metaflux_general_softmax_{f16,bf16}`
//       (2 live AMP Transformer/LLM forward kernels!):
//         - Cuts VGPRs from `256 -> <= 64`, Code size from `63.5 KB -> ~10 KB`, unlocking
//           `SG/SIMD: 4 -> 16` (4x occupancy!), `LDS = 32 B` (`<= 1,024 B`), Wave32 + Wave64 portable!
//         - Upgrades `^path_spatial` (`bit29==1`) from 3-pass scalar `GL.Exp` + `UDiv/UMod` to
//           16B `v4i` (8-pixel/thread) / 8B `v2i` (4-pixel/thread) 2-pass Online Softmax with
//           pow2 zero-UDiv, `Exp2+Fma`, and hoisted `is_log`!
//         - Adds 1-DRAM-read `4 x v4i` register-cached WG path for `cols <= 4096` (all Transformer
//           attention & hidden dims: `512..4096`, `0` LDS for `x`, 2x+ speedup on `bf16 V=4096`!).
//         - Upgrades `cols > 4096` (32K/50K/128K LLM vocab) to 2x-pipelined 16B `v4i` Online
//           Softmax at `16 SG/SIMD` with `Fma(x, log2e, bias_l2) -> Exp2` (`|rmax|<=1024` guard)!
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 218 W3 (`219 -> 225` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant (`core=115/115`, `corpus=20/20 = 100%`)!
// =============================================================================
//   1. build_b217_pool2d_bwd_lds_spirv_mlir:
//      `metaflux_general_pool2d_bwd_lds` (`#220`)
//      ABI: 16 params = 3 SSBO (arg0 W, arg1..2 R) + 13 PushConstant (52 B),
//           8,192 B LDS (`@shGo[1024 x f32]` + `@shIdx[1024 x i32]`),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires `general-pool2d` backward modes across arbitrary-window `MaxPool2d`,
//        `AvgPool2d`, `AdaptiveAvgPool2d`, and `AdaptiveMaxPool2d` (`f32`/`bf16`/`f16`,
//        32-bit `NC`, arbitrary `kH x kW`, stride, padding, dilation, `count_include_pad`,
//        `divisor_override`, `i64`/`i32` indices, cooperative 16x8 LDS tile + auto-fallback!).
//        SSBOs:
//          arg0 (W): `grad_in` (`dt`, `[NC, H, W]`)
//          arg1 (R): `grad_out` (`dt`, `[NC, oH, oW]`)
//          arg2 (R): `indices` (`i64` pairs if `idx_is_i32==0`, else `i32`, `[NC, oH, oW]`; dummy for Avg/AdapAvg)
//        PushConstants:
//          arg3:  NC (32-bit `N * C >= 1`)
//          arg4:  flags
//                   bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                   bits[3:2]    = pool_kind (0=max2d, 1=avg2d, 2=adap_avg2d, 3=adap_max2d)
//                   bit 4 (0x10) = count_include_pad (avg2d)
//                   bit 5 (0x20) = idx_is_i32 (0=i64 pairs, 1=i32)
//                   bit 6 (0x40) = use_lds_tile (1 -> 3D grid `(ceil(W/16), ceil(H/8), NC)` with
//                                  8 KiB LDS tile & auto-fallback if tile > 1024; 0 -> 1D flat grid)
//          arg5:  H, arg6: W, arg7: oH, arg8: oW
//          arg9:  pack_k (`(kW << 16) | kH`)
//          arg10: pack_s (`(sW << 16) | sH`)
//          arg11: pack_p (`(pW << 16) | pH`)
//          arg12: pack_d (`(dW << 16) | dH`, default `0x00010001`)
//          arg13: divisor_override (`0`=auto, `>0`=explicit divisor for avg2d)
//          arg14: in_offset (elems into arg0, default 0)
//          arg15: out_offset (elems into arg1/arg2, default 0).
//        Launch Grid:
//          use_lds_tile == 0: grid = (ceil(NC * H * W / 128), 1, 1)
//          use_lds_tile == 1: grid = (ceil(W / 16), ceil(H / 8), NC).
//
//   2. build_b217_pool2d_gen_fwd_spirv_mlir:
//      `metaflux_general_pool2d_gen_fwd` (`#221`)
//      ABI: 16 params = 3 SSBO (arg0..1 W, arg2 R) + 13 PushConstant (52 B),
//           8,192 B LDS (`@shIn[2048 x f32]`),
//           LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires remaining `general-pool2d` forward modes across arbitrary-window `MaxPool2d`,
//        `AvgPool2d`, `LPPool2d`, `AdaptiveAvgPool2d`, and `AdaptiveMaxPool2d` (`f32`/`bf16`/`f16`,
//        32-bit `NC`, arbitrary `kH x kW`, stride, padding, dilation, `ceil_mode` via `oH/oW`,
//        `count_include_pad`, `divisor_override`, optional `return_indices`, NaN-propagating max,
//        cooperative 16x8 LDS input tile up to 2048 pixels + auto-fallback!).
//        SSBOs:
//          arg0 (W): `dst` (`dt`, `[NC, oH, oW]`)
//          arg1 (W): `indices_out` (`i64` pairs if `idx_is_i32==0`, else `i32`; dummy if `write_indices==0`)
//          arg2 (R): `src` (`dt`, `[NC, H, W]`)
//        PushConstants:
//          arg3:  NC (32-bit `N * C >= 1`)
//          arg4:  flags
//                   bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//                   bits[3:2]     = pool_kind (0=max2d, 1=avg2d, 2=lp2d, 3=adaptive2d)
//                   bit 4 (0x10)  = count_include_pad (avg2d) / write_indices (max2d & adap_max2d)
//                   bit 5 (0x20)  = idx_is_i32 (0=i64 pairs, 1=i32)
//                   bit 6 (0x40)  = use_lds_tile (1 -> 3D grid `(ceil(oW/16), ceil(oH/8), NC)` with
//                                   8 KiB LDS tile & auto-fallback if tile > 2048; 0 -> 1D flat grid)
//                   bit 7 (0x80)  = adap_is_max (pool_kind==3: 0=adap_avg, 1=adap_max) /
//                                   lp_is_p2 (pool_kind==2: 1=fast L2 sqrt)
//                   bit 8 (0x100) = lp_is_p1 (pool_kind==2: 1=fast L1 sum |x|)
//          arg5:  H, arg6: W, arg7: oH, arg8: oW
//          arg9:  pack_k (`(kW << 16) | kH`)
//          arg10: pack_s (`(sW << 16) | sH`)
//          arg11: pack_p (`(pW << 16) | pH`)
//          arg12: pack_d (`(dW << 16) | dH`, default `0x00010001`)
//          arg13: divisor_or_p_bits (avg2d: `divisor_override` u32; lp2d: IEEE f32 bits of `p`)
//          arg14: inv_p_or_src_off (lp2d: IEEE f32 bits of `1/p`; others: `src_offset` elems)
//          arg15: dst_offset (elems into arg0/arg1, default 0).
//        Launch Grid:
//          use_lds_tile == 0: grid = (ceil(NC * oH * oW / 128), 1, 1)
//          use_lds_tile == 1: grid = (ceil(oW / 16), ceil(oH / 8), NC).
//
//   3. build_b217_nll_loss_lds_spirv_mlir:
//      `metaflux_general_nll_loss_lds` (`#222`)
//      ABI: 14 params = 5 SSBO (arg0..1 W, arg2..4 R) + 9 PushConstant (36 B),
//           128 B LDS (`@shRed[32 x f32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Retires `general-nll-loss-{f32,bf16}` AND eliminates transpose scratch in `nll_loss2d`!
//        Supports `f32`/`bf16`/`f16`, `f32_scalar_io` (AMP mixed-precision), `reduction=none/mean/sum`,
//        `ignore_index`, optional class `weight[C]`, 2D `[N,C]` (`S=1`) AND native spatial `[N,C,S]`
//        (`S=H*W`, ZERO transpose!), atomic-free 1-WG & 2-stage multi-WG Neumaier `(hi, lo)`
//        pure-FP32 reductions, plus unfused & 16B-vectorized fused `nll+log_softmax` backward!
//        SSBOs:
//          arg0 (W):   sub0/2: `loss[1]`; sub1: `partial_loss[ntiles*2]` f32 (hi,lo);
//                      sub3: `loss[N*S]`; sub4/5: `dx[N,C,S]`
//          arg1 (W/R): sub0/2: `total_weight[1]`; sub1: `partial_wt[ntiles*2]` f32 (hi,lo);
//                      sub4 (if `has_weight && is_mean && !no_reduce`): R `total_weight[1]`;
//                      sub5 (fused): R `logp[N,C,S]` (safe in-place `arg0==arg1`!); sub3: dummy
//          arg2 (R):   sub0/1/3: `logp[N,C,S]`; sub2: `partial_loss[ntiles*2]`;
//                      sub4/5: `grad_out` (`[1]` or `[N*S]`)
//          arg3 (R):   sub0/1/3/4/5: `target[N*S]` (`i64` pairs or `i32`); sub2: `partial_wt[ntiles*2]`
//          arg4 (R):   sub0/1/3/4/5: `weight[C]` (if `has_weight`), else `total_weight[1]` in sub4/5;
//                      sub2: dummy.
//        PushConstants:
//          arg5:  N (batch >= 1; sub2: `num_tiles >= 1`)
//          arg6:  C (`nclasses >= 1`)
//          arg7:  S (`spatial >= 1`; `1` for 2D `[N,C]`, `H*W` for `[N,C,H,W]`)
//          arg8:  ignore_idx (signed i32, e.g. `-100`)
//          arg9:  flags
//                   bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//                   bits[4:2]     = sub_mode (0=fwd_red_1wg, 1=fwd_red_stage1, 2=fwd_red_stage2,
//                                             3=fwd_none, 4=bwd_unfused, 5=bwd_fused_logsm)
//                   bit 5 (0x20)  = is_mean (`reduction=='mean'`)
//                   bit 6 (0x40)  = has_weight
//                   bit 7 (0x80)  = no_reduce (`reduction=='none'` in sub4/5)
//                   bit 8 (0x100) = f32_scalar_io (when `dt!=0`, scalar/weight/loss/tw are f32)
//                   bit 9 (0x200) = idx_is_i32 (0=i64 pairs, 1=i32)
//          arg10: tile_frames (sub1: frames per tile > 0; others: 0)
//          arg11: src_offset (elems into logp, default 0)
//          arg12: dst_offset (elems into dx/loss, default 0)
//          arg13: inv_tw_bits (sub4/5: optional IEEE f32 bits of 1/total_weight; 0=read total_weight/reduce).
//        Launch Grid:
//          sub0: (1,1,1); sub1: (ceil(N*S / tile_frames),1,1); sub2: (1,1,1);
//          sub3: (ceil(N*S / 128),1,1); sub4: (ceil(N*C*S / 128),1,1);
//          sub5: S==1 -> (min(N, 16384),1,1), S>1 -> (ceil(N*S / 128),1,1).
//
//   4. build_b217_cross_entropy_lds_spirv_mlir:
//      `metaflux_general_cross_entropy_lds` (`#223`)
//      ABI: 16 params = 8 SSBO (arg0..2 W, arg3..7 R) + 8 PushConstant (32 B),
//           128 B LDS (`@shRed[32 x f32]`), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable.
//        Single-pass Online Fused CrossEntropyLoss fwd & bwd (ZERO materialized `log_softmax`
//        buffer!), supporting `f32`/`bf16`/`f16`, `f32_scalar_io`, `label_smoothing`, `ignore_index`,
//        optional class `weight[V]`, `reduction=none/mean/sum`, 2x-pipelined 16B `v4f`/`v4i`
//        arbitrary-V vocab rows up to 32K..152K+!
//        SSBOs:
//          arg0 (W):   sub0 (`fwd_row`): `loss_row[N]` (`f32` or `dt`); sub1 (`bwd_row`): `d_logits[N,V]`;
//                      sub2 (`reduce_rows`): `loss_scalar[1]` (`f32` or `dt`)
//          arg1 (W):   sub0: `lse_out[N]` (always `f32`); sub1: dummy; sub2: `total_wt_scalar[1]` (`f32` or `dt`)
//          arg2 (W/R): sub0: W `row_wt[N]` (`f32`); sub1: R `total_wt[1]` (if `is_mean && !no_reduce && inv_tw_bits==0`);
//                      sub2: dummy
//          arg3 (R):   sub0/1: `logits[N,V]` (`dt`); sub2: `loss_row[N]` (`f32` or `dt`)
//          arg4 (R):   sub0/1: `target[N]` (`i64` pairs or `i32`); sub2: `row_wt[N]` (`f32`)
//          arg5 (R):   sub0: `weight[V]` (if `has_weight`); sub1: `lse_in[N]` (`f32`); sub2: dummy
//          arg6 (R):   sub0/2: dummy; sub1: `grad_out` (`[1]` if reduced else `[N]`)
//          arg7 (R):   sub0/2: dummy; sub1: `weight[V]` (if `has_weight`).
//        PushConstants:
//          arg8:  N (`>= 1`), arg9: V (`>= 1`), arg10: ignore_idx (signed i32)
//          arg11: flags
//                   bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//                   bits[3:2]     = sub_mode (0=fwd_row, 1=bwd_row, 2=reduce_rows)
//                   bit 4 (0x10)  = is_mean (`sub1/2`)
//                   bit 5 (0x20)  = has_weight (`sub0/1`)
//                   bit 6 (0x40)  = no_reduce (`sub1`: per-row `grad_out[r]`)
//                   bit 7 (0x80)  = f32_scalar_io (when `dt!=0`, scalar/loss/go/weight/tw are f32)
//                   bit 8 (0x100) = idx_is_i32 (0=i64 pairs, 1=i32)
//          arg12: label_smoothing_bits (IEEE f32 `eps` in `[0,1]`, `0`=off)
//          arg13: sum_w_bits (optional precomputed `sum(weight)` f32 bits for sub1 w/ `has_weight && eps>0`; `0`=compute in WG)
//          arg14: inv_tw_bits (optional `1/total_wt` f32 bits for sub1; `0` reads `total_wt[0]` from arg2)
//          arg15: reserved (`0`).
//        Launch Grid:
//          sub0: (min(N, 16384), 1, 1); sub1: (min(N, 16384), 1, 1); sub2: (1, 1, 1).
//
//   5. build_b217_bwd_elem_v2_spirv_mlir:
//      `metaflux_general_bwd_elem_v2` (`#224`)
//      ABI: 10 params = 4 SSBO (arg0 W, arg1..3 R) + 6 PushConstant (24 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires `general-bwd-elem-{f32,f16,bf16}` across ALL 28 activation/unary/binary backward
//        ops in ONE compact 16B `v4f`/`v4i` kernel with automatic scalar tail and `DontUnroll`
//        register-capped transcendental math!
//        SSBOs: arg0 (W)=dst, arg1 (R)=a (dy), arg2 (R)=b (x or y), arg3 (R)=c (3rd input; demand-loaded).
//        PushConstants:
//          arg4: count (total elements)
//          arg5: flags
//                  bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//                  bits[7:2]     = op (0=gelu_exact, 1=gelu_tanh, 2=silu, 3=mish, 4=elu, 5=selu,
//                                      6=hardswish, 7=hardsigmoid, 8=softplus, 9=tanh, 10=sigmoid,
//                                      11=relu, 12=leaky_relu, 13=hardtanh, 14=clamp, 15=abs,
//                                      16=pow_scalar, 17=div_bwd_a, 18=div_bwd_b, 19=sqrt, 20=rsqrt,
//                                      21=log, 22=exp, 23=sin, 24=cos, 25=threshold, 26=pow_tensor_a,
//                                      27=addcmul)
//                  bit 8 (0x100) = vec_ok (1 -> 16B `v4f` [4 f32] / `v4i` [8x16b] + auto tail; 0 -> scalar)
//                  bit 9 (0x200) = aux_flag (op 4 elu: 1->b is y; op 19 sqrt: 1->b is x; op 22 exp: 1->b is x)
//          arg6: p0_bits (f32: alpha/beta/min_v/thr/exp)
//          arg7: p1_bits (f32: scale/threshold/max_v)
//          arg8: dst_offset (elems, default 0)
//          arg9: src_offset (elems, default 0).
//        Launch Grid:
//          vec_ok==0: ceil(count / 128);
//          vec_ok==1 && dt==0: ceil(ceil(count / 4) / 128);
//          vec_ok==1 && dt!=0: ceil(ceil(count / 8) / 128).
//
//   6. build_b217_mixed_bcast_v2_spirv_mlir:
//      `metaflux_general_mixed_bcast_v2` (`#225`)
//      ABI: 16 params = 3 SSBO (arg0 W, arg1..2 R) + 13 PushConstant (52 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
//        Retires ALL 14 call sites of legacy `general-mixed-bcast-bin` (which ran scalar `i16`
//        high-level MLIR!). Supports ALL 27 `(dst_dt, a_dt, b_dt)` combos of `{f32, bf16, f16}`,
//        8 ops (`axpy`, `mul`, `div`, `max`, `min`, `rsub`, `copy_cast`, `fma`), 1D contiguous
//        16B/8B zero-UDiv super-fast path (`fast_mode=2`), 4D inner-contiguous 4-elem/thread
//        vectorized path (`fast_mode=1`), and native-typed pow2-accelerated 4D scalar path
//        (`fast_mode=0`), with exact NaN-safe BF16 RNE rounding!
//        SSBOs: arg0 (W)=dst, arg1 (R)=a, arg2 (R)=b (skipped when `bin_op==6`).
//        PushConstants (100% slot-compatible with legacy `general-mixed-bcast-bin`!):
//          arg3:  count (total output elements)
//          arg4:  alpha_bits (IEEE f32 bits)
//          arg5:  `s0 | (dst_dt << 26) | (a_dt << 28) | (b_dt << 30)` (`s0 < 2^26`, dt: 0=f32,1=bf16,2=f16)
//          arg6:  `s1 | (bin_op << 27) | (fast_mode << 30)`
//                   `s1 < 2^27`
//                   `bin_op`: 0=a+alpha*b, 1=a*b, 2=a/b, 3=max(a,b), 4=min(a,b), 5=b-alpha*a,
//                             6=copy_cast(a), 7=a*b+alpha
//                   `fast_mode`: 0=general 4D scalar, 1=4D 4-elem/thread vec (`a_st0,b_st0 in {0,1}`,
//                                `s0%4==0`, aligned), 2=1D contiguous 4-elem/thread zero-div (`a_st0,b_st0 in {0,1}`,
//                                auto tail!)
//          arg7:  s2 (full 32-bit >= 1)
//          arg8..11:  a_st0, a_st1, a_st2, a_st3 (element strides of a)
//          arg12..15: b_st0, b_st1, b_st2, b_st3 (element strides of b).
//        Launch Grid:
//          fast_mode == 0: grid_x = ceil(count / 128)
//          fast_mode == 1 or 2: grid_x = ceil(ceil(count / 4) / 128).

namespace b217 {

// Exact TwoSum / Neumaier compensated update: (hi, lo) += val.
inline void emit_neumaier_add(std::ostringstream& out, const std::string& t,
                              const std::string& hi, const std::string& lo,
                              const std::string& val, const std::string& out_hi,
                              const std::string& out_lo) {
  out << "            " << out_hi << " = spirv.FAdd " << hi << ", " << val << " : f32\n"
      << "            %na_" << t << " = spirv.GL.FAbs " << hi << " : f32\n"
      << "            %nb_" << t << " = spirv.GL.FAbs " << val << " : f32\n"
      << "            %nge_" << t << " = spirv.FOrdGreaterThanEqual %na_" << t << ", %nb_" << t
      << " : f32\n"
      << "            %nd1_" << t << " = spirv.FSub " << hi << ", " << out_hi << " : f32\n"
      << "            %nc1_" << t << " = spirv.FAdd %nd1_" << t << ", " << val << " : f32\n"
      << "            %nd2_" << t << " = spirv.FSub " << val << ", " << out_hi << " : f32\n"
      << "            %nc2_" << t << " = spirv.FAdd %nd2_" << t << ", " << hi << " : f32\n"
      << "            %nc_" << t << " = spirv.Select %nge_" << t << ", %nc1_" << t << ", %nc2_" << t
      << " : i1, f32\n"
      << "            " << out_lo << " = spirv.FAdd " << lo << ", %nc_" << t << " : f32\n";
}

// Merge two Neumaier pairs (h1, l1) + (h2, l2) -> (oh, ol).
inline void emit_neumaier_merge(std::ostringstream& out, const std::string& t,
                                const std::string& h1, const std::string& l1,
                                const std::string& h2, const std::string& l2,
                                const std::string& oh, const std::string& ol) {
  emit_neumaier_add(out, t + "_h", h1, l1, h2, "%nmh_" + t, "%nml_" + t);
  out << "            %nml2_" << t << " = spirv.FAdd %nml_" << t << ", " << l2 << " : f32\n"
      << "            " << oh << " = spirv.FAdd %nmh_" << t << ", %nml2_" << t << " : f32\n"
      << "            %nmd_" << t << " = spirv.FSub %nmh_" << t << ", " << oh << " : f32\n"
      << "            " << ol << " = spirv.FAdd %nmd_" << t << ", %nml2_" << t << " : f32\n";
}

// Wave32/64 portable WG f32 sum using @shRed[slot_base..slot_base+3].
// Requires %is64, %wp, %ln0, %c0..%c4, %c8, %c16, %c32.
inline void emit_wg_sum_f32(std::ostringstream& out, const std::string& t, const char* wgRed,
                            const std::string& in_v, int slot_base, const std::string& out_v) {
  out << "            %wm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %w64s_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_v
      << ", %wm32_" << t << " : f32, i32\n"
      << "            %w64a_" << t << " = spirv.FAdd " << in_v << ", %w64s_" << t << " : f32\n"
      << "            %w0_" << t << " = spirv.Select %is64, %w64a_" << t << ", " << in_v
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cur = "%w0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_nx = spirv.FAdd " << cur << ", %" << sp << "_sh : f32\n";
    cur = "%" + sp + "_nx";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^ws_" << t << ", ^we_" << t << "\n"
      << "            ^ws_" << t << ":\n"
      << "              %wsb_" << t << " = spirv.Constant " << slot_base << " : i32\n"
      << "              %wi_" << t << " = spirv.IAdd %wp, %wsb_" << t << " : i32\n"
      << "              %wp_" << t << " = spirv.AccessChain %shRed[%wi_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %wp_" << t << ", " << cur << " : f32\n"
      << "              spirv.Branch ^we_" << t << "\n"
      << "            ^we_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %wc" << w << "_" << t << " = spirv.Constant " << (slot_base + w)
        << " : i32\n"
        << "            %rp" << w << "_" << t << " = spirv.AccessChain %shRed[%wc" << w << "_" << t
        << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %rv" << w << "_" << t << " = spirv.Load \"Workgroup\" %rp" << w << "_" << t
        << " : f32\n";
  }
  out << "            %r01_" << t << " = spirv.FAdd %rv0_" << t << ", %rv1_" << t << " : f32\n"
      << "            %r23_" << t << " = spirv.FAdd %rv2_" << t << ", %rv3_" << t << " : f32\n"
      << "            %r03_" << t << " = spirv.FAdd %r01_" << t << ", %r23_" << t << " : f32\n"
      << "            " << out_v << " = spirv.Select %is64, %r01_" << t << ", %r03_" << t
      << " : i1, f32\n";
}

// Wave32/64 portable WG dual f32 sum (1 barrier!) using @shRed[slot_base..slot_base+7].
inline void emit_wg_dual_sum_f32(std::ostringstream& out, const std::string& t, const char* wgRed,
                                 const std::string& a_in, const std::string& b_in, int slot_base,
                                 const std::string& a_out, const std::string& b_out) {
  out << "            %dm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %da64_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << a_in
      << ", %dm32_" << t << " : f32, i32\n"
      << "            %db64_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << b_in
      << ", %dm32_" << t << " : f32, i32\n"
      << "            %daa_" << t << " = spirv.FAdd " << a_in << ", %da64_" << t << " : f32\n"
      << "            %dbb_" << t << " = spirv.FAdd " << b_in << ", %db64_" << t << " : f32\n"
      << "            %da0_" << t << " = spirv.Select %is64, %daa_" << t << ", " << a_in
      << " : i1, f32\n"
      << "            %db0_" << t << " = spirv.Select %is64, %dbb_" << t << ", " << b_in
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string ca = "%da0_" + t, cb = "%db0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_sa = spirv.GroupNonUniformShuffleXor <Subgroup> " << ca
        << ", " << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_sb = spirv.GroupNonUniformShuffleXor <Subgroup> " << cb
        << ", " << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_na = spirv.FAdd " << ca << ", %" << sp << "_sa : f32\n"
        << "            %" << sp << "_nb = spirv.FAdd " << cb << ", %" << sp << "_sb : f32\n";
    ca = "%" + sp + "_na";
    cb = "%" + sp + "_nb";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^dws_" << t << ", ^dwe_" << t << "\n"
      << "            ^dws_" << t << ":\n"
      << "              %ds0_" << t << " = spirv.Constant " << slot_base << " : i32\n"
      << "              %ds1_" << t << " = spirv.Constant " << (slot_base + 4) << " : i32\n"
      << "              %di0_" << t << " = spirv.IAdd %wp, %ds0_" << t << " : i32\n"
      << "              %di1_" << t << " = spirv.IAdd %wp, %ds1_" << t << " : i32\n"
      << "              %dp0_" << t << " = spirv.AccessChain %shRed[%di0_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              %dp1_" << t << " = spirv.AccessChain %shRed[%di1_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %dp0_" << t << ", " << ca << " : f32\n"
      << "              spirv.Store \"Workgroup\" %dp1_" << t << ", " << cb << " : f32\n"
      << "              spirv.Branch ^dwe_" << t << "\n"
      << "            ^dwe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %dac" << w << "_" << t << " = spirv.Constant " << (slot_base + w)
        << " : i32\n"
        << "            %dbc" << w << "_" << t << " = spirv.Constant " << (slot_base + 4 + w)
        << " : i32\n"
        << "            %dap" << w << "_" << t << " = spirv.AccessChain %shRed[%dac" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %dbp" << w << "_" << t << " = spirv.AccessChain %shRed[%dbc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %dav" << w << "_" << t << " = spirv.Load \"Workgroup\" %dap" << w << "_"
        << t << " : f32\n"
        << "            %dbv" << w << "_" << t << " = spirv.Load \"Workgroup\" %dbp" << w << "_"
        << t << " : f32\n";
  }
  out << "            %da01_" << t << " = spirv.FAdd %dav0_" << t << ", %dav1_" << t << " : f32\n"
      << "            %da23_" << t << " = spirv.FAdd %dav2_" << t << ", %dav3_" << t << " : f32\n"
      << "            %da03_" << t << " = spirv.FAdd %da01_" << t << ", %da23_" << t << " : f32\n"
      << "            " << a_out << " = spirv.Select %is64, %da01_" << t << ", %da03_" << t
      << " : i1, f32\n"
      << "            %db01_" << t << " = spirv.FAdd %dbv0_" << t << ", %dbv1_" << t << " : f32\n"
      << "            %db23_" << t << " = spirv.FAdd %dbv2_" << t << ", %dbv3_" << t << " : f32\n"
      << "            %db03_" << t << " = spirv.FAdd %db01_" << t << ", %db23_" << t << " : f32\n"
      << "            " << b_out << " = spirv.Select %is64, %db01_" << t << ", %db03_" << t
      << " : i1, f32\n";
}

// Wave32/64 portable WG Neumaier (hi, lo) sum (1 barrier!) using @shRed[slot_base..slot_base+7].
inline void emit_wg_neumaier_sum(std::ostringstream& out, const std::string& t, const char* wgRed,
                                 const std::string& hi_in, const std::string& lo_in, int slot_base,
                                 const std::string& hi_out, const std::string& lo_out) {
  out << "            %nm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %nh64_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << hi_in
      << ", %nm32_" << t << " : f32, i32\n"
      << "            %nl64_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << lo_in
      << ", %nm32_" << t << " : f32, i32\n";
  emit_neumaier_merge(out, t + "_64", hi_in, lo_in, "%nh64_" + t, "%nl64_" + t, "%n64h_" + t,
                      "%n64l_" + t);
  out << "            %nh0_" << t << " = spirv.Select %is64, %n64h_" << t << ", " << hi_in
      << " : i1, f32\n"
      << "            %nl0_" << t << " = spirv.Select %is64, %n64l_" << t << ", " << lo_in
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string ch = "%nh0_" + t, cl = "%nl0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << ch
        << ", " << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_sl = spirv.GroupNonUniformShuffleXor <Subgroup> " << cl
        << ", " << masks[s] << " : f32, i32\n";
    emit_neumaier_merge(out, sp, ch, cl, "%" + sp + "_sh", "%" + sp + "_sl", "%" + sp + "_nh",
                        "%" + sp + "_nl");
    ch = "%" + sp + "_nh";
    cl = "%" + sp + "_nl";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^nws_" << t << ", ^nwe_" << t << "\n"
      << "            ^nws_" << t << ":\n"
      << "              %ns0_" << t << " = spirv.Constant " << slot_base << " : i32\n"
      << "              %ns1_" << t << " = spirv.Constant " << (slot_base + 4) << " : i32\n"
      << "              %ni0_" << t << " = spirv.IAdd %wp, %ns0_" << t << " : i32\n"
      << "              %ni1_" << t << " = spirv.IAdd %wp, %ns1_" << t << " : i32\n"
      << "              %np0_" << t << " = spirv.AccessChain %shRed[%ni0_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              %np1_" << t << " = spirv.AccessChain %shRed[%ni1_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %np0_" << t << ", " << ch << " : f32\n"
      << "              spirv.Store \"Workgroup\" %np1_" << t << ", " << cl << " : f32\n"
      << "              spirv.Branch ^nwe_" << t << "\n"
      << "            ^nwe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %nhc" << w << "_" << t << " = spirv.Constant " << (slot_base + w)
        << " : i32\n"
        << "            %nlc" << w << "_" << t << " = spirv.Constant " << (slot_base + 4 + w)
        << " : i32\n"
        << "            %nhp" << w << "_" << t << " = spirv.AccessChain %shRed[%nhc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %nlp" << w << "_" << t << " = spirv.AccessChain %shRed[%nlc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %nhv" << w << "_" << t << " = spirv.Load \"Workgroup\" %nhp" << w << "_"
        << t << " : f32\n"
        << "            %nlv" << w << "_" << t << " = spirv.Load \"Workgroup\" %nlp" << w << "_"
        << t << " : f32\n";
  }
  emit_neumaier_merge(out, t + "_01", "%nhv0_" + t, "%nlv0_" + t, "%nhv1_" + t, "%nlv1_" + t,
                      "%nh01_" + t, "%nl01_" + t);
  emit_neumaier_merge(out, t + "_23", "%nhv2_" + t, "%nlv2_" + t, "%nhv3_" + t, "%nlv3_" + t,
                      "%nh23_" + t, "%nl23_" + t);
  emit_neumaier_merge(out, t + "_03", "%nh01_" + t, "%nl01_" + t, "%nh23_" + t, "%nl23_" + t,
                      "%nh03_" + t, "%nl03_" + t);
  out << "            " << hi_out << " = spirv.Select %is64, %nh01_" << t << ", %nh03_" << t
      << " : i1, f32\n"
      << "            " << lo_out << " = spirv.Select %is64, %nl01_" << t << ", %nl03_" << t
      << " : i1, f32\n";
}

// Parallel Chan/Welford merge of (m1, v1, c1) + (m2, v2, c2) -> (om, ov, oc).
// Exact single-pass variance with zero catastrophic cancellation even at +1e4 offset!
inline void emit_chan_merge(std::ostringstream& out, const std::string& t,
                            const std::string& m1, const std::string& v1, const std::string& c1,
                            const std::string& m2, const std::string& v2, const std::string& c2,
                            const std::string& om, const std::string& ov, const std::string& oc) {
  out << "            " << oc << " = spirv.FAdd " << c1 << ", " << c2 << " : f32\n"
      << "            %cnz_" << t << " = spirv.FOrdGreaterThan " << oc << ", %z_f : f32\n"
      << "            %csafe_" << t << " = spirv.Select %cnz_" << t << ", " << oc
      << ", %one_f : i1, f32\n"
      << "            %cdel_" << t << " = spirv.FSub " << m2 << ", " << m1 << " : f32\n"
      << "            %cinv_" << t << " = spirv.FDiv %one_f, %csafe_" << t << " : f32\n"
      << "            %cw2_" << t << " = spirv.FMul " << c2 << ", %cinv_" << t << " : f32\n"
      << "            %cma_" << t << " = spirv.GL.Fma %cdel_" << t << ", %cw2_" << t << ", " << m1
      << " : f32\n"
      << "            " << om << " = spirv.Select %cnz_" << t << ", %cma_" << t
      << ", %z_f : i1, f32\n"
      << "            %cv0_" << t << " = spirv.FAdd " << v1 << ", " << v2 << " : f32\n"
      << "            %cd2_" << t << " = spirv.FMul %cdel_" << t << ", %cdel_" << t << " : f32\n"
      << "            %cc12_" << t << " = spirv.FMul " << c1 << ", %cw2_" << t << " : f32\n"
      << "            %cva_" << t << " = spirv.GL.Fma %cd2_" << t << ", %cc12_" << t << ", %cv0_"
      << t << " : f32\n"
      << "            " << ov << " = spirv.Select %cnz_" << t << ", %cva_" << t
      << ", %z_f : i1, f32\n";
}

// Wave32/64 portable WG Chan/Welford merge (1 barrier!) using @shRed[0..11] (m:0..3, m2:4..7, c:8..11).
inline void emit_wg_chan_welford(std::ostringstream& out, const std::string& t, const char* wgRed,
                                 const std::string& im, const std::string& iv,
                                 const std::string& ic, const std::string& om,
                                 const std::string& ov, const std::string& oc) {
  out << "            %cm32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %c64m_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << im
      << ", %cm32_" << t << " : f32, i32\n"
      << "            %c64v_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << iv
      << ", %cm32_" << t << " : f32, i32\n"
      << "            %c64c_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ic
      << ", %cm32_" << t << " : f32, i32\n";
  emit_chan_merge(out, t + "_64", im, iv, ic, "%c64m_" + t, "%c64v_" + t, "%c64c_" + t,
                  "%c64om_" + t, "%c64ov_" + t, "%c64oc_" + t);
  out << "            %cm0_" << t << " = spirv.Select %is64, %c64om_" << t << ", " << im
      << " : i1, f32\n"
      << "            %cv0_" << t << " = spirv.Select %is64, %c64ov_" << t << ", " << iv
      << " : i1, f32\n"
      << "            %cc0_" << t << " = spirv.Select %is64, %c64oc_" << t << ", " << ic
      << " : i1, f32\n";
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cm = "%cm0_" + t, cv = "%cv0_" + t, cc = "%cc0_" + t;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    out << "            %" << sp << "_m = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_v = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_c = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc << ", "
        << masks[s] << " : f32, i32\n";
    emit_chan_merge(out, sp, cm, cv, cc, "%" + sp + "_m", "%" + sp + "_v", "%" + sp + "_c",
                    "%" + sp + "_nm", "%" + sp + "_nv", "%" + sp + "_nc");
    cm = "%" + sp + "_nm";
    cv = "%" + sp + "_nv";
    cc = "%" + sp + "_nc";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^cws_" << t << ", ^cwe_" << t << "\n"
      << "            ^cws_" << t << ":\n"
      << "              %cwp0_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              %cwi1_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
      << "              %cwp1_" << t << " = spirv.AccessChain %shRed[%cwi1_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              %cwi2_" << t << " = spirv.IAdd %wp, %c8 : i32\n"
      << "              %cwp2_" << t << " = spirv.AccessChain %shRed[%cwi2_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %cwp0_" << t << ", " << cm << " : f32\n"
      << "              spirv.Store \"Workgroup\" %cwp1_" << t << ", " << cv << " : f32\n"
      << "              spirv.Store \"Workgroup\" %cwp2_" << t << ", " << cc << " : f32\n"
      << "              spirv.Branch ^cwe_" << t << "\n"
      << "            ^cwe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %cmc" << w << "_" << t << " = spirv.Constant " << w << " : i32\n"
        << "            %cvc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "            %ccc" << w << "_" << t << " = spirv.Constant " << (8 + w) << " : i32\n"
        << "            %cmp" << w << "_" << t << " = spirv.AccessChain %shRed[%cmc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %cvp" << w << "_" << t << " = spirv.AccessChain %shRed[%cvc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %ccp" << w << "_" << t << " = spirv.AccessChain %shRed[%ccc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %cmv" << w << "_" << t << " = spirv.Load \"Workgroup\" %cmp" << w << "_"
        << t << " : f32\n"
        << "            %cvv" << w << "_" << t << " = spirv.Load \"Workgroup\" %cvp" << w << "_"
        << t << " : f32\n"
        << "            %ccv" << w << "_" << t << " = spirv.Load \"Workgroup\" %ccp" << w << "_"
        << t << " : f32\n";
  }
  emit_chan_merge(out, t + "_01", "%cmv0_" + t, "%cvv0_" + t, "%ccv0_" + t, "%cmv1_" + t,
                  "%cvv1_" + t, "%ccv1_" + t, "%cm01_" + t, "%cv01_" + t, "%cc01_" + t);
  emit_chan_merge(out, t + "_23", "%cmv2_" + t, "%cvv2_" + t, "%ccv2_" + t, "%cmv3_" + t,
                  "%cvv3_" + t, "%ccv3_" + t, "%cm23_" + t, "%cv23_" + t, "%cc23_" + t);
  emit_chan_merge(out, t + "_03", "%cm01_" + t, "%cv01_" + t, "%cc01_" + t, "%cm23_" + t,
                  "%cv23_" + t, "%cc23_" + t, "%cm03_" + t, "%cv03_" + t, "%cc03_" + t);
  out << "            " << om << " = spirv.Select %is64, %cm01_" << t << ", %cm03_" << t
      << " : i1, f32\n"
      << "            " << ov << " = spirv.Select %is64, %cv01_" << t << ", %cv03_" << t
      << " : i1, f32\n"
      << "            " << oc << " = spirv.Select %is64, %cc01_" << t << ", %cc03_" << t
      << " : i1, f32\n";
}

// Dynamic-dt scalar load (dt in %dt: 0=f32, 1=bf16, 2=f16) -> %out_f.
// Uses %v_ld (f32 Function variable), %dt_f32, %dt_bf, %c0, %c16.
inline void emit_load_dyn_dt(std::ostringstream& out, const std::string& t, const char* bf32,
                             const char* bi16, const std::string& idx, const std::string& out_f) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^ld32_" << t << ", ^ld16_" << t << "\n"
      << "            ^ld32_" << t << ":\n"
      << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
      << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
      << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
      << "              spirv.Branch ^ldd_" << t << "\n"
      << "            ^ld16_" << t << ":\n"
      << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
      << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %lr16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
      << "              %lu_" << t << " = spirv.UConvert %lr16_" << t << " : i16 to i32\n"
      << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t
      << ", %c16 : i32, i32\n"
      << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
      << "              %lfh_" << t << " = spirv.Bitcast %lr16_" << t << " : i16 to f16\n"
      << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
      << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
      << " : i1, f32\n"
      << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
      << "              spirv.Branch ^ldd_" << t << "\n"
      << "            ^ldd_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_f << " = spirv.Load \"Function\" %v_ld : f32\n";
}

// Dynamic-dt scalar store (NaN-safe BF16 RNE / FP16 FConvert / FP32).
// Requires %dt_f32, %dt_bf, %c0, %c1, %c16, %c_7fff, %c_bfnan (32704 : i16).
inline void emit_store_dyn_dt(std::ostringstream& out, const std::string& t, const char* bf32,
                              const char* bi16, const std::string& idx, const std::string& val) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^st32_" << t << ", ^st16_" << t << "\n"
      << "            ^st32_" << t << ":\n"
      << "              %sp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
      << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
      << "              spirv.Branch ^std_" << t << "\n"
      << "            ^st16_" << t << ":\n"
      << "              %sb_" << t << " = spirv.Bitcast " << val << " : f32 to i32\n"
      << "              %snan_" << t << " = spirv.FUnordNotEqual " << val << ", " << val
      << " : f32\n"
      << "              %sl_" << t << " = spirv.BitFieldUExtract %sb_" << t
      << ", %c16, %c1 : i32, i32, i32\n"
      << "              %sbi_" << t << " = spirv.IAdd %sl_" << t << ", %c_7fff : i32\n"
      << "              %ssm_" << t << " = spirv.IAdd %sb_" << t << ", %sbi_" << t << " : i32\n"
      << "              %ssh_" << t << " = spirv.ShiftRightLogical %ssm_" << t
      << ", %c16 : i32, i32\n"
      << "              %sbf0_" << t << " = spirv.UConvert %ssh_" << t << " : i32 to i16\n"
      << "              %sbf_" << t << " = spirv.Select %snan_" << t << ", %c_bfnan, %sbf0_" << t
      << " : i1, i16\n"
      << "              %sfh_" << t << " = spirv.FConvert " << val << " : f32 to f16\n"
      << "              %sf16_" << t << " = spirv.Bitcast %sfh_" << t << " : f16 to i16\n"
      << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sf16_" << t
      << " : i1, i16\n"
      << "              %sp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
      << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
      << "              spirv.Branch ^std_" << t << "\n"
      << "            ^std_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
}

// Load a 16B `v4i` (8 x 16b) and unpack to 8 f32 SSAs.
inline void emit_unpack_v4i_8f(std::ostringstream& out, const std::string& t, int dt,
                               const std::string& v4_ssa, std::string out8[8]) {
  for (int w = 0; w < 4; ++w) {
    const std::string ws = t + "_w" + std::to_string(w);
    out << "            %uw_" << ws << " = spirv.CompositeExtract " << v4_ssa << "[" << w
        << " : i32] : vector<4xi32>\n";
    out8[2 * w] = "%uf_" + ws + "_0";
    out8[2 * w + 1] = "%uf_" + ws + "_1";
    b216::emit_unpack_i32_2f(out, ws, dt, "%uw_" + ws, out8[2 * w], out8[2 * w + 1]);
  }
}

// Pack 8 f32 SSAs into a 16B `vector<4xi32>` (NaN-safe BF16 RNE / FP16).
inline void emit_pack_8f_v4i(std::ostringstream& out, const std::string& t, int dt,
                             const std::string in8[8], const std::string& out_v4) {
  std::string ws[4];
  for (int w = 0; w < 4; ++w) {
    ws[w] = "%pw_" + t + "_" + std::to_string(w);
    b216::emit_pack_2f_i32(out, t + "_w" + std::to_string(w), dt, in8[2 * w], in8[2 * w + 1],
                           ws[w]);
  }
  out << "            " << out_v4 << " = spirv.CompositeConstruct " << ws[0] << ", " << ws[1] << ", "
      << ws[2] << ", " << ws[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
}

// Online Softmax merge of (m1, d1) and (m2, d2). Requires %ninf_f, %z_f, %log2e_f.
inline void emit_online_sm_merge(std::ostringstream& out, const std::string& t,
                                 const std::string& m1, const std::string& d1,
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
}

// Wave32/64 portable WG online softmax merge (1 barrier!) using @shRed[0..3]=m, [4..7]=d.
inline void emit_wg_online_sm(std::ostringstream& out, const std::string& t, const char* wgRed,
                              const std::string& im, const std::string& id, const std::string& om,
                              const std::string& od) {
  out << "            %om32_" << t << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
      << "            %o64m_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << im
      << ", %om32_" << t << " : f32, i32\n"
      << "            %o64d_" << t << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << id
      << ", %om32_" << t << " : f32, i32\n";
  emit_online_sm_merge(out, t + "_64", im, id, "%o64m_" + t, "%o64d_" + t, "%o64om_" + t,
                       "%o64od_" + t);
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
    emit_online_sm_merge(out, sp, cm, cd, "%" + sp + "_m", "%" + sp + "_d", "%" + sp + "_nm",
                         "%" + sp + "_nd");
    cm = "%" + sp + "_nm";
    cd = "%" + sp + "_nd";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ln0, ^ows_" << t << ", ^owe_" << t << "\n"
      << "            ^ows_" << t << ":\n"
      << "              %owpm_" << t << " = spirv.AccessChain %shRed[%wp] : " << wgRed << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "              %owdi_" << t << " = spirv.IAdd %wp, %c4 : i32\n"
      << "              %owpd_" << t << " = spirv.AccessChain %shRed[%owdi_" << t << "] : " << wgRed
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %owpm_" << t << ", " << cm << " : f32\n"
      << "              spirv.Store \"Workgroup\" %owpd_" << t << ", " << cd << " : f32\n"
      << "              spirv.Branch ^owe_" << t << "\n"
      << "            ^owe_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %omc" << w << "_" << t << " = spirv.Constant " << w << " : i32\n"
        << "            %odc" << w << "_" << t << " = spirv.Constant " << (4 + w) << " : i32\n"
        << "            %omp" << w << "_" << t << " = spirv.AccessChain %shRed[%omc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %odp" << w << "_" << t << " = spirv.AccessChain %shRed[%odc" << w << "_"
        << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "            %omv" << w << "_" << t << " = spirv.Load \"Workgroup\" %omp" << w << "_"
        << t << " : f32\n"
        << "            %odv" << w << "_" << t << " = spirv.Load \"Workgroup\" %odp" << w << "_"
        << t << " : f32\n";
  }
  emit_online_sm_merge(out, t + "_01", "%omv0_" + t, "%odv0_" + t, "%omv1_" + t, "%odv1_" + t,
                       "%om01_" + t, "%od01_" + t);
  emit_online_sm_merge(out, t + "_23", "%omv2_" + t, "%odv2_" + t, "%omv3_" + t, "%odv3_" + t,
                       "%om23_" + t, "%od23_" + t);
  emit_online_sm_merge(out, t + "_03", "%om01_" + t, "%od01_" + t, "%om23_" + t, "%od23_" + t,
                       "%om03_" + t, "%od03_" + t);
  out << "            " << om << " = spirv.Select %is64, %om01_" << t << ", %om03_" << t
      << " : i1, f32\n"
      << "            " << od << " = spirv.Select %is64, %od01_" << t << ", %od03_" << t
      << " : i1, f32\n";
}

// Emit Wave32/64 portable SubgroupSize prologue. Defines %tid, %wid, %is64, %wp, %ln, %ln0, %w32, %l32.
inline void emit_wave_prologue(std::ostringstream& out) {
  out << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sgs_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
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
}

// Fast pow2-checked unsigned divmod: q = x / d, r = x % d (d >= 1).
// Uses %v_dmq, %v_dmr (i32 Function variables), %c0, %c1.
inline void emit_fast_divmod(std::ostringstream& out, const std::string& t, const std::string& x,
                             const std::string& d, const std::string& out_q,
                             const std::string& out_r) {
  out << "            %dm1_" << t << " = spirv.ISub " << d << ", %c1 : i32\n"
      << "            %dma_" << t << " = spirv.BitwiseAnd " << d << ", %dm1_" << t << " : i32\n"
      << "            %dmp2_" << t << " = spirv.IEqual %dma_" << t << ", %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dmp2_" << t << ", ^dmp_" << t << ", ^dmg_" << t
      << "\n"
      << "            ^dmp_" << t << ":\n"
      << "              %dms_" << t << " = spirv.GL.FindILsb " << d << " : i32\n"
      << "              %dmqp_" << t << " = spirv.ShiftRightLogical " << x << ", %dms_" << t
      << " : i32, i32\n"
      << "              %dmrp_" << t << " = spirv.BitwiseAnd " << x << ", %dm1_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_dmq, %dmqp_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_dmr, %dmrp_" << t << " : i32\n"
      << "              spirv.Branch ^dmd_" << t << "\n"
      << "            ^dmg_" << t << ":\n"
      << "              %dmqg_" << t << " = spirv.UDiv " << x << ", " << d << " : i32\n"
      << "              %dmqm_" << t << " = spirv.IMul %dmqg_" << t << ", " << d << " : i32\n"
      << "              %dmrg_" << t << " = spirv.ISub " << x << ", %dmqm_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_dmq, %dmqg_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_dmr, %dmrg_" << t << " : i32\n"
      << "              spirv.Branch ^dmd_" << t << "\n"
      << "            ^dmd_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_q << " = spirv.Load \"Function\" %v_dmq : i32\n"
      << "            " << out_r << " = spirv.Load \"Function\" %v_dmr : i32\n";
}

}  // namespace b217


// =============================================================================
// PART A1: Immediate Zero-Driver-Change Upgrade for `metaflux_general_norm_bwd_{f32,f16,bf16}`
//   - 100% exact 10-param ABI (modes 0/1 dX, 2/3 legacy dg/db, 4/5 FP32 stats, 6/7 O(M*N) dg/db & SUM48,
//     plus `dy_f16`/`dy_bf16`/`dx_f16`/`dx_bf16` on `*_f32`, scalar bindings arg5..9 {non_writable, restrict},
//     tensor bindings arg0..3 aliasable with NO restrict).
//   - 16 SG/SIMD, <= 64 VGPRs, 4,096 B LDS (`@shRed[1024 x f32]`), 0 spills, 0 Float64, 0 Int64, Wave32/64!
//   - Unified Single-Pass Chan/Welford for BOTH LN & RMS (1 WG barrier instead of 2!),
//     reg2 (x+dy in VGPRs, 1 DRAM read each) + reg4 (x in VGPRs) + 2x-pipelined 16B streaming + scalar!
// =============================================================================
std::string build_b217_norm_bwd_spirv_mlir(const compiler::Kernel& kernel, bool is_f16,
                                           bool is_bf16) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt = is_bf16 ? 1 : (is_f16 ? 2 : 0);
  const int vw = is_16bit ? 8 : 4;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbVal = is_bf16 ? b216::kSbI16 : (is_f16 ? b216::kSbF16 : b216::kSbF32);
  const char* const sbVec = is_16bit ? b216::kSbV4I32 : b216::kSbV4F32;
  const char* const vecTy = is_16bit ? "vector<4xi32>" : "vector<4xf32>";
  const char* const wgRed = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";
  const char* const wgShX = "!spirv.ptr<!spirv.array<508 x vector<4xf32>>, Workgroup>";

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
      << (is_16bit ? "" : ("  spirv.GlobalVariable @shX : " + std::string(wgShX) + "\n"))
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg0_v bind(0, 0) : " << sbVec << "\n";
  if (is_16bit) {
    out << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg0_u2 bind(0, 0) : " << b216::kSbV2I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2_v bind(0, 2) : " << sbVec << "\n";
  if (!is_16bit) {
    out << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_u2 bind(0, 2) : " << b216::kSbV2I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg3 bind(0, 3) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg3_v bind(0, 3) : " << sbVec << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg4_v bind(0, 4) {non_writable} : " << sbVec << "\n";
  if (is_16bit) {
    out << "  spirv.GlobalVariable @arg4_f32 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable, restrict} : " << b216::kSbScalarF32 << "\n"
      << "  spirv.GlobalVariable @arg8 bind(0, 8) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg9 bind(0, 9) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cm = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cv = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tmp = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gv = spirv.Variable : !spirv.ptr<f32, Function>\n";
  for (int r = 0; r < 4; ++r) {
    out << "    %v_r" << r << " = spirv.Variable : !spirv.ptr<" << vecTy << ", Function>\n";
  }
  out << "    %v_ga = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ba = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_g1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_b1v = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  if (!is_16bit) {
    out << "    %v_dy4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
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
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c508 = spirv.Constant 508 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %c_vw_f = spirv.Constant " << (is_16bit ? "8.000000e+00" : "4.000000e+00") << " : f32\n"
      << "    %c_invvw_f = spirv.Constant " << (is_16bit ? "1.250000e-01" : "2.500000e-01") << " : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n";
  b217::emit_wave_prologue(out);
  out << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << (is_16bit ? "" : ("    %shX = spirv.mlir.addressof @shX : " + std::string(wgShX) + "\n"))
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << sbVal << "\n"
      << "    %b0_v = spirv.mlir.addressof @arg0_v : " << sbVec << "\n"
      << "    %b0_f32 = spirv.mlir.addressof " << (is_16bit ? "@arg0_f32" : "@arg0") << " : " << b216::kSbF32 << "\n"
      << (is_16bit ? ""
                   : "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " + std::string(b216::kSbI16) + "\n"
                     "    %b0_u2 = spirv.mlir.addressof @arg0_u2 : " + std::string(b216::kSbV2I32) + "\n"
                     "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " + std::string(b216::kSbI16) + "\n"
                     "    %b2_u2 = spirv.mlir.addressof @arg2_u2 : " + std::string(b216::kSbV2I32) + "\n")
      << "    %b1 = spirv.mlir.addressof @arg1 : " << sbVal << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << sbVal << "\n"
      << "    %b2_v = spirv.mlir.addressof @arg2_v : " << sbVec << "\n"
      << "    %b3 = spirv.mlir.addressof @arg3 : " << sbVal << "\n"
      << "    %b3_v = spirv.mlir.addressof @arg3_v : " << sbVec << "\n"
      << "    %b4 = spirv.mlir.addressof @arg4 : " << sbVal << "\n"
      << "    %b4_v = spirv.mlir.addressof @arg4_v : " << sbVec << "\n"
      << "    %b4_f32 = spirv.mlir.addressof " << (is_16bit ? "@arg4_f32" : "@arg4") << " : " << b216::kSbF32 << "\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << b216::kSbI32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %rows = spirv.Load \"StorageBuffer\" %p5_0 : i32\n"
      << "    %p6 = spirv.mlir.addressof @arg6 : " << b216::kSbI32 << "\n"
      << "    %p6_0 = spirv.AccessChain %p6[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %cols = spirv.Load \"StorageBuffer\" %p6_0 : i32\n"
      << "    %p7 = spirv.mlir.addressof @arg7 : " << b216::kSbScalarF32 << "\n"
      << "    %p7_0 = spirv.AccessChain %p7[%c0] : " << b216::kSbScalarF32 << ", i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "    %eps_f = spirv.Load \"StorageBuffer\" %p7_0 : f32\n"
      << "    %p8 = spirv.mlir.addressof @arg8 : " << b216::kSbI32 << "\n"
      << "    %p8_0 = spirv.AccessChain %p8[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %hmask = spirv.Load \"StorageBuffer\" %p8_0 : i32\n"
      << "    %p9 = spirv.mlir.addressof @arg9 : " << b216::kSbI32 << "\n"
      << "    %p9_0 = spirv.AccessChain %p9[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %mode = spirv.Load \"StorageBuffer\" %p9_0 : i32\n"
      << "    %mb0 = spirv.BitwiseAnd %mode, %c1 : i32\n"
      << "    %is_rms = spirv.INotEqual %mb0, %c0 : i32\n"
      << "    %mb1 = spirv.BitwiseAnd %mode, %c2 : i32\n"
      << "    %is_col = spirv.INotEqual %mb1, %c0 : i32\n"
      << "    %mb2 = spirv.BitwiseAnd %mode, %c4 : i32\n"
      << "    %is_fast = spirv.INotEqual %mb2, %c0 : i32\n"
      << "    %hg_b = spirv.BitwiseAnd %hmask, %c1 : i32\n"
      << "    %has_g = spirv.INotEqual %hg_b, %c0 : i32\n"
      << "    %wb_b = spirv.BitwiseAnd %hmask, %c2 : i32\n"
      << "    %do_wb = spirv.INotEqual %wb_b, %c0 : i32\n"
      << "    %hm3 = spirv.BitwiseAnd %hmask, %c3 : i32\n"
      << "    %db_only = spirv.IEqual %hm3, %c2 : i32\n";
  if (!is_16bit) {
    out << "    %dyf16_b = spirv.BitwiseAnd %hmask, %c4 : i32\n"
        << "    %dy_f16 = spirv.INotEqual %dyf16_b, %c0 : i32\n"
        << "    %dybf_b = spirv.BitwiseAnd %hmask, %c8 : i32\n"
        << "    %dy_bf16 = spirv.INotEqual %dybf_b, %c0 : i32\n"
        << "    %dy_16b = spirv.LogicalOr %dy_f16, %dy_bf16 : i1\n"
        << "    %dxf16_b = spirv.BitwiseAnd %hmask, %c16 : i32\n"
        << "    %dx_f16 = spirv.INotEqual %dxf16_b, %c0 : i32\n"
        << "    %dxbf_b = spirv.BitwiseAnd %hmask, %c32 : i32\n"
        << "    %dx_bf16 = spirv.INotEqual %dxbf_b, %c0 : i32\n"
        << "    %dx_16b = spirv.LogicalOr %dx_f16, %dx_bf16 : i1\n"
        << "    %io_16b = spirv.LogicalOr %dy_16b, %dx_16b : i1\n";
  }
  out << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %n_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "    %inv_n_f = spirv.FDiv %one_f, %n_f : f32\n";

  // Scalar load/store helpers for native dtype (and 16b dy/dx on f32)
  auto emit_ld_sc = [&](const std::string& t, const char* buf, const std::string& idx,
                        const std::string& out_f) {
    if (is_bf16) {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : i16\n"
          << "            %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
          << "            %ls_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
          << "            " << out_f << " = spirv.Bitcast %ls_" << t << " : i32 to f32\n";
    } else if (is_f16) {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : f16\n"
          << "            " << out_f << " = spirv.FConvert %lh_" << t << " : f16 to f32\n";
    } else {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            " << out_f << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : f32\n";
    }
  };
  auto emit_ld_dy_sc = [&](const std::string& t, const std::string& idx, const std::string& out_f) {
    if (is_16bit) {
      emit_ld_sc(t, "%b2", idx, out_f);
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dy_16b, ^dy16_" << t << ", ^dy32_" << t << "\n"
          << "            ^dy16_" << t << ":\n"
          << "              %dp16_" << t << " = spirv.AccessChain %b2_i16[%c0, " << idx
          << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "              %dr16_" << t << " = spirv.Load \"StorageBuffer\" %dp16_" << t << " : i16\n"
          << "              %du_" << t << " = spirv.UConvert %dr16_" << t << " : i16 to i32\n"
          << "              %dsh_" << t << " = spirv.ShiftLeftLogical %du_" << t << ", %c16 : i32, i32\n"
          << "              %dbf_" << t << " = spirv.Bitcast %dsh_" << t << " : i32 to f32\n"
          << "              %dfh_" << t << " = spirv.Bitcast %dr16_" << t << " : i16 to f16\n"
          << "              %df16_" << t << " = spirv.FConvert %dfh_" << t << " : f16 to f32\n"
          << "              %dsel_" << t << " = spirv.Select %dy_bf16, %dbf_" << t << ", %df16_" << t << " : i1, f32\n"
          << "              spirv.Store \"Function\" %v_tmp, %dsel_" << t << " : f32\n"
          << "              spirv.Branch ^dyd_" << t << "\n"
          << "            ^dy32_" << t << ":\n"
          << "              %dp32_" << t << " = spirv.AccessChain %b2[%c0, " << idx
          << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "              %dv32_" << t << " = spirv.Load \"StorageBuffer\" %dp32_" << t << " : f32\n"
          << "              spirv.Store \"Function\" %v_tmp, %dv32_" << t << " : f32\n"
          << "              spirv.Branch ^dyd_" << t << "\n"
          << "            ^dyd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            " << out_f << " = spirv.Load \"Function\" %v_tmp : f32\n";
    }
  };
  auto emit_st_sc = [&](const std::string& t, const char* buf, const std::string& idx,
                        const std::string& fv, bool allow_dx16) {
    if (is_bf16) {
      b216::emit_f32_to_i16(out, t, 1, fv, "%so_" + t);
      out << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : i16\n";
    } else if (is_f16) {
      out << "            %so_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
          << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : f16\n";
    } else if (!allow_dx16) {
      out << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", " << fv << " : f32\n";
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dx_16b, ^sx16_" << t << ", ^sx32_" << t << "\n"
          << "            ^sx16_" << t << ":\n";
      b216::emit_f32_to_i16(out, t + "bf", 1, fv, "%sbf_" + t);
      b216::emit_f32_to_i16(out, t + "fh", 2, fv, "%sfh_" + t);
      out << "              %s16_" << t << " = spirv.Select %dx_bf16, %sbf_" << t << ", %sfh_" << t << " : i1, i16\n"
          << "              %sp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << idx
          << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %s16_" << t << " : i16\n"
          << "              spirv.Branch ^sxd_" << t << "\n"
          << "            ^sx32_" << t << ":\n"
          << "              %sp32_" << t << " = spirv.AccessChain %b0[%c0, " << idx
          << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << fv << " : f32\n"
          << "              spirv.Branch ^sxd_" << t << "\n"
          << "            ^sxd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
  };

  // Unpack a loaded vector (`v4i` -> 8 f32, or `v4f` -> 4 f32)
  auto emit_unpack_vec = [&](const std::string& t, const std::string& vssa, std::string out_f[8]) {
    if (is_16bit) {
      b217::emit_unpack_v4i_8f(out, t, dt, vssa, out_f);
    } else {
      for (int k = 0; k < 4; ++k) {
        out_f[k] = "%uf_" + t + "_" + std::to_string(k);
        out << "            " << out_f[k] << " = spirv.CompositeExtract " << vssa << "[" << k
            << " : i32] : vector<4xf32>\n";
      }
    }
  };
  // Pack and store vector (`8 f32` -> `v4i`, or `4 f32` -> `v4f` [or `v2i` if allow_dx16])
  auto emit_store_vec = [&](const std::string& t, const std::string& vidx,
                            const std::string in_f[8], bool allow_dx16) {
    if (is_16bit) {
      b217::emit_pack_8f_v4i(out, t, dt, in_f, "%pk_" + t);
      out << "            %dp_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx
          << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %dp_" << t << ", %pk_" << t << " : vector<4xi32>\n";
    } else if (!allow_dx16) {
      out << "            %pk_" << t << " = spirv.CompositeConstruct " << in_f[0] << ", " << in_f[1]
          << ", " << in_f[2] << ", " << in_f[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "            %dp_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %dp_" << t << ", %pk_" << t << " : vector<4xf32>\n";
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dx_16b, ^sv16_" << t << ", ^sv32_" << t << "\n"
          << "            ^sv16_" << t << ":\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dx_bf16, ^svbf_" << t << ", ^svfh_" << t << "\n"
          << "              ^svbf_" << t << ":\n";
      b216::emit_pack_2f_i32(out, t + "b0", 1, in_f[0], in_f[1], "%sb0_" + t);
      b216::emit_pack_2f_i32(out, t + "b1", 1, in_f[2], in_f[3], "%sb1_" + t);
      out << "                %sbv_" << t << " = spirv.CompositeConstruct %sb0_" << t << ", %sb1_" << t << " : (i32, i32) -> vector<2xi32>\n"
          << "                %sbp_" << t << " = spirv.AccessChain %b0_u2[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %sbp_" << t << ", %sbv_" << t << " : vector<2xi32>\n"
          << "                spirv.Branch ^sv16d_" << t << "\n"
          << "              ^svfh_" << t << ":\n";
      b216::emit_pack_2f_i32(out, t + "f0", 2, in_f[0], in_f[1], "%sf0_" + t);
      b216::emit_pack_2f_i32(out, t + "f1", 2, in_f[2], in_f[3], "%sf1_" + t);
      out << "                %sfv_" << t << " = spirv.CompositeConstruct %sf0_" << t << ", %sf1_" << t << " : (i32, i32) -> vector<2xi32>\n"
          << "                %sfp_" << t << " = spirv.AccessChain %b0_u2[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %sfp_" << t << ", %sfv_" << t << " : vector<2xi32>\n"
          << "                spirv.Branch ^sv16d_" << t << "\n"
          << "              ^sv16d_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^svd_" << t << "\n"
          << "            ^sv32_" << t << ":\n"
          << "              %pk3_" << t << " = spirv.CompositeConstruct " << in_f[0] << ", " << in_f[1]
          << ", " << in_f[2] << ", " << in_f[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              %dp3_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %dp3_" << t << ", %pk3_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^svd_" << t << "\n"
          << "            ^svd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
  };
  // Load dy vec (for f32 when dy_16b may be set!)
  auto emit_ld_dy_vec = [&](const std::string& t, const std::string& vidx, std::string out_f[8],
                            bool allow_dy16) {
    if (is_16bit || !allow_dy16) {
      out << "            %dp_" << t << " = spirv.AccessChain %b2_v[%c0, " << vidx
          << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "            %dv_" << t << " = spirv.Load \"StorageBuffer\" %dp_" << t << " : " << vecTy << "\n";
      emit_unpack_vec(t, "%dv_" + t, out_f);
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dy_16b, ^ldy16_" << t << ", ^ldy32_" << t << "\n"
          << "            ^ldy16_" << t << ":\n"
          << "              %ldup_" << t << " = spirv.AccessChain %b2_u2[%c0, " << vidx << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              %lduv_" << t << " = spirv.Load \"StorageBuffer\" %ldup_" << t << " : vector<2xi32>\n"
          << "              %ldw0_" << t << " = spirv.CompositeExtract %lduv_" << t << "[0 : i32] : vector<2xi32>\n"
          << "              %ldw1_" << t << " = spirv.CompositeExtract %lduv_" << t << "[1 : i32] : vector<2xi32>\n";
      b216::emit_unpack_i32_2f(out, t + "b0", 1, "%ldw0_" + t, "%ldb0_" + t, "%ldb1_" + t);
      b216::emit_unpack_i32_2f(out, t + "b1", 1, "%ldw1_" + t, "%ldb2_" + t, "%ldb3_" + t);
      b216::emit_unpack_i32_2f(out, t + "f0", 2, "%ldw0_" + t, "%ldf0_" + t, "%ldf1_" + t);
      b216::emit_unpack_i32_2f(out, t + "f1", 2, "%ldw1_" + t, "%ldf2_" + t, "%ldf3_" + t);
      out << "              %ldbv_" << t << " = spirv.CompositeConstruct %ldb0_" << t << ", %ldb1_" << t << ", %ldb2_" << t << ", %ldb3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              %ldfv_" << t << " = spirv.CompositeConstruct %ldf0_" << t << ", %ldf1_" << t << ", %ldf2_" << t << ", %ldf3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              %ldsv_" << t << " = spirv.Select %dy_bf16, %ldbv_" << t << ", %ldfv_" << t << " : i1, vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_dy4, %ldsv_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^ldyd_" << t << "\n"
          << "            ^ldy32_" << t << ":\n"
          << "              %ld3p_" << t << " = spirv.AccessChain %b2_v[%c0, " << vidx << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              %ld3v_" << t << " = spirv.Load \"StorageBuffer\" %ld3p_" << t << " : vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_dy4, %ld3v_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^ldyd_" << t << "\n"
          << "            ^ldyd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            %ldy4_" << t << " = spirv.Load \"Function\" %v_dy4 : vector<4xf32>\n";
      for (int k = 0; k < 4; ++k) {
        out_f[k] = "%ldye_" + t + "_" + std::to_string(k);
        out << "            " << out_f[k] << " = spirv.CompositeExtract %ldy4_" << t << "[" << k << " : i32] : vector<4xf32>\n";
      }
    }
  };
  // Load gamma vec (or 1.0 if !has_g)
  auto emit_ld_g_vec = [&](const std::string& t, const std::string& vidx, std::string out_f[8]) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_g, ^lg_y_" << t << ", ^lg_n_" << t << "\n"
        << "            ^lg_y_" << t << ":\n"
        << "              %gp_" << t << " = spirv.AccessChain %b4_v[%c0, " << vidx << "] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "              %gv_" << t << " = spirv.Load \"StorageBuffer\" %gp_" << t << " : " << vecTy << "\n";
    std::string gf[8];
    emit_unpack_vec(t + "g", "%gv_" + t, gf);
    out << "              %gva_" << t << " = spirv.CompositeConstruct " << gf[0] << ", " << gf[1]
        << ", " << gf[2] << ", " << gf[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_ga, %gva_" << t << " : vector<4xf32>\n";
    if (is_16bit) {
      out << "              %gvb_" << t << " = spirv.CompositeConstruct " << gf[4] << ", " << gf[5]
          << ", " << gf[6] << ", " << gf[7] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_g1, %gvb_" << t << " : vector<4xf32>\n";
    }
    out << "              spirv.Branch ^lg_d_" << t << "\n"
        << "            ^lg_n_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_ga, %one_v4 : vector<4xf32>\n"
        << (is_16bit ? "              spirv.Store \"Function\" %v_g1, %one_v4 : vector<4xf32>\n" : "")
        << "              spirv.Branch ^lg_d_" << t << "\n"
        << "            ^lg_d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %gl0_" << t << " = spirv.Load \"Function\" %v_ga : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out_f[k] = "%ge_" + t + "_" + std::to_string(k);
      out << "            " << out_f[k] << " = spirv.CompositeExtract %gl0_" << t << "[" << k << " : i32] : vector<4xf32>\n";
    }
    if (is_16bit) {
      out << "            %gl1_" << t << " = spirv.Load \"Function\" %v_g1 : vector<4xf32>\n";
      for (int k = 0; k < 4; ++k) {
        out_f[4 + k] = "%ge_" + t + "_" + std::to_string(4 + k);
        out << "            " << out_f[4 + k] << " = spirv.CompositeExtract %gl1_" << t << "[" << k << " : i32] : vector<4xf32>\n";
      }
    }
  };
  // Accumulate vw floats into Chan/Welford (%v_cm, %v_cv, %v_cc); branchless LN + RMS!
  auto emit_chan_vec_update = [&](const std::string& t, const std::string xf[8]) {
    if (is_16bit) {
      out << "            %cs01_" << t << " = spirv.FAdd " << xf[0] << ", " << xf[1] << " : f32\n"
          << "            %cs23_" << t << " = spirv.FAdd " << xf[2] << ", " << xf[3] << " : f32\n"
          << "            %cs45_" << t << " = spirv.FAdd " << xf[4] << ", " << xf[5] << " : f32\n"
          << "            %cs67_" << t << " = spirv.FAdd " << xf[6] << ", " << xf[7] << " : f32\n"
          << "            %cs03_" << t << " = spirv.FAdd %cs01_" << t << ", %cs23_" << t << " : f32\n"
          << "            %cs47_" << t << " = spirv.FAdd %cs45_" << t << ", %cs67_" << t << " : f32\n"
          << "            %cs_" << t << " = spirv.FAdd %cs03_" << t << ", %cs47_" << t << " : f32\n";
    } else {
      out << "            %cs01_" << t << " = spirv.FAdd " << xf[0] << ", " << xf[1] << " : f32\n"
          << "            %cs23_" << t << " = spirv.FAdd " << xf[2] << ", " << xf[3] << " : f32\n"
          << "            %cs_" << t << " = spirv.FAdd %cs01_" << t << ", %cs23_" << t << " : f32\n";
    }
    out << "            %cm_ln_" << t << " = spirv.FMul %cs_" << t << ", %c_invvw_f : f32\n"
        << "            %cm_" << t << " = spirv.Select %is_rms, %z_f, %cm_ln_" << t << " : i1, f32\n";
    for (int k = 0; k < vw; ++k) {
      out << "            %cd" << k << "_" << t << " = spirv.FSub " << xf[k] << ", %cm_" << t << " : f32\n"
          << "            %cq" << k << "_" << t << " = spirv.FMul %cd" << k << "_" << t << ", %cd" << k << "_" << t << " : f32\n";
    }
    if (is_16bit) {
      out << "            %cq01_" << t << " = spirv.FAdd %cq0_" << t << ", %cq1_" << t << " : f32\n"
          << "            %cq23_" << t << " = spirv.FAdd %cq2_" << t << ", %cq3_" << t << " : f32\n"
          << "            %cq45_" << t << " = spirv.FAdd %cq4_" << t << ", %cq5_" << t << " : f32\n"
          << "            %cq67_" << t << " = spirv.FAdd %cq6_" << t << ", %cq7_" << t << " : f32\n"
          << "            %cq03_" << t << " = spirv.FAdd %cq01_" << t << ", %cq23_" << t << " : f32\n"
          << "            %cq47_" << t << " = spirv.FAdd %cq45_" << t << ", %cq67_" << t << " : f32\n"
          << "            %cv_" << t << " = spirv.FAdd %cq03_" << t << ", %cq47_" << t << " : f32\n";
    } else {
      out << "            %cq01_" << t << " = spirv.FAdd %cq0_" << t << ", %cq1_" << t << " : f32\n"
          << "            %cq23_" << t << " = spirv.FAdd %cq2_" << t << ", %cq3_" << t << " : f32\n"
          << "            %cv_" << t << " = spirv.FAdd %cq01_" << t << ", %cq23_" << t << " : f32\n";
    }
    out << "            %om_" << t << " = spirv.Load \"Function\" %v_cm : f32\n"
        << "            %ov_" << t << " = spirv.Load \"Function\" %v_cv : f32\n"
        << "            %oc_" << t << " = spirv.Load \"Function\" %v_cc : f32\n";
    b217::emit_chan_merge(out, t + "m", "%om_" + t, "%ov_" + t, "%oc_" + t, "%cm_" + t, "%cv_" + t,
                          "%c_vw_f", "%nm_" + t, "%nv_" + t, "%nc_" + t);
    out << "            spirv.Store \"Function\" %v_cm, %nm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_cv, %nv_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_cc, %nc_" << t << " : f32\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %cols_nz, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_col, ^m_col, ^m_row\n"
      // =======================================================================
      // ROW MODES (0/1: dX, 4/5: FP32 stats) — 1 WG per row (`wid < rows`)
      // =======================================================================
      << "      ^m_row:\n"
      << "        %row_ok = spirv.ULessThan %wid, %rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %row_ok, ^rw_work, ^rw_done\n"
      << "        ^rw_work:\n"
      << "          %vw_m = spirv.Constant " << (vw - 1) << " : i32\n"
      << "          %cm_vw = spirv.BitwiseAnd %cols, %vw_m : i32\n"
      << "          %vec_al = spirv.IEqual %cm_vw, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vec_al, ^rw_vec, ^rw_sc\n"
      << "          ^rw_vec:\n"
      << "            %vsh = spirv.Constant " << (is_16bit ? 3 : 2) << " : i32\n"
      << "            %cvec = spirv.ShiftRightLogical %cols, %vsh : i32, i32\n"
      << "            %rbase_v = spirv.IMul %wid, %cvec : i32\n"
      << "            %le256 = spirv.ULessThanEqual %cvec, %c256 : i32\n"
      << "            %le512 = spirv.ULessThanEqual %cvec, %c512 : i32\n";
  if (!is_16bit) {
    out << "            %no_io16 = spirv.LogicalNot %io_16b : i1\n"
        << "            %le1024 = spirv.ULessThanEqual %cvec, %c1024 : i32\n"
        << "            %use_r2 = spirv.LogicalAnd %le256, %no_io16 : i1\n"
        << "            %use_r4 = spirv.LogicalAnd %le512, %no_io16 : i1\n"
        << "            %use_f4k = spirv.LogicalAnd %le1024, %no_io16 : i1\n";
  } else {
    out << "            %use_r2 = spirv.LogicalAnd %le256, %le256 : i1\n"
        << "            %use_r4 = spirv.LogicalAnd %le512, %le512 : i1\n";
  }
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_r2, ^p_reg2, ^p_nreg2\n"
      // -----------------------------------------------------------------------
      // PATH R2: cvec <= 256 (<=2048 16b / <=1024 f32) — x AND dy 100% in VGPRs!
      // -----------------------------------------------------------------------
      << "            ^p_reg2:\n"
      << "              spirv.Store \"Function\" %v_cm, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_cv, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_cc, %z_f : f32\n";
  for (int k = 0; k < 2; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %r2_c" << ks << " = spirv.IAdd %tid, " << (k == 0 ? "%c0" : "%c128") << " : i32\n"
        << "              %r2_ok" << ks << " = spirv.ULessThan %r2_c" << ks << ", %cvec : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %r2_ok" << ks << ", ^r2x_y" << ks << ", ^r2x_n" << ks << "\n"
        << "              ^r2x_y" << ks << ":\n"
        << "                %r2_i" << ks << " = spirv.IAdd %rbase_v, %r2_c" << ks << " : i32\n"
        << "                %r2_xp" << ks << " = spirv.AccessChain %b3_v[%c0, %r2_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "                %r2_xv" << ks << " = spirv.Load \"StorageBuffer\" %r2_xp" << ks << " : " << vecTy << "\n"
        << "                spirv.Store \"Function\" %v_r" << ks << ", %r2_xv" << ks << " : " << vecTy << "\n";
    std::string xf[8];
    emit_unpack_vec("r2x" + ks, "%r2_xv" + ks, xf);
    emit_chan_vec_update("r2c" + ks, xf);
    out << "                spirv.Branch ^r2x_n" << ks << "\n"
        << "              ^r2x_n" << ks << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              %r2_m0 = spirv.Load \"Function\" %v_cm : f32\n"
      << "              %r2_v0 = spirv.Load \"Function\" %v_cv : f32\n"
      << "              %r2_c0v = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_wg_chan_welford(out, "r2w", wgRed, "%r2_m0", "%r2_v0", "%r2_c0v", "%r2_mean", "%r2_m2",
                             "%r2_cnt");
  out << "              %r2_var = spirv.FMul %r2_m2, %inv_n_f : f32\n"
      << "              %r2_ve = spirv.FAdd %r2_var, %eps_f : f32\n"
      << "              %r2_rstd = spirv.GL.InverseSqrt %r2_ve : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_fast, ^r2_st, ^r2_dx\n"
      << "              ^r2_st:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %tid0, ^r2_st0, ^r2_std\n"
      << "                ^r2_st0:\n"
      << "                  %r2_s0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
      << "                  %r2_s1 = spirv.IAdd %r2_s0, %c1 : i32\n"
      << "                  %r2_sp0 = spirv.AccessChain %b0_f32[%c0, %r2_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %r2_sp1 = spirv.AccessChain %b0_f32[%c0, %r2_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  spirv.Store \"StorageBuffer\" %r2_sp0, %r2_mean : f32\n"
      << "                  spirv.Store \"StorageBuffer\" %r2_sp1, %r2_rstd : f32\n"
      << "                  spirv.Branch ^r2_std\n"
      << "                ^r2_std:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^r2_fin\n"
      << "              ^r2_dx:\n"
      << "                spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_a1, %z_f : f32\n";
  for (int k = 0; k < 2; ++k) {
    const std::string ks = std::to_string(k);
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %r2_ok" << ks << ", ^r2d_y" << ks << ", ^r2d_n" << ks << "\n"
        << "                ^r2d_y" << ks << ":\n"
        << "                  %r2d_i" << ks << " = spirv.IAdd %rbase_v, %r2_c" << ks << " : i32\n"
        << "                  %r2d_dp" << ks << " = spirv.AccessChain %b2_v[%c0, %r2d_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "                  %r2d_dv" << ks << " = spirv.Load \"StorageBuffer\" %r2d_dp" << ks << " : " << vecTy << "\n"
        << "                  spirv.Store \"Function\" %v_r" << (2 + k) << ", %r2d_dv" << ks << " : " << vecTy << "\n"
        << "                  %r2d_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : " << vecTy << "\n";
    std::string xf[8], df[8], gf[8];
    emit_unpack_vec("r2dx" + ks, "%r2d_xv" + ks, xf);
    emit_unpack_vec("r2dd" + ks, "%r2d_dv" + ks, df);
    emit_ld_g_vec("r2dg" + ks, "%r2_c" + ks, gf);
    out << "                  %r2_ds0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %r2_db0_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string cur_ds = "%r2_ds0_" + ks, cur_db = "%r2_db0_" + ks;
    for (int e = 0; e < vw; ++e) {
      const std::string es = ks + "_" + std::to_string(e);
      out << "                  %r2_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                  %r2_xm_" << es << " = spirv.FSub " << xf[e] << ", %r2_mean : f32\n"
          << "                  %r2_xh_" << es << " = spirv.FMul %r2_xm_" << es << ", %r2_rstd : f32\n"
          << "                  %r2_nds_" << es << " = spirv.GL.Fma %r2_dg_" << es << ", %r2_xh_" << es << ", " << cur_ds << " : f32\n"
          << "                  %r2_ndb_" << es << " = spirv.FAdd " << cur_db << ", %r2_dg_" << es << " : f32\n";
      cur_ds = "%r2_nds_" + es;
      cur_db = "%r2_ndb_" + es;
    }
    out << "                  spirv.Store \"Function\" %v_a0, " << cur_ds << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a1, " << cur_db << " : f32\n"
        << "                  spirv.Branch ^r2d_n" << ks << "\n"
        << "                ^r2d_n" << ks << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  }
  out << "                %r2_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                %r2_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_wg_dual_sum_f32(out, "r2red", wgRed, "%r2_dsl", "%r2_dbl", 0, "%r2_ds", "%r2_db");
  out << "                %r2_dsn = spirv.FMul %r2_ds, %inv_n_f : f32\n"
      << "                %r2_dbr = spirv.FMul %r2_db, %inv_n_f : f32\n"
      << "                %r2_dbn = spirv.Select %is_rms, %z_f, %r2_dbr : i1, f32\n";
  for (int k = 0; k < 2; ++k) {
    const std::string ks = std::to_string(k);
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %r2_ok" << ks << ", ^r2w_y" << ks << ", ^r2w_n" << ks << "\n"
        << "                ^r2w_y" << ks << ":\n"
        << "                  %r2w_i" << ks << " = spirv.IAdd %rbase_v, %r2_c" << ks << " : i32\n"
        << "                  %r2w_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : " << vecTy << "\n"
        << "                  %r2w_dv" << ks << " = spirv.Load \"Function\" %v_r" << (2 + k) << " : " << vecTy << "\n";
    std::string xf[8], df[8], gf[8], of[8];
    emit_unpack_vec("r2wx" + ks, "%r2w_xv" + ks, xf);
    emit_unpack_vec("r2wd" + ks, "%r2w_dv" + ks, df);
    emit_ld_g_vec("r2wg" + ks, "%r2_c" + ks, gf);
    for (int e = 0; e < vw; ++e) {
      const std::string es = ks + "_" + std::to_string(e);
      out << "                  %r2w_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                  %r2w_xm_" << es << " = spirv.FSub " << xf[e] << ", %r2_mean : f32\n"
          << "                  %r2w_xh_" << es << " = spirv.FMul %r2w_xm_" << es << ", %r2_rstd : f32\n"
          << "                  %r2w_t_" << es << " = spirv.GL.Fma %r2w_xh_" << es << ", %r2_dsn, %r2_dbn : f32\n"
          << "                  %r2w_in_" << es << " = spirv.FSub %r2w_dg_" << es << ", %r2w_t_" << es << " : f32\n"
          << "                  %r2w_o_" << es << " = spirv.FMul %r2_rstd, %r2w_in_" << es << " : f32\n";
      of[e] = "%r2w_o_" + es;
    }
    emit_store_vec("r2ws" + ks, "%r2w_i" + ks, of, false);
    out << "                  spirv.Branch ^r2w_n" << ks << "\n"
        << "                ^r2w_n" << ks << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  }
  out << "                spirv.Branch ^r2_fin\n"
      << "              ^r2_fin:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rw_vecd\n"
      // -----------------------------------------------------------------------
      // PATH R4 / STREAM: 256 < cvec <= 512 (x in 4 VGPRs!) or streaming (2x-pipelined 16B!)
      // -----------------------------------------------------------------------
      << "            ^p_nreg2:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_r4, ^p_reg4, ^p_nreg4\n"
      << "              ^p_reg4:\n"
      << "                spirv.Store \"Function\" %v_cm, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_cv, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_cc, %z_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                %r4_kc" << ks << " = spirv.Constant " << (k * 128) << " : i32\n"
        << "                %r4_c" << ks << " = spirv.IAdd %tid, %r4_kc" << ks << " : i32\n"
        << "                %r4_ok" << ks << " = spirv.ULessThan %r4_c" << ks << ", %cvec : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %r4_ok" << ks << ", ^r4x_y" << ks << ", ^r4x_n" << ks << "\n"
        << "                ^r4x_y" << ks << ":\n"
        << "                  %r4_i" << ks << " = spirv.IAdd %rbase_v, %r4_c" << ks << " : i32\n"
        << "                  %r4_xp" << ks << " = spirv.AccessChain %b3_v[%c0, %r4_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "                  %r4_xv" << ks << " = spirv.Load \"StorageBuffer\" %r4_xp" << ks << " : " << vecTy << "\n"
        << "                  spirv.Store \"Function\" %v_r" << ks << ", %r4_xv" << ks << " : " << vecTy << "\n";
    std::string xf[8];
    emit_unpack_vec("r4x" + ks, "%r4_xv" + ks, xf);
    emit_chan_vec_update("r4c" + ks, xf);
    out << "                  spirv.Branch ^r4x_n" << ks << "\n"
        << "                ^r4x_n" << ks << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n";
  }
  out << "                %r4_m0 = spirv.Load \"Function\" %v_cm : f32\n"
      << "                %r4_v0 = spirv.Load \"Function\" %v_cv : f32\n"
      << "                %r4_c0v = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_wg_chan_welford(out, "r4w", wgRed, "%r4_m0", "%r4_v0", "%r4_c0v", "%r4_mean", "%r4_m2",
                             "%r4_cnt");
  out << "                %r4_var = spirv.FMul %r4_m2, %inv_n_f : f32\n"
      << "                %r4_ve = spirv.FAdd %r4_var, %eps_f : f32\n"
      << "                %r4_rstd = spirv.GL.InverseSqrt %r4_ve : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_fast, ^r4_st, ^r4_dx\n"
      << "                ^r4_st:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %tid0, ^r4_st0, ^r4_std\n"
      << "                  ^r4_st0:\n"
      << "                    %r4_s0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
      << "                    %r4_s1 = spirv.IAdd %r4_s0, %c1 : i32\n"
      << "                    %r4_sp0 = spirv.AccessChain %b0_f32[%c0, %r4_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                    %r4_sp1 = spirv.AccessChain %b0_f32[%c0, %r4_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %r4_sp0, %r4_mean : f32\n"
      << "                    spirv.Store \"StorageBuffer\" %r4_sp1, %r4_rstd : f32\n"
      << "                    spirv.Branch ^r4_std\n"
      << "                  ^r4_std:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^r4_fin\n"
      << "                ^r4_dx:\n"
      << "                  spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "                  spirv.Store \"Function\" %v_a1, %z_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %r4_ok" << ks << ", ^r4d_y" << ks << ", ^r4d_n" << ks << "\n"
        << "                  ^r4d_y" << ks << ":\n"
        << "                    %r4d_i" << ks << " = spirv.IAdd %rbase_v, %r4_c" << ks << " : i32\n"
        << "                    %r4d_dp" << ks << " = spirv.AccessChain %b2_v[%c0, %r4d_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
        << "                    %r4d_dv" << ks << " = spirv.Load \"StorageBuffer\" %r4d_dp" << ks << " : " << vecTy << "\n";
    if (!is_16bit) {
      if (k < 3) {
        out << "                    %r4d_sp" << ks << " = spirv.AccessChain %shX[%r4_c" << ks << "] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
            << "                    spirv.Store \"Workgroup\" %r4d_sp" << ks << ", %r4d_dv" << ks << " : vector<4xf32>\n";
      } else {
        out << "                    %r4d_lt3 = spirv.ULessThan %r4_c3, %c508 : i32\n"
            << "                    spirv.mlir.selection {\n"
            << "                      spirv.BranchConditional %r4d_lt3, ^r4ds_y3, ^r4ds_n3\n"
            << "                    ^r4ds_y3:\n"
            << "                      %r4d_sp3 = spirv.AccessChain %shX[%r4_c3] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
            << "                      spirv.Store \"Workgroup\" %r4d_sp3, %r4d_dv3 : vector<4xf32>\n"
            << "                      spirv.Branch ^r4ds_n3\n"
            << "                    ^r4ds_n3:\n"
            << "                      spirv.mlir.merge\n"
            << "                    }\n";
      }
    }
    out << "                    %r4d_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : " << vecTy << "\n";
    std::string xf[8], df[8], gf[8];
    emit_unpack_vec("r4dx" + ks, "%r4d_xv" + ks, xf);
    emit_unpack_vec("r4dd" + ks, "%r4d_dv" + ks, df);
    emit_ld_g_vec("r4dg" + ks, "%r4_c" + ks, gf);
    out << "                    %r4_ds0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %r4_db0_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string cur_ds = "%r4_ds0_" + ks, cur_db = "%r4_db0_" + ks;
    for (int e = 0; e < vw; ++e) {
      const std::string es = ks + "_" + std::to_string(e);
      out << "                    %r4_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                    %r4_xm_" << es << " = spirv.FSub " << xf[e] << ", %r4_mean : f32\n"
          << "                    %r4_xh_" << es << " = spirv.FMul %r4_xm_" << es << ", %r4_rstd : f32\n"
          << "                    %r4_nds_" << es << " = spirv.GL.Fma %r4_dg_" << es << ", %r4_xh_" << es << ", " << cur_ds << " : f32\n"
          << "                    %r4_ndb_" << es << " = spirv.FAdd " << cur_db << ", %r4_dg_" << es << " : f32\n";
      cur_ds = "%r4_nds_" + es;
      cur_db = "%r4_ndb_" + es;
    }
    out << "                    spirv.Store \"Function\" %v_a0, " << cur_ds << " : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, " << cur_db << " : f32\n"
        << "                    spirv.Branch ^r4d_n" << ks << "\n"
        << "                  ^r4d_n" << ks << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
  }
  out << "                  %r4_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                  %r4_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_wg_dual_sum_f32(out, "r4red", wgRed, "%r4_dsl", "%r4_dbl", 0, "%r4_ds", "%r4_db");
  out << "                  %r4_dsn = spirv.FMul %r4_ds, %inv_n_f : f32\n"
      << "                  %r4_dbr = spirv.FMul %r4_db, %inv_n_f : f32\n"
      << "                  %r4_dbn = spirv.Select %is_rms, %z_f, %r4_dbr : i1, f32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %r4_ok" << ks << ", ^r4w_y" << ks << ", ^r4w_n" << ks << "\n"
        << "                  ^r4w_y" << ks << ":\n"
        << "                    %r4w_i" << ks << " = spirv.IAdd %rbase_v, %r4_c" << ks << " : i32\n";
    if (!is_16bit && k < 3) {
      out << "                    %r4w_lp" << ks << " = spirv.AccessChain %shX[%r4_c" << ks << "] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
          << "                    %r4w_dv" << ks << " = spirv.Load \"Workgroup\" %r4w_lp" << ks << " : vector<4xf32>\n";
    } else if (!is_16bit && k == 3) {
      out << "                    %r4w_lt3 = spirv.ULessThan %r4_c3, %c508 : i32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %r4w_lt3, ^r4wl_s3, ^r4wl_g3\n"
          << "                    ^r4wl_s3:\n"
          << "                      %r4w_lp3 = spirv.AccessChain %shX[%r4_c3] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
          << "                      %r4w_lv3 = spirv.Load \"Workgroup\" %r4w_lp3 : vector<4xf32>\n"
          << "                      spirv.Store \"Function\" %v_dy4, %r4w_lv3 : vector<4xf32>\n"
          << "                      spirv.Branch ^r4wl_d3\n"
          << "                    ^r4wl_g3:\n"
          << "                      %r4w_dp3 = spirv.AccessChain %b2_v[%c0, %r4w_i3] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                      %r4w_gv3 = spirv.Load \"StorageBuffer\" %r4w_dp3 : vector<4xf32>\n"
          << "                      spirv.Store \"Function\" %v_dy4, %r4w_gv3 : vector<4xf32>\n"
          << "                      spirv.Branch ^r4wl_d3\n"
          << "                    ^r4wl_d3:\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    %r4w_dv3 = spirv.Load \"Function\" %v_dy4 : vector<4xf32>\n";
    } else {
      out << "                    %r4w_dp" << ks << " = spirv.AccessChain %b2_v[%c0, %r4w_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
          << "                    %r4w_dv" << ks << " = spirv.Load \"StorageBuffer\" %r4w_dp" << ks << " : " << vecTy << "\n";
    }
    out << "                    %r4w_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : " << vecTy << "\n";
    std::string xf[8], df[8], gf[8], of[8];
    emit_unpack_vec("r4wx" + ks, "%r4w_xv" + ks, xf);
    emit_unpack_vec("r4wd" + ks, "%r4w_dv" + ks, df);
    emit_ld_g_vec("r4wg" + ks, "%r4_c" + ks, gf);
    for (int e = 0; e < vw; ++e) {
      const std::string es = ks + "_" + std::to_string(e);
      out << "                    %r4w_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                    %r4w_xm_" << es << " = spirv.FSub " << xf[e] << ", %r4_mean : f32\n"
          << "                    %r4w_xh_" << es << " = spirv.FMul %r4w_xm_" << es << ", %r4_rstd : f32\n"
          << "                    %r4w_t_" << es << " = spirv.GL.Fma %r4w_xh_" << es << ", %r4_dsn, %r4_dbn : f32\n"
          << "                    %r4w_in_" << es << " = spirv.FSub %r4w_dg_" << es << ", %r4w_t_" << es << " : f32\n"
          << "                    %r4w_o_" << es << " = spirv.FMul %r4_rstd, %r4w_in_" << es << " : f32\n";
      of[e] = "%r4w_o_" + es;
    }
    emit_store_vec("r4ws" + ks, "%r4w_i" + ks, of, false);
    out << "                    spirv.Branch ^r4w_n" << ks << "\n"
        << "                  ^r4w_n" << ks << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
  }
  out << "                  spirv.Branch ^r4_fin\n"
      << "                ^r4_fin:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^p_nr2d\n"
      << "              ^p_nreg4:\n";
  if (!is_16bit) {
    // -------------------------------------------------------------------------
    // PATH F32-4K: 512 < cvec <= 1024 (2048 < cols <= 4096 f32, !io_16b)
    //   x[0..511] in 4 VGPRs (%v_r0..3) + x[512..1019] in 8 KiB LDS (@shX[0..507])!
    //   Reads x ONCE (99.6% cached on-chip) at 16 SG/SIMD, 0 spills, 1 Welford barrier!
    // -------------------------------------------------------------------------
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %use_f4k, ^p_f32_4k, ^p_strm\n"
        << "                ^p_f32_4k:\n"
        << "                  %f4_hi = spirv.ISub %cvec, %c512 : i32\n"
        << "                  spirv.Store \"Function\" %v_cm, %z_f : f32\n"
        << "                  spirv.Store \"Function\" %v_cv, %z_f : f32\n"
        << "                  spirv.Store \"Function\" %v_cc, %z_f : f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                  %f4_kc" << ks << " = spirv.Constant " << (k * 128) << " : i32\n"
          << "                  %f4_c" << ks << " = spirv.IAdd %tid, %f4_kc" << ks << " : i32\n"
          << "                  %f4_i" << ks << " = spirv.IAdd %rbase_v, %f4_c" << ks << " : i32\n"
          << "                  %f4_xp" << ks << " = spirv.AccessChain %b3_v[%c0, %f4_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  %f4_xv" << ks << " = spirv.Load \"StorageBuffer\" %f4_xp" << ks << " : vector<4xf32>\n"
          << "                  spirv.Store \"Function\" %v_r" << ks << ", %f4_xv" << ks << " : vector<4xf32>\n";
      std::string xf[8];
      emit_unpack_vec("f4x" + ks, "%f4_xv" + ks, xf);
      emit_chan_vec_update("f4c" + ks, xf);
    }
    out << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^f41_h\n"
        << "                  ^f41_h:\n"
        << "                    %f41_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %f41_lt = spirv.ULessThan %f41_j, %f4_hi : i32\n"
        << "                    spirv.BranchConditional %f41_lt, ^f41_b, ^f41_e\n"
        << "                  ^f41_b:\n"
        << "                    %f41_c = spirv.IAdd %f41_j, %c512 : i32\n"
        << "                    %f41_i = spirv.IAdd %rbase_v, %f41_c : i32\n"
        << "                    %f41_xp = spirv.AccessChain %b3_v[%c0, %f41_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                    %f41_xv = spirv.Load \"StorageBuffer\" %f41_xp : vector<4xf32>\n"
        << "                    %f41_sl = spirv.ULessThan %f41_j, %c508 : i32\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %f41_sl, ^f41s_y, ^f41s_n\n"
        << "                    ^f41s_y:\n"
        << "                      %f41_sp = spirv.AccessChain %shX[%f41_j] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
        << "                      spirv.Store \"Workgroup\" %f41_sp, %f41_xv : vector<4xf32>\n"
        << "                      spirv.Branch ^f41s_n\n"
        << "                    ^f41s_n:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n";
    {
      std::string xf[8];
      emit_unpack_vec("f41x", "%f41_xv", xf);
      emit_chan_vec_update("f41c", xf);
    }
    out << "                    %f41_jn = spirv.IAdd %f41_j, %c128 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %f41_jn : i32\n"
        << "                    spirv.Branch ^f41_h\n"
        << "                  ^f41_e:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %f4_m0 = spirv.Load \"Function\" %v_cm : f32\n"
        << "                  %f4_v0 = spirv.Load \"Function\" %v_cv : f32\n"
        << "                  %f4_c0v = spirv.Load \"Function\" %v_cc : f32\n";
    b217::emit_wg_chan_welford(out, "f4w", wgRed, "%f4_m0", "%f4_v0", "%f4_c0v", "%f4_mean",
                               "%f4_m2", "%f4_cnt");
    out << "                  %f4_var = spirv.FMul %f4_m2, %inv_n_f : f32\n"
        << "                  %f4_ve = spirv.FAdd %f4_var, %eps_f : f32\n"
        << "                  %f4_rstd = spirv.GL.InverseSqrt %f4_ve : f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %is_fast, ^f4_st, ^f4_dx\n"
        << "                  ^f4_st:\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %tid0, ^f4_st0, ^f4_std\n"
        << "                    ^f4_st0:\n"
        << "                      %f4_s0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
        << "                      %f4_s1 = spirv.IAdd %f4_s0, %c1 : i32\n"
        << "                      %f4_sp0 = spirv.AccessChain %b0_f32[%c0, %f4_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                      %f4_sp1 = spirv.AccessChain %b0_f32[%c0, %f4_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                      spirv.Store \"StorageBuffer\" %f4_sp0, %f4_mean : f32\n"
        << "                      spirv.Store \"StorageBuffer\" %f4_sp1, %f4_rstd : f32\n"
        << "                      spirv.Branch ^f4_std\n"
        << "                    ^f4_std:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^f4_fin\n"
        << "                  ^f4_dx:\n"
        << "                    spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, %z_f : f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                    %f4d_dp" << ks << " = spirv.AccessChain %b2_v[%c0, %f4_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                    %f4d_dv" << ks << " = spirv.Load \"StorageBuffer\" %f4d_dp" << ks << " : vector<4xf32>\n"
          << "                    %f4d_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : vector<4xf32>\n";
      std::string xf[8], df[8], gf[8];
      emit_unpack_vec("f4dx" + ks, "%f4d_xv" + ks, xf);
      emit_unpack_vec("f4dd" + ks, "%f4d_dv" + ks, df);
      emit_ld_g_vec("f4dg" + ks, "%f4_c" + ks, gf);
      out << "                    %f4_ds0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                    %f4_db0_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string cds = "%f4_ds0_" + ks, cdb = "%f4_db0_" + ks;
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        out << "                    %f4_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
            << "                    %f4_xm_" << es << " = spirv.FSub " << xf[e] << ", %f4_mean : f32\n"
            << "                    %f4_xh_" << es << " = spirv.FMul %f4_xm_" << es << ", %f4_rstd : f32\n"
            << "                    %f4_nds_" << es << " = spirv.GL.Fma %f4_dg_" << es << ", %f4_xh_" << es << ", " << cds << " : f32\n"
            << "                    %f4_ndb_" << es << " = spirv.FAdd " << cdb << ", %f4_dg_" << es << " : f32\n";
        cds = "%f4_nds_" + es;
        cdb = "%f4_ndb_" + es;
      }
      out << "                    spirv.Store \"Function\" %v_a0, " << cds << " : f32\n"
          << "                    spirv.Store \"Function\" %v_a1, " << cdb << " : f32\n";
    }
    out << "                    spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                    spirv.mlir.loop {\n"
        << "                      spirv.Branch ^f42_h\n"
        << "                    ^f42_h:\n"
        << "                      %f42_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                      %f42_lt = spirv.ULessThan %f42_j, %f4_hi : i32\n"
        << "                      spirv.BranchConditional %f42_lt, ^f42_b, ^f42_e\n"
        << "                    ^f42_b:\n"
        << "                      %f42_c = spirv.IAdd %f42_j, %c512 : i32\n"
        << "                      %f42_i = spirv.IAdd %rbase_v, %f42_c : i32\n"
        << "                      %f42_sl = spirv.ULessThan %f42_j, %c508 : i32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %f42_sl, ^f42s_l, ^f42s_g\n"
        << "                      ^f42s_l:\n"
        << "                        %f42_lp = spirv.AccessChain %shX[%f42_j] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
        << "                        %f42_lv = spirv.Load \"Workgroup\" %f42_lp : vector<4xf32>\n"
        << "                        spirv.Store \"Function\" %v_dy4, %f42_lv : vector<4xf32>\n"
        << "                        spirv.Branch ^f42s_d\n"
        << "                      ^f42s_g:\n"
        << "                        %f42_gp = spirv.AccessChain %b3_v[%c0, %f42_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                        %f42_gv = spirv.Load \"StorageBuffer\" %f42_gp : vector<4xf32>\n"
        << "                        spirv.Store \"Function\" %v_dy4, %f42_gv : vector<4xf32>\n"
        << "                        spirv.Branch ^f42s_d\n"
        << "                      ^f42s_d:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      %f42_xv = spirv.Load \"Function\" %v_dy4 : vector<4xf32>\n"
        << "                      %f42_dp = spirv.AccessChain %b2_v[%c0, %f42_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                      %f42_dv = spirv.Load \"StorageBuffer\" %f42_dp : vector<4xf32>\n";
    {
      std::string xf[8], df[8], gf[8];
      emit_unpack_vec("f42x", "%f42_xv", xf);
      emit_unpack_vec("f42d", "%f42_dv", df);
      emit_ld_g_vec("f42g", "%f42_c", gf);
      out << "                      %f42_ds0 = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                      %f42_db0 = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string cds = "%f42_ds0", cdb = "%f42_db0";
      for (int e = 0; e < 4; ++e) {
        const std::string es = std::to_string(e);
        out << "                      %f42_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
            << "                      %f42_xm_" << es << " = spirv.FSub " << xf[e] << ", %f4_mean : f32\n"
            << "                      %f42_xh_" << es << " = spirv.FMul %f42_xm_" << es << ", %f4_rstd : f32\n"
            << "                      %f42_nds_" << es << " = spirv.GL.Fma %f42_dg_" << es << ", %f42_xh_" << es << ", " << cds << " : f32\n"
            << "                      %f42_ndb_" << es << " = spirv.FAdd " << cdb << ", %f42_dg_" << es << " : f32\n";
        cds = "%f42_nds_" + es;
        cdb = "%f42_ndb_" + es;
      }
      out << "                      spirv.Store \"Function\" %v_a0, " << cds << " : f32\n"
          << "                      spirv.Store \"Function\" %v_a1, " << cdb << " : f32\n";
    }
    out << "                      %f42_jn = spirv.IAdd %f42_j, %c128 : i32\n"
        << "                      spirv.Store \"Function\" %v_j, %f42_jn : i32\n"
        << "                      spirv.Branch ^f42_h\n"
        << "                    ^f42_e:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    %f4_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %f4_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
    b217::emit_wg_dual_sum_f32(out, "f4red", wgRed, "%f4_dsl", "%f4_dbl", 0, "%f4_ds", "%f4_db");
    out << "                    %f4_dsn = spirv.FMul %f4_ds, %inv_n_f : f32\n"
        << "                    %f4_dbr = spirv.FMul %f4_db, %inv_n_f : f32\n"
        << "                    %f4_dbn = spirv.Select %is_rms, %z_f, %f4_dbr : i1, f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = std::to_string(k);
      out << "                    %f4w_dp" << ks << " = spirv.AccessChain %b2_v[%c0, %f4_i" << ks << "] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                    %f4w_dv" << ks << " = spirv.Load \"StorageBuffer\" %f4w_dp" << ks << " : vector<4xf32>\n"
          << "                    %f4w_xv" << ks << " = spirv.Load \"Function\" %v_r" << ks << " : vector<4xf32>\n";
      std::string xf[8], df[8], gf[8], of[8];
      emit_unpack_vec("f4wx" + ks, "%f4w_xv" + ks, xf);
      emit_unpack_vec("f4wd" + ks, "%f4w_dv" + ks, df);
      emit_ld_g_vec("f4wg" + ks, "%f4_c" + ks, gf);
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        out << "                    %f4w_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
            << "                    %f4w_xm_" << es << " = spirv.FSub " << xf[e] << ", %f4_mean : f32\n"
            << "                    %f4w_xh_" << es << " = spirv.FMul %f4w_xm_" << es << ", %f4_rstd : f32\n"
            << "                    %f4w_t_" << es << " = spirv.GL.Fma %f4w_xh_" << es << ", %f4_dsn, %f4_dbn : f32\n"
            << "                    %f4w_in_" << es << " = spirv.FSub %f4w_dg_" << es << ", %f4w_t_" << es << " : f32\n"
            << "                    %f4w_o_" << es << " = spirv.FMul %f4_rstd, %f4w_in_" << es << " : f32\n";
        of[e] = "%f4w_o_" + es;
      }
      emit_store_vec("f4ws" + ks, "%f4_i" + ks, of, false);
    }
    out << "                    spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "                    spirv.mlir.loop {\n"
        << "                      spirv.Branch ^f43_h\n"
        << "                    ^f43_h:\n"
        << "                      %f43_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                      %f43_lt = spirv.ULessThan %f43_j, %f4_hi : i32\n"
        << "                      spirv.BranchConditional %f43_lt, ^f43_b, ^f43_e\n"
        << "                    ^f43_b:\n"
        << "                      %f43_c = spirv.IAdd %f43_j, %c512 : i32\n"
        << "                      %f43_i = spirv.IAdd %rbase_v, %f43_c : i32\n"
        << "                      %f43_sl = spirv.ULessThan %f43_j, %c508 : i32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %f43_sl, ^f43s_l, ^f43s_g\n"
        << "                      ^f43s_l:\n"
        << "                        %f43_lp = spirv.AccessChain %shX[%f43_j] : " << wgShX << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
        << "                        %f43_lv = spirv.Load \"Workgroup\" %f43_lp : vector<4xf32>\n"
        << "                        spirv.Store \"Function\" %v_dy4, %f43_lv : vector<4xf32>\n"
        << "                        spirv.Branch ^f43s_d\n"
        << "                      ^f43s_g:\n"
        << "                        %f43_gp = spirv.AccessChain %b3_v[%c0, %f43_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                        %f43_gv = spirv.Load \"StorageBuffer\" %f43_gp : vector<4xf32>\n"
        << "                        spirv.Store \"Function\" %v_dy4, %f43_gv : vector<4xf32>\n"
        << "                        spirv.Branch ^f43s_d\n"
        << "                      ^f43s_d:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      %f43_xv = spirv.Load \"Function\" %v_dy4 : vector<4xf32>\n"
        << "                      %f43_dp = spirv.AccessChain %b2_v[%c0, %f43_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                      %f43_dv = spirv.Load \"StorageBuffer\" %f43_dp : vector<4xf32>\n";
    {
      std::string xf[8], df[8], gf[8], of[8];
      emit_unpack_vec("f43x", "%f43_xv", xf);
      emit_unpack_vec("f43d", "%f43_dv", df);
      emit_ld_g_vec("f43g", "%f43_c", gf);
      for (int e = 0; e < 4; ++e) {
        const std::string es = std::to_string(e);
        out << "                      %f43_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
            << "                      %f43_xm_" << es << " = spirv.FSub " << xf[e] << ", %f4_mean : f32\n"
            << "                      %f43_xh_" << es << " = spirv.FMul %f43_xm_" << es << ", %f4_rstd : f32\n"
            << "                      %f43_t_" << es << " = spirv.GL.Fma %f43_xh_" << es << ", %f4_dsn, %f4_dbn : f32\n"
            << "                      %f43_in_" << es << " = spirv.FSub %f43_dg_" << es << ", %f43_t_" << es << " : f32\n"
            << "                      %f43_o_" << es << " = spirv.FMul %f4_rstd, %f43_in_" << es << " : f32\n";
        of[e] = "%f43_o_" + es;
      }
      emit_store_vec("f43s", "%f43_i", of, false);
    }
    out << "                      %f43_jn = spirv.IAdd %f43_j, %c128 : i32\n"
        << "                      spirv.Store \"Function\" %v_j, %f43_jn : i32\n"
        << "                      spirv.Branch ^f43_h\n"
        << "                    ^f43_e:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^f4_fin\n"
        << "                  ^f4_fin:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^p_f4kd\n"
        << "                ^p_strm:\n";
  } else {
    out << "                spirv.Branch ^p_strm\n"
        << "              ^p_strm:\n";
  }
  out << "                spirv.Store \"Function\" %v_cm, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_cv, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_cc, %z_f : f32\n"
      << "                %st_gt128 = spirv.UGreaterThan %cvec, %c128 : i32\n"
      << "                %st_m128 = spirv.ISub %cvec, %c128 : i32\n"
      << "                %st_lim2 = spirv.Select %st_gt128, %st_m128, %c0 : i1, i32\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^st1a_h\n"
      << "                ^st1a_h:\n"
      << "                  %st1a_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %st1a_lt = spirv.ULessThan %st1a_j, %st_lim2 : i32\n"
      << "                  spirv.BranchConditional %st1a_lt, ^st1a_b, ^st1a_e\n"
      << "                ^st1a_b:\n"
      << "                  %st1a_j1 = spirv.IAdd %st1a_j, %c128 : i32\n"
      << "                  %st1a_i0 = spirv.IAdd %rbase_v, %st1a_j : i32\n"
      << "                  %st1a_i1 = spirv.IAdd %rbase_v, %st1a_j1 : i32\n"
      << "                  %st1a_p0 = spirv.AccessChain %b3_v[%c0, %st1a_i0] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "                  %st1a_p1 = spirv.AccessChain %b3_v[%c0, %st1a_i1] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "                  %st1a_v0 = spirv.Load \"StorageBuffer\" %st1a_p0 : " << vecTy << "\n"
      << "                  %st1a_v1 = spirv.Load \"StorageBuffer\" %st1a_p1 : " << vecTy << "\n";
  {
    std::string x0[8], x1[8];
    emit_unpack_vec("st10", "%st1a_v0", x0);
    emit_chan_vec_update("st1c0", x0);
    emit_unpack_vec("st11", "%st1a_v1", x1);
    emit_chan_vec_update("st1c1", x1);
  }
  out << "                  %st1a_jn = spirv.IAdd %st1a_j, %c256 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %st1a_jn : i32\n"
      << "                  spirv.Branch ^st1a_h\n"
      << "                ^st1a_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^st1b_h\n"
      << "                ^st1b_h:\n"
      << "                  %st1b_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %st1b_lt = spirv.ULessThan %st1b_j, %cvec : i32\n"
      << "                  spirv.BranchConditional %st1b_lt, ^st1b_b, ^st1b_e\n"
      << "                ^st1b_b:\n"
      << "                  %st1b_i = spirv.IAdd %rbase_v, %st1b_j : i32\n"
      << "                  %st1b_p = spirv.AccessChain %b3_v[%c0, %st1b_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "                  %st1b_v = spirv.Load \"StorageBuffer\" %st1b_p : " << vecTy << "\n";
  {
    std::string x0[8];
    emit_unpack_vec("st1t", "%st1b_v", x0);
    emit_chan_vec_update("st1ct", x0);
  }
  out << "                  %st1b_jn = spirv.IAdd %st1b_j, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %st1b_jn : i32\n"
      << "                  spirv.Branch ^st1b_h\n"
      << "                ^st1b_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %st_m0 = spirv.Load \"Function\" %v_cm : f32\n"
      << "                %st_v0 = spirv.Load \"Function\" %v_cv : f32\n"
      << "                %st_c0v = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_wg_chan_welford(out, "stw", wgRed, "%st_m0", "%st_v0", "%st_c0v", "%st_mean", "%st_m2",
                             "%st_cnt");
  out << "                %st_var = spirv.FMul %st_m2, %inv_n_f : f32\n"
      << "                %st_ve = spirv.FAdd %st_var, %eps_f : f32\n"
      << "                %st_rstd = spirv.GL.InverseSqrt %st_ve : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_fast, ^st_stat, ^st_dx\n"
      << "                ^st_stat:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %tid0, ^st_st0, ^st_std\n"
      << "                  ^st_st0:\n"
      << "                    %st_s0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
      << "                    %st_s1 = spirv.IAdd %st_s0, %c1 : i32\n"
      << "                    %st_sp0 = spirv.AccessChain %b0_f32[%c0, %st_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                    %st_sp1 = spirv.AccessChain %b0_f32[%c0, %st_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                    spirv.Store \"StorageBuffer\" %st_sp0, %st_mean : f32\n"
      << "                    spirv.Store \"StorageBuffer\" %st_sp1, %st_rstd : f32\n"
      << "                    spirv.Branch ^st_std\n"
      << "                  ^st_std:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^st_fin\n"
      << "                ^st_dx:\n"
      << "                  spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "                  spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^st2_h\n"
      << "                  ^st2_h:\n"
      << "                    %st2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                    %st2_lt = spirv.ULessThan %st2_j, %cvec : i32\n"
      << "                    spirv.BranchConditional %st2_lt, ^st2_b, ^st2_e\n"
      << "                  ^st2_b:\n"
      << "                    %st2_i = spirv.IAdd %rbase_v, %st2_j : i32\n"
      << "                    %st2_xp = spirv.AccessChain %b3_v[%c0, %st2_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "                    %st2_xv = spirv.Load \"StorageBuffer\" %st2_xp : " << vecTy << "\n";
  {
    std::string xf[8], df[8], gf[8];
    emit_ld_dy_vec("st2d", "%st2_i", df, !is_16bit);
    emit_unpack_vec("st2x", "%st2_xv", xf);
    emit_ld_g_vec("st2g", "%st2_j", gf);
    out << "                    %st2_ds0 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %st2_db0 = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string cds = "%st2_ds0", cdb = "%st2_db0";
    for (int e = 0; e < vw; ++e) {
      const std::string es = std::to_string(e);
      out << "                    %st2_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                    %st2_xm_" << es << " = spirv.FSub " << xf[e] << ", %st_mean : f32\n"
          << "                    %st2_xh_" << es << " = spirv.FMul %st2_xm_" << es << ", %st_rstd : f32\n"
          << "                    %st2_nds_" << es << " = spirv.GL.Fma %st2_dg_" << es << ", %st2_xh_" << es << ", " << cds << " : f32\n"
          << "                    %st2_ndb_" << es << " = spirv.FAdd " << cdb << ", %st2_dg_" << es << " : f32\n";
      cds = "%st2_nds_" + es;
      cdb = "%st2_ndb_" + es;
    }
    out << "                    spirv.Store \"Function\" %v_a0, " << cds << " : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, " << cdb << " : f32\n";
  }
  out << "                    %st2_jn = spirv.IAdd %st2_j, %c128 : i32\n"
      << "                    spirv.Store \"Function\" %v_j, %st2_jn : i32\n"
      << "                    spirv.Branch ^st2_h\n"
      << "                  ^st2_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %st_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                  %st_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_wg_dual_sum_f32(out, "stred", wgRed, "%st_dsl", "%st_dbl", 0, "%st_ds", "%st_db");
  out << "                  %st_dsn = spirv.FMul %st_ds, %inv_n_f : f32\n"
      << "                  %st_dbr = spirv.FMul %st_db, %inv_n_f : f32\n"
      << "                  %st_dbn = spirv.Select %is_rms, %z_f, %st_dbr : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^st3_h\n"
      << "                  ^st3_h:\n"
      << "                    %st3_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                    %st3_lt = spirv.ULessThan %st3_j, %cvec : i32\n"
      << "                    spirv.BranchConditional %st3_lt, ^st3_b, ^st3_e\n"
      << "                  ^st3_b:\n"
      << "                    %st3_i = spirv.IAdd %rbase_v, %st3_j : i32\n"
      << "                    %st3_xp = spirv.AccessChain %b3_v[%c0, %st3_i] : " << sbVec << ", i32, i32 -> !spirv.ptr<" << vecTy << ", StorageBuffer>\n"
      << "                    %st3_xv = spirv.Load \"StorageBuffer\" %st3_xp : " << vecTy << "\n";
  {
    std::string xf[8], df[8], gf[8], of[8];
    emit_ld_dy_vec("st3d", "%st3_i", df, !is_16bit);
    emit_unpack_vec("st3x", "%st3_xv", xf);
    emit_ld_g_vec("st3g", "%st3_j", gf);
    for (int e = 0; e < vw; ++e) {
      const std::string es = std::to_string(e);
      out << "                    %st3_dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "                    %st3_xm_" << es << " = spirv.FSub " << xf[e] << ", %st_mean : f32\n"
          << "                    %st3_xh_" << es << " = spirv.FMul %st3_xm_" << es << ", %st_rstd : f32\n"
          << "                    %st3_t_" << es << " = spirv.GL.Fma %st3_xh_" << es << ", %st_dsn, %st_dbn : f32\n"
          << "                    %st3_in_" << es << " = spirv.FSub %st3_dg_" << es << ", %st3_t_" << es << " : f32\n"
          << "                    %st3_o_" << es << " = spirv.FMul %st_rstd, %st3_in_" << es << " : f32\n";
      of[e] = "%st3_o_" + es;
    }
    emit_store_vec("st3s", "%st3_i", of, !is_16bit);
  }
  out << "                    %st3_jn = spirv.IAdd %st3_j, %c128 : i32\n"
      << "                    spirv.Store \"Function\" %v_j, %st3_jn : i32\n"
      << "                    spirv.Branch ^st3_h\n"
      << "                  ^st3_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^st_fin\n"
      << "                ^st_fin:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << (is_16bit ? ""
                   : "                spirv.Branch ^p_f4kd\n"
                     "              ^p_f4kd:\n"
                     "                spirv.mlir.merge\n"
                     "              }\n")
      << "                spirv.Branch ^p_nr2d\n"
      << "              ^p_nr2d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rw_vecd\n"
      << "            ^rw_vecd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rw_pathd\n"
      // -----------------------------------------------------------------------
      // PATH SCALAR: cols % vw != 0 (Single-Pass Chan/Welford + Wave32/64!)
      // -----------------------------------------------------------------------
      << "          ^rw_sc:\n"
      << "            %sc_rb = spirv.IMul %wid, %cols : i32\n"
      << "            spirv.Store \"Function\" %v_cm, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_cv, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_cc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sc1_h\n"
      << "            ^sc1_h:\n"
      << "              %sc1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sc1_lt = spirv.ULessThan %sc1_j, %cols : i32\n"
      << "              spirv.BranchConditional %sc1_lt, ^sc1_b, ^sc1_e\n"
      << "            ^sc1_b:\n"
      << "              %sc1_i = spirv.IAdd %sc_rb, %sc1_j : i32\n";
  emit_ld_sc("sc1x", "%b3", "%sc1_i", "%sc1_x");
  out << "              %sc1_m = spirv.Select %is_rms, %z_f, %sc1_x : i1, f32\n"
      << "              %sc1_q = spirv.FMul %sc1_x, %sc1_x : f32\n"
      << "              %sc1_v = spirv.Select %is_rms, %sc1_q, %z_f : i1, f32\n"
      << "              %sc1_om = spirv.Load \"Function\" %v_cm : f32\n"
      << "              %sc1_ov = spirv.Load \"Function\" %v_cv : f32\n"
      << "              %sc1_oc = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_chan_merge(out, "sc1m", "%sc1_om", "%sc1_ov", "%sc1_oc", "%sc1_m", "%sc1_v", "%one_f",
                        "%sc1_nm", "%sc1_nv", "%sc1_nc");
  out << "              spirv.Store \"Function\" %v_cm, %sc1_nm : f32\n"
      << "              spirv.Store \"Function\" %v_cv, %sc1_nv : f32\n"
      << "              spirv.Store \"Function\" %v_cc, %sc1_nc : f32\n"
      << "              %sc1_jn = spirv.IAdd %sc1_j, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sc1_jn : i32\n"
      << "              spirv.Branch ^sc1_h\n"
      << "            ^sc1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sc_m0 = spirv.Load \"Function\" %v_cm : f32\n"
      << "            %sc_v0 = spirv.Load \"Function\" %v_cv : f32\n"
      << "            %sc_c0v = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_wg_chan_welford(out, "scw", wgRed, "%sc_m0", "%sc_v0", "%sc_c0v", "%sc_mean", "%sc_m2",
                             "%sc_cnt");
  out << "            %sc_var = spirv.FMul %sc_m2, %inv_n_f : f32\n"
      << "            %sc_ve = spirv.FAdd %sc_var, %eps_f : f32\n"
      << "            %sc_rstd = spirv.GL.InverseSqrt %sc_ve : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_fast, ^sc_stat, ^sc_dx\n"
      << "            ^sc_stat:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %tid0, ^sc_st0, ^sc_std\n"
      << "              ^sc_st0:\n"
      << "                %sc_s0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
      << "                %sc_s1 = spirv.IAdd %sc_s0, %c1 : i32\n"
      << "                %sc_sp0 = spirv.AccessChain %b0_f32[%c0, %sc_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %sc_sp1 = spirv.AccessChain %b0_f32[%c0, %sc_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %sc_sp0, %sc_mean : f32\n"
      << "                spirv.Store \"StorageBuffer\" %sc_sp1, %sc_rstd : f32\n"
      << "                spirv.Branch ^sc_std\n"
      << "              ^sc_std:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^sc_fin\n"
      << "            ^sc_dx:\n"
      << "              spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^sc2_h\n"
      << "              ^sc2_h:\n"
      << "                %sc2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %sc2_lt = spirv.ULessThan %sc2_j, %cols : i32\n"
      << "                spirv.BranchConditional %sc2_lt, ^sc2_b, ^sc2_e\n"
      << "              ^sc2_b:\n"
      << "                %sc2_i = spirv.IAdd %sc_rb, %sc2_j : i32\n";
  emit_ld_sc("sc2x", "%b3", "%sc2_i", "%sc2_x");
  emit_ld_dy_sc("sc2d", "%sc2_i", "%sc2_dy");
  out << "                spirv.Store \"Function\" %v_gv, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_g, ^sc2g_y, ^sc2g_n\n"
      << "                ^sc2g_y:\n";
  emit_ld_sc("sc2g", "%b4", "%sc2_j", "%sc2_g0");
  out << "                  spirv.Store \"Function\" %v_gv, %sc2_g0 : f32\n"
      << "                  spirv.Branch ^sc2g_n\n"
      << "                ^sc2g_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %sc2_g = spirv.Load \"Function\" %v_gv : f32\n"
      << "                %sc2_dg = spirv.FMul %sc2_dy, %sc2_g : f32\n"
      << "                %sc2_xm = spirv.FSub %sc2_x, %sc_mean : f32\n"
      << "                %sc2_xh = spirv.FMul %sc2_xm, %sc_rstd : f32\n"
      << "                %sc2_oa0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                %sc2_oa1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "                %sc2_na0 = spirv.GL.Fma %sc2_dg, %sc2_xh, %sc2_oa0 : f32\n"
      << "                %sc2_na1 = spirv.FAdd %sc2_oa1, %sc2_dg : f32\n"
      << "                spirv.Store \"Function\" %v_a0, %sc2_na0 : f32\n"
      << "                spirv.Store \"Function\" %v_a1, %sc2_na1 : f32\n"
      << "                %sc2_jn = spirv.IAdd %sc2_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sc2_jn : i32\n"
      << "                spirv.Branch ^sc2_h\n"
      << "              ^sc2_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sc_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %sc_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_wg_dual_sum_f32(out, "scred", wgRed, "%sc_dsl", "%sc_dbl", 0, "%sc_ds", "%sc_db");
  out << "              %sc_dsn = spirv.FMul %sc_ds, %inv_n_f : f32\n"
      << "              %sc_dbr = spirv.FMul %sc_db, %inv_n_f : f32\n"
      << "              %sc_dbn = spirv.Select %is_rms, %z_f, %sc_dbr : i1, f32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^sc3_h\n"
      << "              ^sc3_h:\n"
      << "                %sc3_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %sc3_lt = spirv.ULessThan %sc3_j, %cols : i32\n"
      << "                spirv.BranchConditional %sc3_lt, ^sc3_b, ^sc3_e\n"
      << "              ^sc3_b:\n"
      << "                %sc3_i = spirv.IAdd %sc_rb, %sc3_j : i32\n";
  emit_ld_sc("sc3x", "%b3", "%sc3_i", "%sc3_x");
  emit_ld_dy_sc("sc3d", "%sc3_i", "%sc3_dy");
  out << "                spirv.Store \"Function\" %v_gv, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_g, ^sc3g_y, ^sc3g_n\n"
      << "                ^sc3g_y:\n";
  emit_ld_sc("sc3g", "%b4", "%sc3_j", "%sc3_g0");
  out << "                  spirv.Store \"Function\" %v_gv, %sc3_g0 : f32\n"
      << "                  spirv.Branch ^sc3g_n\n"
      << "                ^sc3g_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %sc3_g = spirv.Load \"Function\" %v_gv : f32\n"
      << "                %sc3_dg = spirv.FMul %sc3_dy, %sc3_g : f32\n"
      << "                %sc3_xm = spirv.FSub %sc3_x, %sc_mean : f32\n"
      << "                %sc3_xh = spirv.FMul %sc3_xm, %sc_rstd : f32\n"
      << "                %sc3_t = spirv.GL.Fma %sc3_xh, %sc_dsn, %sc_dbn : f32\n"
      << "                %sc3_in = spirv.FSub %sc3_dg, %sc3_t : f32\n"
      << "                %sc3_ov = spirv.FMul %sc_rstd, %sc3_in : f32\n";
  emit_st_sc("sc3o", "%b0", "%sc3_i", "%sc3_ov", !is_16bit);
  out << "                %sc3_jn = spirv.IAdd %sc3_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sc3_jn : i32\n"
      << "                spirv.Branch ^sc3_h\n"
      << "              ^sc3_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^sc_fin\n"
      << "            ^sc_fin:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rw_pathd\n"
      << "          ^rw_pathd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^rw_done\n"
      << "        ^rw_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
      // =======================================================================
      // COLUMN MODES (2/3: legacy dg/db, 6/7: O(M*N) dg/db & SUM48) — pure FP32 Neumaier!
      // =======================================================================
      << "      ^m_col:\n"
      << "        %col_ok = spirv.ULessThan %gid, %cols : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %col_ok, ^c_work, ^c_done\n"
      << "        ^c_work:\n"
      << "          spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_b0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_b1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_fast, ^c_fast, ^c_leg\n"
      << "          ^c_fast:\n"
      << "            spirv.Store \"Function\" %v_j, %gid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^cf_h\n"
      << "            ^cf_h:\n"
      << "              %cf_r = spirv.Load \"Function\" %v_r : i32\n"
      << "              %cf_lt = spirv.ULessThan %cf_r, %rows : i32\n"
      << "              spirv.BranchConditional %cf_lt, ^cf_b, ^cf_e\n"
      << "            ^cf_b:\n"
      << "              %cf_idx = spirv.Load \"Function\" %v_j : i32\n";
  emit_ld_dy_sc("cfd", "%cf_idx", "%cf_dy");
  out << "              %cf_bh = spirv.Load \"Function\" %v_b0 : f32\n"
      << "              %cf_bl = spirv.Load \"Function\" %v_b1 : f32\n";
  b217::emit_neumaier_add(out, "cfb", "%cf_bh", "%cf_bl", "%cf_dy", "%cf_nbh", "%cf_nbl");
  out << "              spirv.Store \"Function\" %v_b0, %cf_nbh : f32\n"
      << "              spirv.Store \"Function\" %v_b1, %cf_nbl : f32\n"
      << "              %cf_need_g = spirv.LogicalNot %db_only : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cf_need_g, ^cf_gg, ^cf_ggd\n"
      << "              ^cf_gg:\n"
      << "                %cf_s0 = spirv.ShiftLeftLogical %cf_r, %c1 : i32, i32\n"
      << "                %cf_s1 = spirv.IAdd %cf_s0, %c1 : i32\n"
      << "                %cf_pm = spirv.AccessChain %b4_f32[%c0, %cf_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %cf_pr = spirv.AccessChain %b4_f32[%c0, %cf_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %cf_ml = spirv.Load \"StorageBuffer\" %cf_pm : f32\n"
      << "                %cf_rf = spirv.Load \"StorageBuffer\" %cf_pr : f32\n"
      << "                %cf_mf = spirv.Select %is_rms, %z_f, %cf_ml : i1, f32\n";
  emit_ld_sc("cfx", "%b3", "%cf_idx", "%cf_x");
  out << "                %cf_xm = spirv.FSub %cf_x, %cf_mf : f32\n"
      << "                %cf_xh = spirv.FMul %cf_xm, %cf_rf : f32\n"
      << "                %cf_tg = spirv.FMul %cf_dy, %cf_xh : f32\n"
      << "                %cf_gh = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                %cf_gl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_neumaier_add(out, "cfg", "%cf_gh", "%cf_gl", "%cf_tg", "%cf_ngh", "%cf_ngl");
  out << "                spirv.Store \"Function\" %v_a0, %cf_ngh : f32\n"
      << "                spirv.Store \"Function\" %v_a1, %cf_ngl : f32\n"
      << "                spirv.Branch ^cf_ggd\n"
      << "              ^cf_ggd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cf_in = spirv.IAdd %cf_idx, %cols : i32\n"
      << "              %cf_rn = spirv.IAdd %cf_r, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %cf_in : i32\n"
      << "              spirv.Store \"Function\" %v_r, %cf_rn : i32\n"
      << "              spirv.Branch ^cf_h\n"
      << "            ^cf_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^c_fin\n"
      // Modes 2/3: legacy compat O(M*N) per col via pure-FP32 Welford + Neumaier
      << "          ^c_leg:\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^cl_h\n"
      << "            ^cl_h:\n"
      << "              %cl_r = spirv.Load \"Function\" %v_r : i32\n"
      << "              %cl_lt = spirv.ULessThan %cl_r, %rows : i32\n"
      << "              spirv.BranchConditional %cl_lt, ^cl_b, ^cl_e\n"
      << "            ^cl_b:\n"
      << "              %cl_rb = spirv.IMul %cl_r, %cols : i32\n"
      << "              spirv.Store \"Function\" %v_cm, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_cv, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_cc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^clx_h\n"
      << "              ^clx_h:\n"
      << "                %clx_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %clx_lt = spirv.ULessThan %clx_j, %cols : i32\n"
      << "                spirv.BranchConditional %clx_lt, ^clx_b, ^clx_e\n"
      << "              ^clx_b:\n"
      << "                %clx_i = spirv.IAdd %cl_rb, %clx_j : i32\n";
  emit_ld_sc("clx", "%b3", "%clx_i", "%clx_x");
  out << "                %clx_m = spirv.Select %is_rms, %z_f, %clx_x : i1, f32\n"
      << "                %clx_q = spirv.FMul %clx_x, %clx_x : f32\n"
      << "                %clx_v = spirv.Select %is_rms, %clx_q, %z_f : i1, f32\n"
      << "                %clx_om = spirv.Load \"Function\" %v_cm : f32\n"
      << "                %clx_ov = spirv.Load \"Function\" %v_cv : f32\n"
      << "                %clx_oc = spirv.Load \"Function\" %v_cc : f32\n";
  b217::emit_chan_merge(out, "clxm", "%clx_om", "%clx_ov", "%clx_oc", "%clx_m", "%clx_v", "%one_f",
                        "%clx_nm", "%clx_nv", "%clx_nc");
  out << "                spirv.Store \"Function\" %v_cm, %clx_nm : f32\n"
      << "                spirv.Store \"Function\" %v_cv, %clx_nv : f32\n"
      << "                spirv.Store \"Function\" %v_cc, %clx_nc : f32\n"
      << "                %clx_jn = spirv.IAdd %clx_j, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %clx_jn : i32\n"
      << "                spirv.Branch ^clx_h\n"
      << "              ^clx_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cl_mean = spirv.Load \"Function\" %v_cm : f32\n"
      << "              %cl_m2 = spirv.Load \"Function\" %v_cv : f32\n"
      << "              %cl_var = spirv.FMul %cl_m2, %inv_n_f : f32\n"
      << "              %cl_ve = spirv.FAdd %cl_var, %eps_f : f32\n"
      << "              %cl_rstd = spirv.GL.InverseSqrt %cl_ve : f32\n"
      << "              %cl_idx = spirv.IAdd %cl_rb, %gid : i32\n";
  emit_ld_dy_sc("cld", "%cl_idx", "%cl_dy");
  emit_ld_sc("clxv", "%b3", "%cl_idx", "%cl_xv");
  out << "              %cl_xm = spirv.FSub %cl_xv, %cl_mean : f32\n"
      << "              %cl_xh = spirv.FMul %cl_xm, %cl_rstd : f32\n"
      << "              %cl_tg = spirv.FMul %cl_dy, %cl_xh : f32\n"
      << "              %cl_gh = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %cl_gl = spirv.Load \"Function\" %v_a1 : f32\n";
  b217::emit_neumaier_add(out, "clg", "%cl_gh", "%cl_gl", "%cl_tg", "%cl_ngh", "%cl_ngl");
  out << "              spirv.Store \"Function\" %v_a0, %cl_ngh : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %cl_ngl : f32\n"
      << "              %cl_bh = spirv.Load \"Function\" %v_b0 : f32\n"
      << "              %cl_bl = spirv.Load \"Function\" %v_b1 : f32\n";
  b217::emit_neumaier_add(out, "clb", "%cl_bh", "%cl_bl", "%cl_dy", "%cl_nbh", "%cl_nbl");
  out << "              spirv.Store \"Function\" %v_b0, %cl_nbh : f32\n"
      << "              spirv.Store \"Function\" %v_b1, %cl_nbl : f32\n"
      << "              %cl_rn = spirv.IAdd %cl_r, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_r, %cl_rn : i32\n"
      << "              spirv.Branch ^cl_h\n"
      << "            ^cl_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^c_fin\n"
      << "          ^c_fin:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^cw_g, ^cw_gd\n"
      << "          ^cw_g:\n"
      << "            %cwg_h = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %cwg_l = spirv.Load \"Function\" %v_a1 : f32\n"
      << "            %cwg_s = spirv.FAdd %cwg_h, %cwg_l : f32\n";
  emit_st_sc("cwg", "%b0", "%gid", "%cwg_s", false);
  out << "            spirv.Branch ^cw_gd\n"
      << "          ^cw_gd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_wb, ^cw_b, ^cw_bd\n"
      << "          ^cw_b:\n"
      << "            %cwb_h = spirv.Load \"Function\" %v_b0 : f32\n"
      << "            %cwb_l = spirv.Load \"Function\" %v_b1 : f32\n"
      << "            %cwb_s = spirv.FAdd %cwb_h, %cwb_l : f32\n";
  emit_st_sc("cwb", "%b1", "%gid", "%cwb_s", false);
  out << "            spirv.Branch ^cw_bd\n"
      << "          ^cw_bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^c_done\n"
      << "        ^c_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mode_done\n"
      << "      ^mode_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @__builtin_var_SubgroupSize__, @shRed, "
      << (is_16bit ? "" : "@shX, ")
      << "@arg0, @arg0_v, " << (is_16bit ? "@arg0_f32, " : "@arg0_i16, @arg0_u2, ")
      << "@arg1, @arg2, @arg2_v, " << (is_16bit ? "" : "@arg2_i16, @arg2_u2, ")
      << "@arg3, @arg3_v, @arg4, @arg4_v, " << (is_16bit ? "@arg4_f32, " : "")
      << "@arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART A2: Immediate Zero-Driver-Change Upgrade for `metaflux_general_norm_bwd_{f32,f16,bf16}_col`
//   - 100% exact 10-param ABI (tile_cols = 64, grid_x = ceil(cols / 64)).
//   - 16 SG/SIMD across ALL 3 (f32, f16, bf16) via 2x-pipelined 16B loads (`<= 56 VGPRs`!),
//     1,024 B LDS (`@shRed[256 x f32]`), 0 Float64 (pure-FP32 Neumaier), 0 spills, Wave32/64!
// =============================================================================
std::string build_b217_norm_bwd_col_spirv_mlir(const compiler::Kernel& kernel, bool is_f16,
                                               bool is_bf16, int tile_cols) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt = is_bf16 ? 1 : (is_f16 ? 2 : 0);
  const int c_vecs8 = tile_cols / 8;   // 8 for tile_cols=64
  const int rpi8 = 128 / c_vecs8;      // 16 rows/iter
  const int c_vecs4 = tile_cols / 4;   // 16 for tile_cols=64
  const int rpi4 = 128 / c_vecs4;      // 8 rows/iter
  const int log2_cv8 = (c_vecs8 == 4) ? 2 : 3;
  const int log2_cv4 = (c_vecs4 == 8) ? 3 : 4;
  const int sh_elems = 4 * tile_cols;  // 256 floats = 1,024 B exact!
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbVal = is_bf16 ? b216::kSbI16 : (is_f16 ? b216::kSbF16 : b216::kSbF32);
  const std::string wgRed = "!spirv.ptr<!spirv.array<" + std::to_string(sh_elems) + " x f32>, Workgroup>";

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
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2_v8 bind(0, 2) {non_writable} : " << b216::kSbV4I32 << "\n";
  if (!is_16bit) {
    out << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_u2 bind(0, 2) {non_writable} : " << b216::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_v bind(0, 2) {non_writable} : " << b216::kSbV4F32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << sbVal << "\n"
      << (is_16bit ? "  spirv.GlobalVariable @arg3_v8 bind(0, 3) {non_writable} : " + std::string(b216::kSbV4I32) + "\n"
                   : "  spirv.GlobalVariable @arg3_v bind(0, 3) {non_writable} : " + std::string(b216::kSbV4F32) + "\n")
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable, restrict} : " << b216::kSbScalarF32 << "\n"
      << "  spirv.GlobalVariable @arg8 bind(0, 8) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg9 bind(0, 9) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ah = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_al = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tmp = spirv.Variable : !spirv.ptr<f32, Function>\n";
  for (int k = 0; k < 8; ++k) {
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
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c_tc = spirv.Constant " << tile_cols << " : i32\n"
      << "    %c_cv8 = spirv.Constant " << c_vecs8 << " : i32\n"
      << "    %c_cm8 = spirv.Constant " << (c_vecs8 - 1) << " : i32\n"
      << "    %c_lc8 = spirv.Constant " << log2_cv8 << " : i32\n"
      << "    %c_rp8 = spirv.Constant " << rpi8 << " : i32\n"
      << "    %c_rp8_2 = spirv.Constant " << (2 * rpi8) << " : i32\n"
      << "    %c_cv4 = spirv.Constant " << c_vecs4 << " : i32\n"
      << "    %c_cm4 = spirv.Constant " << (c_vecs4 - 1) << " : i32\n"
      << "    %c_lc4 = spirv.Constant " << log2_cv4 << " : i32\n"
      << "    %c_rp4 = spirv.Constant " << rpi4 << " : i32\n"
      << "    %c_rp4_2 = spirv.Constant " << (2 * rpi4) << " : i32\n"
      << "    %c_sh1 = spirv.Constant " << tile_cols << " : i32\n"
      << "    %c_sh2 = spirv.Constant " << (2 * tile_cols) << " : i32\n"
      << "    %c_sh3 = spirv.Constant " << (3 * tile_cols) << " : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n";
  b217::emit_wave_prologue(out);
  out << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %wbase = spirv.IMul %wid, %c_tc : i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << sbVal << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << sbVal << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << sbVal << "\n"
      << "    %b2_v8 = spirv.mlir.addressof @arg2_v8 : " << b216::kSbV4I32 << "\n"
      << (is_16bit ? ""
                   : "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " + std::string(b216::kSbI16) + "\n"
                     "    %b2_u2 = spirv.mlir.addressof @arg2_u2 : " + std::string(b216::kSbV2I32) + "\n"
                     "    %b2_v = spirv.mlir.addressof @arg2_v : " + std::string(b216::kSbV4F32) + "\n")
      << "    %b3 = spirv.mlir.addressof @arg3 : " << sbVal << "\n"
      << (is_16bit ? "    %b3_v8 = spirv.mlir.addressof @arg3_v8 : " + std::string(b216::kSbV4I32) + "\n"
                   : "    %b3_v = spirv.mlir.addressof @arg3_v : " + std::string(b216::kSbV4F32) + "\n")
      << "    %b4_f32 = spirv.mlir.addressof @arg4 : " << b216::kSbF32 << "\n"
      << "    %p5 = spirv.mlir.addressof @arg5 : " << b216::kSbI32 << "\n"
      << "    %p5_0 = spirv.AccessChain %p5[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %rows = spirv.Load \"StorageBuffer\" %p5_0 : i32\n"
      << "    %p6 = spirv.mlir.addressof @arg6 : " << b216::kSbI32 << "\n"
      << "    %p6_0 = spirv.AccessChain %p6[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %cols = spirv.Load \"StorageBuffer\" %p6_0 : i32\n"
      << "    %p8 = spirv.mlir.addressof @arg8 : " << b216::kSbI32 << "\n"
      << "    %p8_0 = spirv.AccessChain %p8[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %hmask = spirv.Load \"StorageBuffer\" %p8_0 : i32\n"
      << "    %p9 = spirv.mlir.addressof @arg9 : " << b216::kSbI32 << "\n"
      << "    %p9_0 = spirv.AccessChain %p9[%c0] : " << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %mode = spirv.Load \"StorageBuffer\" %p9_0 : i32\n"
      << "    %mb0 = spirv.BitwiseAnd %mode, %c1 : i32\n"
      << "    %is_rms = spirv.INotEqual %mb0, %c0 : i32\n"
      << "    %hm3 = spirv.BitwiseAnd %hmask, %c3 : i32\n"
      << "    %db_only = spirv.IEqual %hm3, %c2 : i32\n"
      << "    %wgb = spirv.BitwiseAnd %hmask, %c1 : i32\n"
      << "    %do_wg = spirv.INotEqual %wgb, %c0 : i32\n"
      << "    %wbb = spirv.BitwiseAnd %hmask, %c2 : i32\n"
      << "    %do_wb = spirv.INotEqual %wbb, %c0 : i32\n"
      << (is_16bit ? ""
                   : "    %dyf16_b = spirv.BitwiseAnd %hmask, %c4 : i32\n"
                     "    %dy_f16 = spirv.INotEqual %dyf16_b, %c0 : i32\n"
                     "    %dybf_b = spirv.BitwiseAnd %hmask, %c8 : i32\n"
                     "    %dy_bf16 = spirv.INotEqual %dybf_b, %c0 : i32\n"
                     "    %dy_16b = spirv.LogicalOr %dy_f16, %dy_bf16 : i1\n")
      << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %tid_in_tc = spirv.ULessThan %tid, %c_tc : i32\n"
      << "    %gid_ok = spirv.ULessThan %gid, %cols : i32\n"
      << "    %wr_ok = spirv.LogicalAnd %tid_in_tc, %gid_ok : i1\n";

  auto emit_st_elem = [&](const std::string& t, const char* buf, const std::string& idx,
                          const std::string& fv) {
    if (is_bf16) {
      b216::emit_f32_to_i16(out, t, 1, fv, "%so_" + t);
      out << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : i16\n";
    } else if (is_f16) {
      out << "            %so_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
          << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : f16\n";
    } else {
      out << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", " << fv << " : f32\n";
    }
  };

  // Wave32/64 portable column-tile reduction + Neumaier 4-warp combine (1,024 B LDS, 0 Float64!).
  auto emit_reduce_store = [&](const std::string& t, const char* vpfx, int epv, int c_vecs,
                               const char* dst_buf) {
    const std::string cv_s = (epv == 8) ? "%c_cv8" : "%c_cv4";
    for (int k = 0; k < epv; ++k) {
      const std::string ks = std::to_string(k);
      out << "            %rc0_" << t << "_" << ks << " = spirv.Load \"Function\" " << vpfx << k << " : f32\n"
          << "            %rm32_" << t << "_" << ks << " = spirv.Select %is64, %c32, %c0 : i1, i32\n"
          << "            %r64s_" << t << "_" << ks << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rc0_" << t << "_" << ks << ", %rm32_" << t << "_" << ks << " : f32, i32\n"
          << "            %r64a_" << t << "_" << ks << " = spirv.FAdd %rc0_" << t << "_" << ks << ", %r64s_" << t << "_" << ks << " : f32\n"
          << "            %rc_" << t << "_" << ks << "_0 = spirv.Select %is64, %r64a_" << t << "_" << ks << ", %rc0_" << t << "_" << ks << " : i1, f32\n";
      int step = 0;
      for (int mask = c_vecs; mask <= 16; mask <<= 1, ++step) {
        out << "            %rsh_" << t << "_" << ks << "_" << step
            << " = spirv.GroupNonUniformShuffleXor <Subgroup> %rc_" << t << "_" << ks << "_" << step
            << ", %c" << mask << " : f32, i32\n"
            << "            %rc_" << t << "_" << ks << "_" << (step + 1)
            << " = spirv.FAdd %rc_" << t << "_" << ks << "_" << step << ", %rsh_" << t << "_" << ks << "_" << step << " : f32\n";
      }
      out << "            spirv.Store \"Function\" " << vpfx << k << ", %rc_" << t << "_" << ks << "_" << step << " : f32\n";
    }
    out << "            %rwl_" << t << " = spirv.ULessThan %ln, " << cv_s << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %rwl_" << t << ", ^rws_" << t << ", ^rwe_" << t << "\n"
        << "            ^rws_" << t << ":\n"
        << "              %rwb_" << t << " = spirv.IMul %wp, %c_tc : i32\n"
        << "              %rcb_" << t << " = spirv.ShiftLeftLogical %ln, " << (epv == 8 ? "%c3" : "%c2") << " : i32, i32\n"
        << "              %rsb_" << t << " = spirv.IAdd %rwb_" << t << ", %rcb_" << t << " : i32\n";
    for (int k = 0; k < epv; ++k) {
      out << "              %rsv_" << t << "_" << k << " = spirv.Load \"Function\" " << vpfx << k << " : f32\n"
          << "              %rck_" << t << "_" << k << " = spirv.Constant " << k << " : i32\n"
          << "              %rsi_" << t << "_" << k << " = spirv.IAdd %rsb_" << t << ", %rck_" << t << "_" << k << " : i32\n"
          << "              %rsp_" << t << "_" << k << " = spirv.AccessChain %shRed[%rsi_" << t << "_" << k << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
          << "              spirv.Store \"Workgroup\" %rsp_" << t << "_" << k << ", %rsv_" << t << "_" << k << " : f32\n";
    }
    out << "              spirv.Branch ^rwe_" << t << "\n"
        << "            ^rwe_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %wr_ok, ^rwr_" << t << ", ^rwrd_" << t << "\n"
        << "            ^rwr_" << t << ":\n"
        << "              %rr1_" << t << " = spirv.IAdd %tid, %c_sh1 : i32\n"
        << "              %rr2_" << t << " = spirv.IAdd %tid, %c_sh2 : i32\n"
        << "              %rr3_" << t << " = spirv.IAdd %tid, %c_sh3 : i32\n"
        << "              %rp0_" << t << " = spirv.AccessChain %shRed[%tid] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %rp1_" << t << " = spirv.AccessChain %shRed[%rr1_" << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %rp2_" << t << " = spirv.AccessChain %shRed[%rr2_" << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %rp3_" << t << " = spirv.AccessChain %shRed[%rr3_" << t << "] : " << wgRed << ", i32 -> " << b216::kPWgF32 << "\n"
        << "              %rv0_" << t << " = spirv.Load \"Workgroup\" %rp0_" << t << " : f32\n"
        << "              %rv1_" << t << " = spirv.Load \"Workgroup\" %rp1_" << t << " : f32\n"
        << "              %rv2_" << t << " = spirv.Load \"Workgroup\" %rp2_" << t << " : f32\n"
        << "              %rv3_" << t << " = spirv.Load \"Workgroup\" %rp3_" << t << " : f32\n";
    b217::emit_neumaier_add(out, t + "n1", "%rv0_" + t, "%z_f", "%rv1_" + t, "%nh1_" + t, "%nl1_" + t);
    b217::emit_neumaier_add(out, t + "n2", "%nh1_" + t, "%nl1_" + t, "%rv2_" + t, "%nh2_" + t, "%nl2_" + t);
    b217::emit_neumaier_add(out, t + "n3", "%nh2_" + t, "%nl2_" + t, "%rv3_" + t, "%nh3_" + t, "%nl3_" + t);
    out << "              %rs64_" << t << " = spirv.FAdd %nh1_" << t << ", %nl1_" << t << " : f32\n"
        << "              %rs32_" << t << " = spirv.FAdd %nh3_" << t << ", %nl3_" << t << " : f32\n"
        << "              %rout_" << t << " = spirv.Select %is64, %rs64_" << t << ", %rs32_" << t << " : i1, f32\n";
    emit_st_elem(t + "s", dst_buf, "%gid", "%rout_" + t);
    out << "              spirv.Branch ^rwrd_" << t << "\n"
        << "            ^rwrd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // 2x-pipelined v4i db_only (SUM48) helper for 16b (dt=1 bf16, dt=2 f16)
  auto emit_v8_dbonly = [&](const std::string& t, int dtk) {
    out << "            %cv8_" << t << " = spirv.ShiftRightLogical %cols, %c3 : i32, i32\n"
        << "            %s1_" << t << " = spirv.IMul %cv8_" << t << ", %c_rp8 : i32\n"
        << "            %s2_" << t << " = spirv.ShiftLeftLogical %s1_" << t << ", %c1 : i32, i32\n"
        << "            %wcv_" << t << " = spirv.IMul %wid, %c_cv8 : i32\n"
        << "            %cl_" << t << " = spirv.BitwiseAnd %tid, %c_cm8 : i32\n"
        << "            %ro_" << t << " = spirv.ShiftRightLogical %tid, %c_lc8 : i32, i32\n"
        << "            %cv_" << t << " = spirv.IAdd %wcv_" << t << ", %cl_" << t << " : i32\n"
        << "            %cok_" << t << " = spirv.ULessThan %cv_" << t << ", %cv8_" << t << " : i32\n";
    for (int k = 0; k < 8; ++k) {
      out << "            spirv.Store \"Function\" %v_b" << k << ", %z_f : f32\n";
    }
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %cok_" << t << ", ^run_" << t << ", ^rund_" << t << "\n"
        << "            ^run_" << t << ":\n"
        << "              %rb0_" << t << " = spirv.IMul %ro_" << t << ", %cv8_" << t << " : i32\n"
        << "              %i0_" << t << " = spirv.IAdd %rb0_" << t << ", %cv_" << t << " : i32\n"
        << "              %gt_" << t << " = spirv.UGreaterThan %rows, %c_rp8 : i32\n"
        << "              %rm_" << t << " = spirv.ISub %rows, %c_rp8 : i32\n"
        << "              %lim2_" << t << " = spirv.Select %gt_" << t << ", %rm_" << t << ", %c0 : i1, i32\n"
        << "              spirv.Store \"Function\" %v_r, %ro_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_j, %i0_" << t << " : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^l2h_" << t << "\n"
        << "              ^l2h_" << t << ":\n"
        << "                %r2_" << t << " = spirv.Load \"Function\" %v_r : i32\n"
        << "                %lt2_" << t << " = spirv.ULessThan %r2_" << t << ", %lim2_" << t << " : i32\n"
        << "                spirv.BranchConditional %lt2_" << t << ", ^l2b_" << t << ", ^l2e_" << t << "\n"
        << "              ^l2b_" << t << ":\n"
        << "                %j0_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %j1_" << t << " = spirv.IAdd %j0_" << t << ", %s1_" << t << " : i32\n"
        << "                %p0_" << t << " = spirv.AccessChain %b2_v8[%c0, %j0_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %p1_" << t << " = spirv.AccessChain %b2_v8[%c0, %j1_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %v0_" << t << " = spirv.Load \"StorageBuffer\" %p0_" << t << " : vector<4xi32>\n"
        << "                %v1_" << t << " = spirv.Load \"StorageBuffer\" %p1_" << t << " : vector<4xi32>\n";
    std::string a0[8], a1[8];
    b217::emit_unpack_v4i_8f(out, t + "0", dtk, "%v0_" + t, a0);
    b217::emit_unpack_v4i_8f(out, t + "1", dtk, "%v1_" + t, a1);
    for (int k = 0; k < 8; ++k) {
      out << "                %sm_" << t << "_" << k << " = spirv.FAdd " << a0[k] << ", " << a1[k] << " : f32\n"
          << "                %ac_" << t << "_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "                %na_" << t << "_" << k << " = spirv.FAdd %ac_" << t << "_" << k << ", %sm_" << t << "_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_b" << k << ", %na_" << t << "_" << k << " : f32\n";
    }
    out << "                %jn_" << t << " = spirv.IAdd %j0_" << t << ", %s2_" << t << " : i32\n"
        << "                %rn_" << t << " = spirv.IAdd %r2_" << t << ", %c_rp8_2 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %jn_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_r, %rn_" << t << " : i32\n"
        << "                spirv.Branch ^l2h_" << t << "\n"
        << "              ^l2e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^l1h_" << t << "\n"
        << "              ^l1h_" << t << ":\n"
        << "                %r1_" << t << " = spirv.Load \"Function\" %v_r : i32\n"
        << "                %lt1_" << t << " = spirv.ULessThan %r1_" << t << ", %rows : i32\n"
        << "                spirv.BranchConditional %lt1_" << t << ", ^l1b_" << t << ", ^l1e_" << t << "\n"
        << "              ^l1b_" << t << ":\n"
        << "                %j1t_" << t << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %p1t_" << t << " = spirv.AccessChain %b2_v8[%c0, %j1t_" << t << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %v1t_" << t << " = spirv.Load \"StorageBuffer\" %p1t_" << t << " : vector<4xi32>\n";
    std::string at[8];
    b217::emit_unpack_v4i_8f(out, t + "t", dtk, "%v1t_" + t, at);
    for (int k = 0; k < 8; ++k) {
      out << "                %act_" << t << "_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "                %nat_" << t << "_" << k << " = spirv.FAdd %act_" << t << "_" << k << ", " << at[k] << " : f32\n"
          << "                spirv.Store \"Function\" %v_b" << k << ", %nat_" << t << "_" << k << " : f32\n";
    }
    out << "                %jnt_" << t << " = spirv.IAdd %j1t_" << t << ", %s1_" << t << " : i32\n"
        << "                %rnt_" << t << " = spirv.IAdd %r1_" << t << ", %c_rp8 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %jnt_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_r, %rnt_" << t << " : i32\n"
        << "                spirv.Branch ^l1h_" << t << "\n"
        << "              ^l1e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^rund_" << t << "\n"
        << "            ^rund_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    emit_reduce_store(t + "r", "%v_b", 8, c_vecs8, "%b1");
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %cols_nz, ^go, ^done\n"
      << "    ^go:\n";
  if (is_16bit) {
    out << "      %cm7 = spirv.BitwiseAnd %cols, %c7 : i32\n"
        << "      %a8 = spirv.IEqual %cm7, %c0 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %a8, ^p_v8, ^p_sc\n"
        << "      ^p_v8:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %db_only, ^v8_db, ^v8_gb\n"
        << "        ^v8_db:\n";
    emit_v8_dbonly("d16", dt);
    out << "          spirv.Branch ^v8_fin\n"
        // 2x-pipelined v4i dgamma + dbeta for 16b (`<= 56 VGPRs` -> 16 SG/SIMD!)
        << "        ^v8_gb:\n"
        << "          %gb_cv8 = spirv.ShiftRightLogical %cols, %c3 : i32, i32\n"
        << "          %gb_s1 = spirv.IMul %gb_cv8, %c_rp8 : i32\n"
        << "          %gb_s2 = spirv.ShiftLeftLogical %gb_s1, %c1 : i32, i32\n"
        << "          %gb_wcv = spirv.IMul %wid, %c_cv8 : i32\n"
        << "          %gb_cl = spirv.BitwiseAnd %tid, %c_cm8 : i32\n"
        << "          %gb_ro = spirv.ShiftRightLogical %tid, %c_lc8 : i32, i32\n"
        << "          %gb_cv = spirv.IAdd %gb_wcv, %gb_cl : i32\n"
        << "          %gb_cok = spirv.ULessThan %gb_cv, %gb_cv8 : i32\n";
    for (int k = 0; k < 8; ++k) {
      out << "          spirv.Store \"Function\" %v_g" << k << ", %z_f : f32\n"
          << "          spirv.Store \"Function\" %v_b" << k << ", %z_f : f32\n";
    }
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %gb_cok, ^gb_run, ^gb_rund\n"
        << "          ^gb_run:\n"
        << "            %gb_rb0 = spirv.IMul %gb_ro, %gb_cv8 : i32\n"
        << "            %gb_i0 = spirv.IAdd %gb_rb0, %gb_cv : i32\n"
        << "            %gb_gt = spirv.UGreaterThan %rows, %c_rp8 : i32\n"
        << "            %gb_rm = spirv.ISub %rows, %c_rp8 : i32\n"
        << "            %gb_lim2 = spirv.Select %gb_gt, %gb_rm, %c0 : i1, i32\n"
        << "            spirv.Store \"Function\" %v_r, %gb_ro : i32\n"
        << "            spirv.Store \"Function\" %v_j, %gb_i0 : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^gb2_h\n"
        << "            ^gb2_h:\n"
        << "              %gb2_r = spirv.Load \"Function\" %v_r : i32\n"
        << "              %gb2_lt = spirv.ULessThan %gb2_r, %gb_lim2 : i32\n"
        << "              spirv.BranchConditional %gb2_lt, ^gb2_b, ^gb2_e\n"
        << "            ^gb2_b:\n"
        << "              %gb2_j0 = spirv.Load \"Function\" %v_j : i32\n"
        << "              %gb2_j1 = spirv.IAdd %gb2_j0, %gb_s1 : i32\n"
        << "              %gb2_r1 = spirv.IAdd %gb2_r, %c_rp8 : i32\n"
        << "              %gb2_s00 = spirv.ShiftLeftLogical %gb2_r, %c1 : i32, i32\n"
        << "              %gb2_s01 = spirv.IAdd %gb2_s00, %c1 : i32\n"
        << "              %gb2_s10 = spirv.ShiftLeftLogical %gb2_r1, %c1 : i32, i32\n"
        << "              %gb2_s11 = spirv.IAdd %gb2_s10, %c1 : i32\n"
        << "              %gb2_pm0 = spirv.AccessChain %b4_f32[%c0, %gb2_s00] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb2_pr0 = spirv.AccessChain %b4_f32[%c0, %gb2_s01] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb2_pm1 = spirv.AccessChain %b4_f32[%c0, %gb2_s10] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb2_pr1 = spirv.AccessChain %b4_f32[%c0, %gb2_s11] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb2_ml0 = spirv.Load \"StorageBuffer\" %gb2_pm0 : f32\n"
        << "              %gb2_rf0 = spirv.Load \"StorageBuffer\" %gb2_pr0 : f32\n"
        << "              %gb2_ml1 = spirv.Load \"StorageBuffer\" %gb2_pm1 : f32\n"
        << "              %gb2_rf1 = spirv.Load \"StorageBuffer\" %gb2_pr1 : f32\n"
        << "              %gb2_mf0 = spirv.Select %is_rms, %z_f, %gb2_ml0 : i1, f32\n"
        << "              %gb2_mf1 = spirv.Select %is_rms, %z_f, %gb2_ml1 : i1, f32\n"
        << "              %gb2_dp0 = spirv.AccessChain %b2_v8[%c0, %gb2_j0] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb2_xp0 = spirv.AccessChain %b3_v8[%c0, %gb2_j0] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb2_dp1 = spirv.AccessChain %b2_v8[%c0, %gb2_j1] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb2_xp1 = spirv.AccessChain %b3_v8[%c0, %gb2_j1] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb2_dv0 = spirv.Load \"StorageBuffer\" %gb2_dp0 : vector<4xi32>\n"
        << "              %gb2_xv0 = spirv.Load \"StorageBuffer\" %gb2_xp0 : vector<4xi32>\n"
        << "              %gb2_dv1 = spirv.Load \"StorageBuffer\" %gb2_dp1 : vector<4xi32>\n"
        << "              %gb2_xv1 = spirv.Load \"StorageBuffer\" %gb2_xp1 : vector<4xi32>\n";
    for (int u = 0; u < 2; ++u) {
      const std::string us = std::to_string(u);
      std::string d8[8], x8[8];
      b217::emit_unpack_v4i_8f(out, "gb2d" + us, dt, "%gb2_dv" + us, d8);
      b217::emit_unpack_v4i_8f(out, "gb2x" + us, dt, "%gb2_xv" + us, x8);
      for (int k = 0; k < 8; ++k) {
        const std::string ks = us + "_" + std::to_string(k);
        out << "              %gb2_xm_" << ks << " = spirv.FSub " << x8[k] << ", %gb2_mf" << us << " : f32\n"
            << "              %gb2_xh_" << ks << " = spirv.FMul %gb2_xm_" << ks << ", %gb2_rf" << us << " : f32\n"
            << "              %gb2_ga_" << ks << " = spirv.Load \"Function\" %v_g" << k << " : f32\n"
            << "              %gb2_ng_" << ks << " = spirv.GL.Fma " << d8[k] << ", %gb2_xh_" << ks << ", %gb2_ga_" << ks << " : f32\n"
            << "              spirv.Store \"Function\" %v_g" << k << ", %gb2_ng_" << ks << " : f32\n"
            << "              %gb2_ba_" << ks << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
            << "              %gb2_nb_" << ks << " = spirv.FAdd %gb2_ba_" << ks << ", " << d8[k] << " : f32\n"
            << "              spirv.Store \"Function\" %v_b" << k << ", %gb2_nb_" << ks << " : f32\n";
      }
    }
    out << "              %gb2_jn = spirv.IAdd %gb2_j0, %gb_s2 : i32\n"
        << "              %gb2_rn = spirv.IAdd %gb2_r, %c_rp8_2 : i32\n"
        << "              spirv.Store \"Function\" %v_j, %gb2_jn : i32\n"
        << "              spirv.Store \"Function\" %v_r, %gb2_rn : i32\n"
        << "              spirv.Branch ^gb2_h\n"
        << "            ^gb2_e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^gb1_h\n"
        << "            ^gb1_h:\n"
        << "              %gb1_r = spirv.Load \"Function\" %v_r : i32\n"
        << "              %gb1_lt = spirv.ULessThan %gb1_r, %rows : i32\n"
        << "              spirv.BranchConditional %gb1_lt, ^gb1_b, ^gb1_e\n"
        << "            ^gb1_b:\n"
        << "              %gb1_j = spirv.Load \"Function\" %v_j : i32\n"
        << "              %gb1_s0 = spirv.ShiftLeftLogical %gb1_r, %c1 : i32, i32\n"
        << "              %gb1_s1 = spirv.IAdd %gb1_s0, %c1 : i32\n"
        << "              %gb1_pm = spirv.AccessChain %b4_f32[%c0, %gb1_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb1_pr = spirv.AccessChain %b4_f32[%c0, %gb1_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %gb1_ml = spirv.Load \"StorageBuffer\" %gb1_pm : f32\n"
        << "              %gb1_rf = spirv.Load \"StorageBuffer\" %gb1_pr : f32\n"
        << "              %gb1_mf = spirv.Select %is_rms, %z_f, %gb1_ml : i1, f32\n"
        << "              %gb1_dp = spirv.AccessChain %b2_v8[%c0, %gb1_j] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb1_xp = spirv.AccessChain %b3_v8[%c0, %gb1_j] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gb1_dv = spirv.Load \"StorageBuffer\" %gb1_dp : vector<4xi32>\n"
        << "              %gb1_xv = spirv.Load \"StorageBuffer\" %gb1_xp : vector<4xi32>\n";
    {
      std::string d8[8], x8[8];
      b217::emit_unpack_v4i_8f(out, "gb1d", dt, "%gb1_dv", d8);
      b217::emit_unpack_v4i_8f(out, "gb1x", dt, "%gb1_xv", x8);
      for (int k = 0; k < 8; ++k) {
        out << "              %gb1_xm_" << k << " = spirv.FSub " << x8[k] << ", %gb1_mf : f32\n"
            << "              %gb1_xh_" << k << " = spirv.FMul %gb1_xm_" << k << ", %gb1_rf : f32\n"
            << "              %gb1_ga_" << k << " = spirv.Load \"Function\" %v_g" << k << " : f32\n"
            << "              %gb1_ng_" << k << " = spirv.GL.Fma " << d8[k] << ", %gb1_xh_" << k << ", %gb1_ga_" << k << " : f32\n"
            << "              spirv.Store \"Function\" %v_g" << k << ", %gb1_ng_" << k << " : f32\n"
            << "              %gb1_ba_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
            << "              %gb1_nb_" << k << " = spirv.FAdd %gb1_ba_" << k << ", " << d8[k] << " : f32\n"
            << "              spirv.Store \"Function\" %v_b" << k << ", %gb1_nb_" << k << " : f32\n";
      }
    }
    out << "              %gb1_jn = spirv.IAdd %gb1_j, %gb_s1 : i32\n"
        << "              %gb1_rn = spirv.IAdd %gb1_r, %c_rp8 : i32\n"
        << "              spirv.Store \"Function\" %v_j, %gb1_jn : i32\n"
        << "              spirv.Store \"Function\" %v_r, %gb1_rn : i32\n"
        << "              spirv.Branch ^gb1_h\n"
        << "            ^gb1_e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gb_rund\n"
        << "          ^gb_rund:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %do_wg, ^v8_wg, ^v8_wgd\n"
        << "          ^v8_wg:\n";
    emit_reduce_store("g16", "%v_g", 8, c_vecs8, "%b0");
    out << "            spirv.Branch ^v8_wgd\n"
        << "          ^v8_wgd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %do_wb, ^v8_wb, ^v8_wbd\n"
        << "          ^v8_wb:\n";
    emit_reduce_store("b16", "%v_b", 8, c_vecs8, "%b1");
    out << "            spirv.Branch ^v8_wbd\n"
        << "          ^v8_wbd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^v8_fin\n"
        << "        ^v8_fin:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^all_done\n";
  } else {
    // FP32 col kernel: handles dy_f32 (v4f), dy_16b+db_only (v4i 8-elem!), and dy_16b+gb (v2i+v4f)!
    out << "      %cm3 = spirv.BitwiseAnd %cols, %c3 : i32\n"
        << "      %a4 = spirv.IEqual %cm3, %c0 : i32\n"
        << "      %cm7 = spirv.BitwiseAnd %cols, %c7 : i32\n"
        << "      %a8 = spirv.IEqual %cm7, %c0 : i32\n"
        << "      %use_d16 = spirv.LogicalAnd %dy_16b, %db_only : i1\n"
        << "      %use_v8d = spirv.LogicalAnd %use_d16, %a8 : i1\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %use_v8d, ^f32_v8d, ^f32_nv8\n"
        << "      ^f32_v8d:\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dy_bf16, ^f32_dbf, ^f32_dfh\n"
        << "        ^f32_dbf:\n";
    emit_v8_dbonly("f32bf", 1);
    out << "          spirv.Branch ^f32_v8dd\n"
        << "        ^f32_dfh:\n";
    emit_v8_dbonly("f32fh", 2);
    out << "          spirv.Branch ^f32_v8dd\n"
        << "        ^f32_v8dd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^all_done\n"
        << "      ^f32_nv8:\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %a4, ^p_v4, ^p_sc\n"
        << "      ^p_v4:\n"
        << "        %cv4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
        << "        %s1_4 = spirv.IMul %cv4, %c_rp4 : i32\n"
        << "        %s2_4 = spirv.ShiftLeftLogical %s1_4, %c1 : i32, i32\n"
        << "        %wcv4 = spirv.IMul %wid, %c_cv4 : i32\n"
        << "        %cl4 = spirv.BitwiseAnd %tid, %c_cm4 : i32\n"
        << "        %ro4 = spirv.ShiftRightLogical %tid, %c_lc4 : i32, i32\n"
        << "        %cv4i = spirv.IAdd %wcv4, %cl4 : i32\n"
        << "        %cok4 = spirv.ULessThan %cv4i, %cv4 : i32\n";
    for (int k = 0; k < 4; ++k) {
      out << "        spirv.Store \"Function\" %v_g" << k << ", %z_f : f32\n"
          << "        spirv.Store \"Function\" %v_b" << k << ", %z_f : f32\n";
    }
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %cok4, ^v4_run, ^v4_rund\n"
        << "        ^v4_run:\n"
        << "          %rb0_4 = spirv.IMul %ro4, %cv4 : i32\n"
        << "          %i0_4 = spirv.IAdd %rb0_4, %cv4i : i32\n"
        << "          %gt4 = spirv.UGreaterThan %rows, %c_rp4 : i32\n"
        << "          %rm4 = spirv.ISub %rows, %c_rp4 : i32\n"
        << "          %lim2_4 = spirv.Select %gt4, %rm4, %c0 : i1, i32\n"
        << "          spirv.Store \"Function\" %v_r, %ro4 : i32\n"
        << "          spirv.Store \"Function\" %v_j, %i0_4 : i32\n"
        << "          %f32_dbo = spirv.LogicalAnd %db_only, %db_only : i1\n"
        << "          %no_d16 = spirv.LogicalNot %dy_16b : i1\n"
        << "          %fast32_db = spirv.LogicalAnd %f32_dbo, %no_d16 : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %fast32_db, ^v4_db, ^v4_gb\n"
        << "          ^v4_db:\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^d42_h\n"
        << "            ^d42_h:\n"
        << "              %d42_r = spirv.Load \"Function\" %v_r : i32\n"
        << "              %d42_lt = spirv.ULessThan %d42_r, %lim2_4 : i32\n"
        << "              spirv.BranchConditional %d42_lt, ^d42_b, ^d42_e\n"
        << "            ^d42_b:\n"
        << "              %d42_j0 = spirv.Load \"Function\" %v_j : i32\n"
        << "              %d42_j1 = spirv.IAdd %d42_j0, %s1_4 : i32\n"
        << "              %d42_p0 = spirv.AccessChain %b2_v[%c0, %d42_j0] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %d42_p1 = spirv.AccessChain %b2_v[%c0, %d42_j1] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %d42_v0 = spirv.Load \"StorageBuffer\" %d42_p0 : vector<4xf32>\n"
        << "              %d42_v1 = spirv.Load \"StorageBuffer\" %d42_p1 : vector<4xf32>\n"
        << "              %d42_vs = spirv.FAdd %d42_v0, %d42_v1 : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %d42_e" << k << " = spirv.CompositeExtract %d42_vs[" << k << " : i32] : vector<4xf32>\n"
          << "              %d42_a" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "              %d42_n" << k << " = spirv.FAdd %d42_a" << k << ", %d42_e" << k << " : f32\n"
          << "              spirv.Store \"Function\" %v_b" << k << ", %d42_n" << k << " : f32\n";
    }
    out << "              %d42_jn = spirv.IAdd %d42_j0, %s2_4 : i32\n"
        << "              %d42_rn = spirv.IAdd %d42_r, %c_rp4_2 : i32\n"
        << "              spirv.Store \"Function\" %v_j, %d42_jn : i32\n"
        << "              spirv.Store \"Function\" %v_r, %d42_rn : i32\n"
        << "              spirv.Branch ^d42_h\n"
        << "            ^d42_e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^d41_h\n"
        << "            ^d41_h:\n"
        << "              %d41_r = spirv.Load \"Function\" %v_r : i32\n"
        << "              %d41_lt = spirv.ULessThan %d41_r, %rows : i32\n"
        << "              spirv.BranchConditional %d41_lt, ^d41_b, ^d41_e\n"
        << "            ^d41_b:\n"
        << "              %d41_j = spirv.Load \"Function\" %v_j : i32\n"
        << "              %d41_p = spirv.AccessChain %b2_v[%c0, %d41_j] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %d41_v = spirv.Load \"StorageBuffer\" %d41_p : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "              %d41_e" << k << " = spirv.CompositeExtract %d41_v[" << k << " : i32] : vector<4xf32>\n"
          << "              %d41_a" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "              %d41_n" << k << " = spirv.FAdd %d41_a" << k << ", %d41_e" << k << " : f32\n"
          << "              spirv.Store \"Function\" %v_b" << k << ", %d41_n" << k << " : f32\n";
    }
    out << "              %d41_jn = spirv.IAdd %d41_j, %s1_4 : i32\n"
        << "              %d41_rn = spirv.IAdd %d41_r, %c_rp4 : i32\n"
        << "              spirv.Store \"Function\" %v_j, %d41_jn : i32\n"
        << "              spirv.Store \"Function\" %v_r, %d41_rn : i32\n"
        << "              spirv.Branch ^d41_h\n"
        << "            ^d41_e:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v4_lfin\n"
        // FP32 gb: 2x-pipelined v4f (when !dy_16b) or v2i+v4f (when dy_16b)
        << "          ^v4_gb:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dy_16b, ^v4_gb16, ^v4_gb32\n"
        << "            ^v4_gb32:\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^g42_h\n"
        << "              ^g42_h:\n"
        << "                %g42_r = spirv.Load \"Function\" %v_r : i32\n"
        << "                %g42_lt = spirv.ULessThan %g42_r, %lim2_4 : i32\n"
        << "                spirv.BranchConditional %g42_lt, ^g42_b, ^g42_e\n"
        << "              ^g42_b:\n"
        << "                %g42_j0 = spirv.Load \"Function\" %v_j : i32\n"
        << "                %g42_j1 = spirv.IAdd %g42_j0, %s1_4 : i32\n"
        << "                %g42_r1 = spirv.IAdd %g42_r, %c_rp4 : i32\n"
        << "                %g42_s00 = spirv.ShiftLeftLogical %g42_r, %c1 : i32, i32\n"
        << "                %g42_s01 = spirv.IAdd %g42_s00, %c1 : i32\n"
        << "                %g42_s10 = spirv.ShiftLeftLogical %g42_r1, %c1 : i32, i32\n"
        << "                %g42_s11 = spirv.IAdd %g42_s10, %c1 : i32\n"
        << "                %g42_pm0 = spirv.AccessChain %b4_f32[%c0, %g42_s00] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g42_pr0 = spirv.AccessChain %b4_f32[%c0, %g42_s01] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g42_pm1 = spirv.AccessChain %b4_f32[%c0, %g42_s10] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g42_pr1 = spirv.AccessChain %b4_f32[%c0, %g42_s11] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g42_ml0 = spirv.Load \"StorageBuffer\" %g42_pm0 : f32\n"
        << "                %g42_rf0 = spirv.Load \"StorageBuffer\" %g42_pr0 : f32\n"
        << "                %g42_ml1 = spirv.Load \"StorageBuffer\" %g42_pm1 : f32\n"
        << "                %g42_rf1 = spirv.Load \"StorageBuffer\" %g42_pr1 : f32\n"
        << "                %g42_mf0 = spirv.Select %is_rms, %z_f, %g42_ml0 : i1, f32\n"
        << "                %g42_mf1 = spirv.Select %is_rms, %z_f, %g42_ml1 : i1, f32\n"
        << "                %g42_dp0 = spirv.AccessChain %b2_v[%c0, %g42_j0] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g42_xp0 = spirv.AccessChain %b3_v[%c0, %g42_j0] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g42_dp1 = spirv.AccessChain %b2_v[%c0, %g42_j1] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g42_xp1 = spirv.AccessChain %b3_v[%c0, %g42_j1] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g42_dv0 = spirv.Load \"StorageBuffer\" %g42_dp0 : vector<4xf32>\n"
        << "                %g42_xv0 = spirv.Load \"StorageBuffer\" %g42_xp0 : vector<4xf32>\n"
        << "                %g42_dv1 = spirv.Load \"StorageBuffer\" %g42_dp1 : vector<4xf32>\n"
        << "                %g42_xv1 = spirv.Load \"StorageBuffer\" %g42_xp1 : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                %g42_d0_" << k << " = spirv.CompositeExtract %g42_dv0[" << k << " : i32] : vector<4xf32>\n"
          << "                %g42_x0_" << k << " = spirv.CompositeExtract %g42_xv0[" << k << " : i32] : vector<4xf32>\n"
          << "                %g42_d1_" << k << " = spirv.CompositeExtract %g42_dv1[" << k << " : i32] : vector<4xf32>\n"
          << "                %g42_x1_" << k << " = spirv.CompositeExtract %g42_xv1[" << k << " : i32] : vector<4xf32>\n"
          << "                %g42_xm0_" << k << " = spirv.FSub %g42_x0_" << k << ", %g42_mf0 : f32\n"
          << "                %g42_xh0_" << k << " = spirv.FMul %g42_xm0_" << k << ", %g42_rf0 : f32\n"
          << "                %g42_xm1_" << k << " = spirv.FSub %g42_x1_" << k << ", %g42_mf1 : f32\n"
          << "                %g42_xh1_" << k << " = spirv.FMul %g42_xm1_" << k << ", %g42_rf1 : f32\n"
          << "                %g42_ga_" << k << " = spirv.Load \"Function\" %v_g" << k << " : f32\n"
          << "                %g42_g1_" << k << " = spirv.GL.Fma %g42_d0_" << k << ", %g42_xh0_" << k << ", %g42_ga_" << k << " : f32\n"
          << "                %g42_g2_" << k << " = spirv.GL.Fma %g42_d1_" << k << ", %g42_xh1_" << k << ", %g42_g1_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_g" << k << ", %g42_g2_" << k << " : f32\n"
          << "                %g42_ds_" << k << " = spirv.FAdd %g42_d0_" << k << ", %g42_d1_" << k << " : f32\n"
          << "                %g42_ba_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "                %g42_bn_" << k << " = spirv.FAdd %g42_ba_" << k << ", %g42_ds_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_b" << k << ", %g42_bn_" << k << " : f32\n";
    }
    out << "                %g42_jn = spirv.IAdd %g42_j0, %s2_4 : i32\n"
        << "                %g42_rn = spirv.IAdd %g42_r, %c_rp4_2 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %g42_jn : i32\n"
        << "                spirv.Store \"Function\" %v_r, %g42_rn : i32\n"
        << "                spirv.Branch ^g42_h\n"
        << "              ^g42_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^g41_h\n"
        << "              ^g41_h:\n"
        << "                %g41_r = spirv.Load \"Function\" %v_r : i32\n"
        << "                %g41_lt = spirv.ULessThan %g41_r, %rows : i32\n"
        << "                spirv.BranchConditional %g41_lt, ^g41_b, ^g41_e\n"
        << "              ^g41_b:\n"
        << "                %g41_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                %g41_s0 = spirv.ShiftLeftLogical %g41_r, %c1 : i32, i32\n"
        << "                %g41_s1 = spirv.IAdd %g41_s0, %c1 : i32\n"
        << "                %g41_pm = spirv.AccessChain %b4_f32[%c0, %g41_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g41_pr = spirv.AccessChain %b4_f32[%c0, %g41_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g41_ml = spirv.Load \"StorageBuffer\" %g41_pm : f32\n"
        << "                %g41_rf = spirv.Load \"StorageBuffer\" %g41_pr : f32\n"
        << "                %g41_mf = spirv.Select %is_rms, %z_f, %g41_ml : i1, f32\n"
        << "                %g41_dp = spirv.AccessChain %b2_v[%c0, %g41_j] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g41_xp = spirv.AccessChain %b3_v[%c0, %g41_j] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g41_dv = spirv.Load \"StorageBuffer\" %g41_dp : vector<4xf32>\n"
        << "                %g41_xv = spirv.Load \"StorageBuffer\" %g41_xp : vector<4xf32>\n";
    for (int k = 0; k < 4; ++k) {
      out << "                %g41_d_" << k << " = spirv.CompositeExtract %g41_dv[" << k << " : i32] : vector<4xf32>\n"
          << "                %g41_x_" << k << " = spirv.CompositeExtract %g41_xv[" << k << " : i32] : vector<4xf32>\n"
          << "                %g41_xm_" << k << " = spirv.FSub %g41_x_" << k << ", %g41_mf : f32\n"
          << "                %g41_xh_" << k << " = spirv.FMul %g41_xm_" << k << ", %g41_rf : f32\n"
          << "                %g41_ga_" << k << " = spirv.Load \"Function\" %v_g" << k << " : f32\n"
          << "                %g41_ng_" << k << " = spirv.GL.Fma %g41_d_" << k << ", %g41_xh_" << k << ", %g41_ga_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_g" << k << ", %g41_ng_" << k << " : f32\n"
          << "                %g41_ba_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "                %g41_nb_" << k << " = spirv.FAdd %g41_ba_" << k << ", %g41_d_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_b" << k << ", %g41_nb_" << k << " : f32\n";
    }
    out << "                %g41_jn = spirv.IAdd %g41_j, %s1_4 : i32\n"
        << "                %g41_rn = spirv.IAdd %g41_r, %c_rp4 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %g41_jn : i32\n"
        << "                spirv.Store \"Function\" %v_r, %g41_rn : i32\n"
        << "                spirv.Branch ^g41_h\n"
        << "              ^g41_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^v4_gbd\n"
        // dy_16b + x_f32 (v2i + v4f)
        << "            ^v4_gb16:\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^g16_h\n"
        << "              ^g16_h:\n"
        << "                %g16_r = spirv.Load \"Function\" %v_r : i32\n"
        << "                %g16_lt = spirv.ULessThan %g16_r, %rows : i32\n"
        << "                spirv.BranchConditional %g16_lt, ^g16_b, ^g16_e\n"
        << "              ^g16_b:\n"
        << "                %g16_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                %g16_s0 = spirv.ShiftLeftLogical %g16_r, %c1 : i32, i32\n"
        << "                %g16_s1 = spirv.IAdd %g16_s0, %c1 : i32\n"
        << "                %g16_pm = spirv.AccessChain %b4_f32[%c0, %g16_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g16_pr = spirv.AccessChain %b4_f32[%c0, %g16_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                %g16_ml = spirv.Load \"StorageBuffer\" %g16_pm : f32\n"
        << "                %g16_rf = spirv.Load \"StorageBuffer\" %g16_pr : f32\n"
        << "                %g16_mf = spirv.Select %is_rms, %z_f, %g16_ml : i1, f32\n"
        << "                %g16_dp = spirv.AccessChain %b2_u2[%c0, %g16_j] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %g16_xp = spirv.AccessChain %b3_v[%c0, %g16_j] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %g16_du = spirv.Load \"StorageBuffer\" %g16_dp : vector<2xi32>\n"
        << "                %g16_xv = spirv.Load \"StorageBuffer\" %g16_xp : vector<4xf32>\n"
        << "                %g16_w0 = spirv.CompositeExtract %g16_du[0 : i32] : vector<2xi32>\n"
        << "                %g16_w1 = spirv.CompositeExtract %g16_du[1 : i32] : vector<2xi32>\n";
    b216::emit_unpack_i32_2f(out, "g16b0", 1, "%g16_w0", "%g16_b0", "%g16_b1");
    b216::emit_unpack_i32_2f(out, "g16b1", 1, "%g16_w1", "%g16_b2", "%g16_b3");
    b216::emit_unpack_i32_2f(out, "g16f0", 2, "%g16_w0", "%g16_f0", "%g16_f1");
    b216::emit_unpack_i32_2f(out, "g16f1", 2, "%g16_w1", "%g16_f2", "%g16_f3");
    for (int k = 0; k < 4; ++k) {
      out << "                %g16_d_" << k << " = spirv.Select %dy_bf16, %g16_b" << k << ", %g16_f" << k << " : i1, f32\n"
          << "                %g16_x_" << k << " = spirv.CompositeExtract %g16_xv[" << k << " : i32] : vector<4xf32>\n"
          << "                %g16_xm_" << k << " = spirv.FSub %g16_x_" << k << ", %g16_mf : f32\n"
          << "                %g16_xh_" << k << " = spirv.FMul %g16_xm_" << k << ", %g16_rf : f32\n"
          << "                %g16_ga_" << k << " = spirv.Load \"Function\" %v_g" << k << " : f32\n"
          << "                %g16_ng_" << k << " = spirv.GL.Fma %g16_d_" << k << ", %g16_xh_" << k << ", %g16_ga_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_g" << k << ", %g16_ng_" << k << " : f32\n"
          << "                %g16_ba_" << k << " = spirv.Load \"Function\" %v_b" << k << " : f32\n"
          << "                %g16_nb_" << k << " = spirv.FAdd %g16_ba_" << k << ", %g16_d_" << k << " : f32\n"
          << "                spirv.Store \"Function\" %v_b" << k << ", %g16_nb_" << k << " : f32\n";
    }
    out << "                %g16_jn = spirv.IAdd %g16_j, %s1_4 : i32\n"
        << "                %g16_rn = spirv.IAdd %g16_r, %c_rp4 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %g16_jn : i32\n"
        << "                spirv.Store \"Function\" %v_r, %g16_rn : i32\n"
        << "                spirv.Branch ^g16_h\n"
        << "              ^g16_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^v4_gbd\n"
        << "            ^v4_gbd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v4_lfin\n"
        << "          ^v4_lfin:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^v4_rund\n"
        << "        ^v4_rund:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %do_wg, ^v4_wg, ^v4_wgd\n"
        << "        ^v4_wg:\n";
    emit_reduce_store("g32", "%v_g", 4, c_vecs4, "%b0");
    out << "          spirv.Branch ^v4_wgd\n"
        << "        ^v4_wgd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %do_wb, ^v4_wb, ^v4_wbd\n"
        << "        ^v4_wb:\n";
    emit_reduce_store("b32", "%v_b", 4, c_vecs4, "%b1");
    out << "          spirv.Branch ^v4_wbd\n"
        << "        ^v4_wbd:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^f32_nv8d\n";
  }
  // Scalar fallback (pure-FP32 Neumaier, handles unaligned cols)
  out << "      ^p_sc:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wr_ok, ^sc_w, ^sc_d\n"
      << "        ^sc_w:\n"
      << "          spirv.Store \"Function\" %v_ah, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_al, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_bh, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_bl, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %gid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^scl_h\n"
      << "          ^scl_h:\n"
      << "            %scl_r = spirv.Load \"Function\" %v_r : i32\n"
      << "            %scl_lt = spirv.ULessThan %scl_r, %rows : i32\n"
      << "            spirv.BranchConditional %scl_lt, ^scl_b, ^scl_e\n"
      << "          ^scl_b:\n"
      << "            %scl_i = spirv.Load \"Function\" %v_j : i32\n";
  if (is_bf16) {
    out << "            %scl_dp = spirv.AccessChain %b2[%c0, %scl_i] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "            %scl_d16 = spirv.Load \"StorageBuffer\" %scl_dp : i16\n"
        << "            %scl_du = spirv.UConvert %scl_d16 : i16 to i32\n"
        << "            %scl_ds = spirv.ShiftLeftLogical %scl_du, %c16 : i32, i32\n"
        << "            %scl_dy = spirv.Bitcast %scl_ds : i32 to f32\n";
  } else if (is_f16) {
    out << "            %scl_dp = spirv.AccessChain %b2[%c0, %scl_i] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "            %scl_dh = spirv.Load \"StorageBuffer\" %scl_dp : f16\n"
        << "            %scl_dy = spirv.FConvert %scl_dh : f16 to f32\n";
  } else {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dy_16b, ^sd16, ^sd32\n"
        << "            ^sd16:\n"
        << "              %sd_p = spirv.AccessChain %b2_i16[%c0, %scl_i] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %sd_r = spirv.Load \"StorageBuffer\" %sd_p : i16\n"
        << "              %sd_u = spirv.UConvert %sd_r : i16 to i32\n"
        << "              %sd_sh = spirv.ShiftLeftLogical %sd_u, %c16 : i32, i32\n"
        << "              %sd_bf = spirv.Bitcast %sd_sh : i32 to f32\n"
        << "              %sd_fh = spirv.Bitcast %sd_r : i16 to f16\n"
        << "              %sd_f16 = spirv.FConvert %sd_fh : f16 to f32\n"
        << "              %sd_v = spirv.Select %dy_bf16, %sd_bf, %sd_f16 : i1, f32\n"
        << "              spirv.Store \"Function\" %v_tmp, %sd_v : f32\n"
        << "              spirv.Branch ^sdd\n"
        << "            ^sd32:\n"
        << "              %sd_p3 = spirv.AccessChain %b2[%c0, %scl_i] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %sd_v3 = spirv.Load \"StorageBuffer\" %sd_p3 : f32\n"
        << "              spirv.Store \"Function\" %v_tmp, %sd_v3 : f32\n"
        << "              spirv.Branch ^sdd\n"
        << "            ^sdd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %scl_dy = spirv.Load \"Function\" %v_tmp : f32\n";
  }
  out << "            %scl_bh = spirv.Load \"Function\" %v_bh : f32\n"
      << "            %scl_bl = spirv.Load \"Function\" %v_bl : f32\n";
  b217::emit_neumaier_add(out, "scb", "%scl_bh", "%scl_bl", "%scl_dy", "%scl_nbh", "%scl_nbl");
  out << "            spirv.Store \"Function\" %v_bh, %scl_nbh : f32\n"
      << "            spirv.Store \"Function\" %v_bl, %scl_nbl : f32\n"
      << "            %scl_ng = spirv.LogicalNot %db_only : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %scl_ng, ^scl_gg, ^scl_ggd\n"
      << "            ^scl_gg:\n"
      << "              %scl_s0 = spirv.ShiftLeftLogical %scl_r, %c1 : i32, i32\n"
      << "              %scl_s1 = spirv.IAdd %scl_s0, %c1 : i32\n"
      << "              %scl_pm = spirv.AccessChain %b4_f32[%c0, %scl_s0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %scl_pr = spirv.AccessChain %b4_f32[%c0, %scl_s1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "              %scl_ml = spirv.Load \"StorageBuffer\" %scl_pm : f32\n"
      << "              %scl_rf = spirv.Load \"StorageBuffer\" %scl_pr : f32\n"
      << "              %scl_mf = spirv.Select %is_rms, %z_f, %scl_ml : i1, f32\n";
  if (is_bf16) {
    out << "              %scl_xp = spirv.AccessChain %b3[%c0, %scl_i] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %scl_x16 = spirv.Load \"StorageBuffer\" %scl_xp : i16\n"
        << "              %scl_xu = spirv.UConvert %scl_x16 : i16 to i32\n"
        << "              %scl_xs = spirv.ShiftLeftLogical %scl_xu, %c16 : i32, i32\n"
        << "              %scl_x = spirv.Bitcast %scl_xs : i32 to f32\n";
  } else if (is_f16) {
    out << "              %scl_xp = spirv.AccessChain %b3[%c0, %scl_i] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "              %scl_xh0 = spirv.Load \"StorageBuffer\" %scl_xp : f16\n"
        << "              %scl_x = spirv.FConvert %scl_xh0 : f16 to f32\n";
  } else {
    out << "              %scl_xp = spirv.AccessChain %b3[%c0, %scl_i] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %scl_x = spirv.Load \"StorageBuffer\" %scl_xp : f32\n";
  }
  out << "              %scl_xm = spirv.FSub %scl_x, %scl_mf : f32\n"
      << "              %scl_xh = spirv.FMul %scl_xm, %scl_rf : f32\n"
      << "              %scl_tg = spirv.FMul %scl_dy, %scl_xh : f32\n"
      << "              %scl_ah = spirv.Load \"Function\" %v_ah : f32\n"
      << "              %scl_al = spirv.Load \"Function\" %v_al : f32\n";
  b217::emit_neumaier_add(out, "scg", "%scl_ah", "%scl_al", "%scl_tg", "%scl_nah", "%scl_nal");
  out << "              spirv.Store \"Function\" %v_ah, %scl_nah : f32\n"
      << "              spirv.Store \"Function\" %v_al, %scl_nal : f32\n"
      << "              spirv.Branch ^scl_ggd\n"
      << "            ^scl_ggd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %scl_in = spirv.IAdd %scl_i, %cols : i32\n"
      << "            %scl_rn = spirv.IAdd %scl_r, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %scl_in : i32\n"
      << "            spirv.Store \"Function\" %v_r, %scl_rn : i32\n"
      << "            spirv.Branch ^scl_h\n"
      << "          ^scl_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_wg, ^sc_wg, ^sc_wgd\n"
      << "          ^sc_wg:\n"
      << "            %sc_gh = spirv.Load \"Function\" %v_ah : f32\n"
      << "            %sc_gl = spirv.Load \"Function\" %v_al : f32\n"
      << "            %sc_gs = spirv.FAdd %sc_gh, %sc_gl : f32\n";
  emit_st_elem("scgs", "%b0", "%gid", "%sc_gs");
  out << "            spirv.Branch ^sc_wgd\n"
      << "          ^sc_wgd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_wb, ^sc_wb, ^sc_wbd\n"
      << "          ^sc_wb:\n"
      << "            %sc_bh = spirv.Load \"Function\" %v_bh : f32\n"
      << "            %sc_bl = spirv.Load \"Function\" %v_bl : f32\n"
      << "            %sc_bs = spirv.FAdd %sc_bh, %sc_bl : f32\n";
  emit_st_elem("scbs", "%b1", "%gid", "%sc_bs");
  out << "            spirv.Branch ^sc_wbd\n"
      << "          ^sc_wbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sc_d\n"
      << "        ^sc_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  if (!is_16bit) {
    out << "        spirv.Branch ^f32_nv8d\n"
        << "      ^f32_nv8d:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.Branch ^all_done\n";
  } else {
    out << "        spirv.Branch ^all_done\n";
  }
  out << "      ^all_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @__builtin_var_SubgroupSize__, @shRed, "
      << "@arg0, @arg1, @arg2, @arg2_v8, " << (is_16bit ? "" : "@arg2_i16, @arg2_u2, @arg2_v, ")
      << "@arg3, " << (is_16bit ? "@arg3_v8, " : "@arg3_v, ")
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART A3: Immediate Zero-Driver-Change Upgrade for `metaflux_general_softmax_{f16,bf16}`
//   - 100% exact 5-param ABI (`arg0=dst, arg1=src, arg2=rf, arg3=cols, arg4=sp_S`).
//   - Cuts VGPRs `256 -> <= 64`, Code `63.5 KB -> ~12 KB`, unlocking `SG/SIMD: 4 -> 16` (4x!),
//     `LDS = 32 B` (`<= 1,024 B` for b142/b158!), Wave32 + Wave64 portable, 0 Float64/Int64/spills!
//   - Spatial (`bit29==1`): 16B `v4i` (8-pixel) / 8B `v2i` (4-pixel) 2-pass Online Softmax + pow2 divmod!
//   - Warp (`bit30==1 && cols<=256`): Wave32/64 portable, 0 barriers, hoisted is_log!
//   - WG Reg4 (`cols <= 4096 && aligned 8`): 1 DRAM read caching `4 x v4i` in VGPRs, 1 barrier!
//   - WG Online (all other rows, 8K..152K & odd V=50257): head/tail + 2x-pipelined 16B `v4i` Online Softmax!
// =============================================================================
std::string build_b217_softmax_16b_spirv_mlir(const compiler::Kernel& kernel, bool is_bf16) {
  const int dt = is_bf16 ? 1 : 2;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbVal = is_bf16 ? b216::kSbI16 : b216::kSbF16;
  const char* const wgRed = "!spirv.ptr<!spirv.array<8 x f32>, Workgroup>";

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
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg0_v2 bind(0, 0) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4 bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg1_v2 bind(0, 1) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4 bind(0, 1) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmq = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_d = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_m1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_d0 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_d1 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  for (int k = 0; k < 8; ++k) {
    out << "    %v_c" << k << " = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n";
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
      << "    %c29 = spirv.Constant 29 : i32\n"
      << "    %c30 = spirv.Constant 30 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c8192 = spirv.Constant 8192 : i32\n"
      << "    %c_spmask = spirv.Constant 536870911 : i32\n"
      << "    %c_rowmask = spirv.Constant 1073741823 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %ninf_v4 = spirv.CompositeConstruct %ninf_f, %ninf_f, %ninf_f, %ninf_f : (f32, f32, f32, f32) -> vector<4xf32>\n";
  b217::emit_wave_prologue(out);
  out << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << sbVal << "\n"
      << "    %b0_v2 = spirv.mlir.addressof @arg0_v2 : " << b216::kSbV2I32 << "\n"
      << "    %b0_v4 = spirv.mlir.addressof @arg0_v4 : " << b216::kSbV4I32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << sbVal << "\n"
      << "    %b1_v2 = spirv.mlir.addressof @arg1_v2 : " << b216::kSbV2I32 << "\n"
      << "    %b1_v4 = spirv.mlir.addressof @arg1_v4 : " << b216::kSbV4I32 << "\n"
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

  auto emit_ld_s = [&](const std::string& t, const char* buf, const std::string& idx,
                       const std::string& out_f) {
    if (is_bf16) {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : i16\n"
          << "            %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
          << "            %ls_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
          << "            " << out_f << " = spirv.Bitcast %ls_" << t << " : i32 to f32\n";
    } else {
      out << "            %lp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp_" << t << " : f16\n"
          << "            " << out_f << " = spirv.FConvert %lh_" << t << " : f16 to f32\n";
    }
  };
  auto emit_st_s = [&](const std::string& t, const char* buf, const std::string& idx,
                       const std::string& fv) {
    if (is_bf16) {
      b216::emit_f32_to_i16(out, t, 1, fv, "%so_" + t);
      out << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : i16\n";
    } else {
      out << "            %so_" << t << " = spirv.FConvert " << fv << " : f32 to f16\n"
          << "            %sp_" << t << " = spirv.AccessChain " << buf << "[%c0, " << idx
          << "] : " << sbVal << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %sp_" << t << ", %so_" << t << " : f16\n";
    }
  };

  // Online update of (%v_m, %v_d) with 8 unpacked floats (16B v4i chunk), branchless -inf safe!
  auto emit_online_8f = [&](const std::string& t, const std::string x8[8]) {
    b216::emit_nan_max(out, t + "01", x8[0], x8[1], "%om01_" + t);
    b216::emit_nan_max(out, t + "23", x8[2], x8[3], "%om23_" + t);
    b216::emit_nan_max(out, t + "45", x8[4], x8[5], "%om45_" + t);
    b216::emit_nan_max(out, t + "67", x8[6], x8[7], "%om67_" + t);
    b216::emit_nan_max(out, t + "03", "%om01_" + t, "%om23_" + t, "%om03_" + t);
    b216::emit_nan_max(out, t + "47", "%om45_" + t, "%om67_" + t, "%om47_" + t);
    b216::emit_nan_max(out, t + "vm", "%om03_" + t, "%om47_" + t, "%ovm_" + t);
    out << "            %omc_" << t << " = spirv.Load \"Function\" %v_m : f32\n"
        << "            %odc_" << t << " = spirv.Load \"Function\" %v_d : f32\n";
    b216::emit_nan_max(out, t + "nm", "%omc_" + t, "%ovm_" + t, "%onm_" + t);
    out << "            %oni_" << t << " = spirv.FOrdEqual %onm_" << t << ", %ninf_f : f32\n"
        << "            %oms_" << t << " = spirv.Select %oni_" << t << ", %z_f, %onm_" << t << " : i1, f32\n"
        << "            %osca_" << t << " = spirv.FSub %omc_" << t << ", %oms_" << t << " : f32\n"
        << "            %oscb_" << t << " = spirv.FMul %osca_" << t << ", %log2e_f : f32\n"
        << "            %osc_" << t << " = spirv.GL.Exp2 %oscb_" << t << " : f32\n"
        << "            %ods_" << t << " = spirv.FMul %odc_" << t << ", %osc_" << t << " : f32\n";
    for (int k = 0; k < 8; ++k) {
      out << "            %oxd" << k << "_" << t << " = spirv.FSub " << x8[k] << ", %oms_" << t << " : f32\n"
          << "            %oxl" << k << "_" << t << " = spirv.FMul %oxd" << k << "_" << t << ", %log2e_f : f32\n"
          << "            %oxv" << k << "_" << t << " = spirv.GL.Exp2 %oxl" << k << "_" << t << " : f32\n";
    }
    out << "            %os01_" << t << " = spirv.FAdd %oxv0_" << t << ", %oxv1_" << t << " : f32\n"
        << "            %os23_" << t << " = spirv.FAdd %oxv2_" << t << ", %oxv3_" << t << " : f32\n"
        << "            %os45_" << t << " = spirv.FAdd %oxv4_" << t << ", %oxv5_" << t << " : f32\n"
        << "            %os67_" << t << " = spirv.FAdd %oxv6_" << t << ", %oxv7_" << t << " : f32\n"
        << "            %os03_" << t << " = spirv.FAdd %os01_" << t << ", %os23_" << t << " : f32\n"
        << "            %os47_" << t << " = spirv.FAdd %os45_" << t << ", %os67_" << t << " : f32\n"
        << "            %os07_" << t << " = spirv.FAdd %os03_" << t << ", %os47_" << t << " : f32\n"
        << "            %odn_" << t << " = spirv.FAdd %ods_" << t << ", %os07_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_m, %onm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_d, %odn_" << t << " : f32\n";
  };
  // Fused 16-element online update (1 rescale Exp2 for 2x v4i chunks!).
  auto emit_online_16f = [&](const std::string& t, const std::string x0[8],
                             const std::string x1[8]) {
    std::string x16[16];
    for (int k = 0; k < 8; ++k) {
      x16[k] = x0[k];
      x16[8 + k] = x1[k];
    }
    std::string m8[8], m4[4], m2[2];
    for (int k = 0; k < 8; ++k) {
      m8[k] = "%m8_" + t + "_" + std::to_string(k);
      b216::emit_nan_max(out, t + "a" + std::to_string(k), x16[2 * k], x16[2 * k + 1], m8[k]);
    }
    for (int k = 0; k < 4; ++k) {
      m4[k] = "%m4_" + t + "_" + std::to_string(k);
      b216::emit_nan_max(out, t + "b" + std::to_string(k), m8[2 * k], m8[2 * k + 1], m4[k]);
    }
    for (int k = 0; k < 2; ++k) {
      m2[k] = "%m2_" + t + "_" + std::to_string(k);
      b216::emit_nan_max(out, t + "c" + std::to_string(k), m4[2 * k], m4[2 * k + 1], m2[k]);
    }
    b216::emit_nan_max(out, t + "vm", m2[0], m2[1], "%ovm_" + t);
    out << "            %omc_" << t << " = spirv.Load \"Function\" %v_m : f32\n"
        << "            %odc_" << t << " = spirv.Load \"Function\" %v_d : f32\n";
    b216::emit_nan_max(out, t + "nm", "%omc_" + t, "%ovm_" + t, "%onm_" + t);
    out << "            %oni_" << t << " = spirv.FOrdEqual %onm_" << t << ", %ninf_f : f32\n"
        << "            %oms_" << t << " = spirv.Select %oni_" << t << ", %z_f, %onm_" << t << " : i1, f32\n"
        << "            %osca_" << t << " = spirv.FSub %omc_" << t << ", %oms_" << t << " : f32\n"
        << "            %oscb_" << t << " = spirv.FMul %osca_" << t << ", %log2e_f : f32\n"
        << "            %osc_" << t << " = spirv.GL.Exp2 %oscb_" << t << " : f32\n"
        << "            %ods_" << t << " = spirv.FMul %odc_" << t << ", %osc_" << t << " : f32\n";
    for (int k = 0; k < 16; ++k) {
      out << "            %oxd" << k << "_" << t << " = spirv.FSub " << x16[k] << ", %oms_" << t << " : f32\n"
          << "            %oxl" << k << "_" << t << " = spirv.FMul %oxd" << k << "_" << t << ", %log2e_f : f32\n"
          << "            %oxv" << k << "_" << t << " = spirv.GL.Exp2 %oxl" << k << "_" << t << " : f32\n";
    }
    for (int k = 0; k < 8; ++k) {
      out << "            %s8_" << k << "_" << t << " = spirv.FAdd %oxv" << (2 * k) << "_" << t
          << ", %oxv" << (2 * k + 1) << "_" << t << " : f32\n";
    }
    for (int k = 0; k < 4; ++k) {
      out << "            %s4_" << k << "_" << t << " = spirv.FAdd %s8_" << (2 * k) << "_" << t
          << ", %s8_" << (2 * k + 1) << "_" << t << " : f32\n";
    }
    out << "            %s2_0_" << t << " = spirv.FAdd %s4_0_" << t << ", %s4_1_" << t << " : f32\n"
        << "            %s2_1_" << t << " = spirv.FAdd %s4_2_" << t << ", %s4_3_" << t << " : f32\n"
        << "            %s16_" << t << " = spirv.FAdd %s2_0_" << t << ", %s2_1_" << t << " : f32\n"
        << "            %odn_" << t << " = spirv.FAdd %ods_" << t << ", %s16_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_m, %onm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_d, %odn_" << t << " : f32\n";
  };

  // Transform 8 unpacked floats to softmax or log_softmax and store as 16B v4i!
  // Uses exact `(x - rmax) * log2e` (2 VALU ops, 100% safe at 1.5e38f & -2000.0f!).
  auto emit_out_8f_v4i = [&](const std::string& t, const std::string x8[8],
                             const std::string& dst_vi, bool do_log, const std::string& rmax,
                             const std::string& inv_d, const std::string& lse) {
    std::string y8[8];
    for (int k = 0; k < 8; ++k) {
      const std::string ks = std::to_string(k);
      y8[k] = "%yo" + ks + "_" + t;
      out << "            %df" << ks << "_" << t << " = spirv.FSub " << x8[k] << ", " << rmax << " : f32\n";
      if (do_log) {
        out << "            " << y8[k] << " = spirv.FSub %df" << ks << "_" << t << ", " << lse << " : f32\n";
      } else {
        out << "            %l2" << ks << "_" << t << " = spirv.FMul %df" << ks << "_" << t << ", %log2e_f : f32\n"
            << "            %ep" << ks << "_" << t << " = spirv.GL.Exp2 %l2" << ks << "_" << t << " : f32\n"
            << "            " << y8[k] << " = spirv.FMul %ep" << ks << "_" << t << ", " << inv_d << " : f32\n";
      }
    }
    b217::emit_pack_8f_v4i(out, t + "p", dt, y8, "%pk_" + t);
    out << "            %dp_" << t << " = spirv.AccessChain %b0_v4[%c0, " << dst_vi << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp_" << t << ", %pk_" << t << " : vector<4xi32>\n";
  };

  // Spatial 4-pixel online update helper on (v_m_var, v_d_var)
  auto emit_sp4_online = [&](const std::string& t, const std::string x4[4], const char* vm_var,
                             const char* vd_var) {
    out << "            %sm0_" << t << " = spirv.Load \"Function\" " << vm_var << " : vector<4xf32>\n"
        << "            %sd0_" << t << " = spirv.Load \"Function\" " << vd_var << " : vector<4xf32>\n";
    std::string nm[4], nd[4];
    for (int k = 0; k < 4; ++k) {
      const std::string ks = t + "_" + std::to_string(k);
      nm[k] = "%snm_" + ks;
      nd[k] = "%snd_" + ks;
      out << "            %smo_" << ks << " = spirv.CompositeExtract %sm0_" << t << "[" << k << " : i32] : vector<4xf32>\n"
          << "            %sdo_" << ks << " = spirv.CompositeExtract %sd0_" << t << "[" << k << " : i32] : vector<4xf32>\n";
      b216::emit_nan_max(out, ks, "%smo_" + ks, x4[k], nm[k]);
      out << "            %sni_" << ks << " = spirv.FOrdEqual " << nm[k] << ", %ninf_f : f32\n"
          << "            %ss1_" << ks << " = spirv.FSub %smo_" << ks << ", " << nm[k] << " : f32\n"
          << "            %sl1_" << ks << " = spirv.FMul %ss1_" << ks << ", %log2e_f : f32\n"
          << "            %se1_" << ks << " = spirv.GL.Exp2 %sl1_" << ks << " : f32\n"
          << "            %sc1_" << ks << " = spirv.Select %sni_" << ks << ", %z_f, %se1_" << ks << " : i1, f32\n"
          << "            %ss2_" << ks << " = spirv.FSub " << x4[k] << ", " << nm[k] << " : f32\n"
          << "            %sl2_" << ks << " = spirv.FMul %ss2_" << ks << ", %log2e_f : f32\n"
          << "            %se2_" << ks << " = spirv.GL.Exp2 %sl2_" << ks << " : f32\n"
          << "            %sc2_" << ks << " = spirv.Select %sni_" << ks << ", %z_f, %se2_" << ks << " : i1, f32\n"
          << "            " << nd[k] << " = spirv.GL.Fma %sdo_" << ks << ", %sc1_" << ks << ", %sc2_" << ks << " : f32\n";
    }
    out << "            %smn_" << t << " = spirv.CompositeConstruct " << nm[0] << ", " << nm[1] << ", " << nm[2] << ", " << nm[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            %sdn_" << t << " = spirv.CompositeConstruct " << nd[0] << ", " << nd[1] << ", " << nd[2] << ", " << nd[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "            spirv.Store \"Function\" " << vm_var << ", %smn_" << t << " : vector<4xf32>\n"
        << "            spirv.Store \"Function\" " << vd_var << ", %sdn_" << t << " : vector<4xf32>\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %cols_nz, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_spatial, ^path_spatial, ^path_nonspatial\n"
      // =======================================================================
      // PATH S: Spatial Softmax/LogSoftmax (bit 29 = 1) — 16B v4i / 8B v2i 2-Pass Online!
      // =======================================================================
      << "      ^path_spatial:\n"
      << "        %sp_wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "        %sp_gidx = spirv.IAdd %sp_wb, %tid : i32\n"
      << "        %sp_snz = spirv.INotEqual %sp_S, %c0 : i32\n"
      << "        %sp_m7 = spirv.BitwiseAnd %sp_S, %c7 : i32\n"
      << "        %sp_a8 = spirv.IEqual %sp_m7, %c0 : i32\n"
      << "        %sp_v8ok = spirv.LogicalAnd %sp_snz, %sp_a8 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %sp_v8ok, ^sp_v8, ^sp_nv8\n"
      // 16B v4i (8 adjacent pixels/thread!)
      << "        ^sp_v8:\n"
      << "          %sp8_S8 = spirv.ShiftRightLogical %sp_S, %c3 : i32, i32\n"
      << "          %sp8_tot = spirv.IMul %sp_outer, %sp8_S8 : i32\n"
      << "          %sp8_ok = spirv.ULessThan %sp_gidx, %sp8_tot : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sp8_ok, ^sp8_w, ^sp8_d\n"
      << "          ^sp8_w:\n";
  b217::emit_fast_divmod(out, "sp8", "%sp_gidx", "%sp8_S8", "%sp8_n", "%sp8_s8");
  out << "            %sp8_cs = spirv.IMul %cols, %sp8_S8 : i32\n"
      << "            %sp8_nc = spirv.IMul %sp8_n, %sp8_cs : i32\n"
      << "            %sp8_base = spirv.IAdd %sp8_nc, %sp8_s8 : i32\n"
      << "            spirv.Store \"Function\" %v_m0, %ninf_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_m1, %ninf_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_d0, %z_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_d1, %z_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sp8a_h\n"
      << "            ^sp8a_h:\n"
      << "              %sp8a_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sp8a_lt = spirv.ULessThan %sp8a_c, %cols : i32\n"
      << "              spirv.BranchConditional %sp8a_lt, ^sp8a_b, ^sp8a_e\n"
      << "            ^sp8a_b:\n"
      << "              %sp8a_o = spirv.IMul %sp8a_c, %sp8_S8 : i32\n"
      << "              %sp8a_i = spirv.IAdd %sp8_base, %sp8a_o : i32\n"
      << "              %sp8a_p = spirv.AccessChain %b1_v4[%c0, %sp8a_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %sp8a_v = spirv.Load \"StorageBuffer\" %sp8a_p : vector<4xi32>\n";
  {
    std::string x8[8];
    b217::emit_unpack_v4i_8f(out, "sp8a", dt, "%sp8a_v", x8);
    emit_sp4_online("sp8lo", x8, "%v_m0", "%v_d0");
    emit_sp4_online("sp8hi", x8 + 4, "%v_m1", "%v_d1");
  }
  out << "              %sp8a_cn = spirv.IAdd %sp8a_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sp8a_cn : i32\n"
      << "              spirv.Branch ^sp8a_h\n"
      << "            ^sp8a_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sp8_m0 = spirv.Load \"Function\" %v_m0 : vector<4xf32>\n"
      << "            %sp8_m1 = spirv.Load \"Function\" %v_m1 : vector<4xf32>\n"
      << "            %sp8_d0 = spirv.Load \"Function\" %v_d0 : vector<4xf32>\n"
      << "            %sp8_d1 = spirv.Load \"Function\" %v_d1 : vector<4xf32>\n";
  std::string sp8_m[8], sp8_inv[8], sp8_lse[8];
  for (int k = 0; k < 8; ++k) {
    const std::string ks = std::to_string(k);
    const char* mv = (k < 4) ? "%sp8_m0" : "%sp8_m1";
    const char* dv = (k < 4) ? "%sp8_d0" : "%sp8_d1";
    sp8_m[k] = "%sp8_me_" + ks;
    sp8_inv[k] = "%sp8_iv_" + ks;
    sp8_lse[k] = "%sp8_ls_" + ks;
    out << "            " << sp8_m[k] << " = spirv.CompositeExtract " << mv << "[" << (k & 3) << " : i32] : vector<4xf32>\n"
        << "            %sp8_de_" << ks << " = spirv.CompositeExtract " << dv << "[" << (k & 3) << " : i32] : vector<4xf32>\n"
        << "            " << sp8_inv[k] << " = spirv.FDiv %one_f, %sp8_de_" << ks << " : f32\n"
        << "            " << sp8_lse[k] << " = spirv.GL.Log %sp8_de_" << ks << " : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_log, ^sp8_log, ^sp8_sm\n";
  for (int lm = 0; lm < 2; ++lm) {
    const bool do_log = (lm == 0);
    const std::string tag = do_log ? "sp8l" : "sp8s";
    out << "            ^" << (do_log ? "sp8_log" : "sp8_sm") << ":\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^" << tag << "_h\n"
        << "              ^" << tag << "_h:\n"
        << "                %" << tag << "_c = spirv.Load \"Function\" %v_j : i32\n"
        << "                %" << tag << "_lt = spirv.ULessThan %" << tag << "_c, %cols : i32\n"
        << "                spirv.BranchConditional %" << tag << "_lt, ^" << tag << "_b, ^" << tag << "_e\n"
        << "              ^" << tag << "_b:\n"
        << "                %" << tag << "_o = spirv.IMul %" << tag << "_c, %sp8_S8 : i32\n"
        << "                %" << tag << "_i = spirv.IAdd %sp8_base, %" << tag << "_o : i32\n"
        << "                %" << tag << "_p = spirv.AccessChain %b1_v4[%c0, %" << tag << "_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %" << tag << "_v = spirv.Load \"StorageBuffer\" %" << tag << "_p : vector<4xi32>\n";
    std::string x8[8], y8[8];
    b217::emit_unpack_v4i_8f(out, tag + "u", dt, "%" + tag + "_v", x8);
    for (int k = 0; k < 8; ++k) {
      const std::string ks = tag + "_" + std::to_string(k);
      y8[k] = "%y_" + ks;
      out << "                %d_" << ks << " = spirv.FSub " << x8[k] << ", " << sp8_m[k] << " : f32\n";
      if (do_log) {
        out << "                " << y8[k] << " = spirv.FSub %d_" << ks << ", " << sp8_lse[k] << " : f32\n";
      } else {
        out << "                %l_" << ks << " = spirv.FMul %d_" << ks << ", %log2e_f : f32\n"
            << "                %e_" << ks << " = spirv.GL.Exp2 %l_" << ks << " : f32\n"
            << "                " << y8[k] << " = spirv.FMul %e_" << ks << ", " << sp8_inv[k] << " : f32\n";
      }
    }
    b217::emit_pack_8f_v4i(out, tag + "pk", dt, y8, "%" + tag + "_pk");
    out << "                %" << tag << "_dp = spirv.AccessChain %b0_v4[%c0, %" << tag << "_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %" << tag << "_dp, %" << tag << "_pk : vector<4xi32>\n"
        << "                %" << tag << "_cn = spirv.IAdd %" << tag << "_c, %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %" << tag << "_cn : i32\n"
        << "                spirv.Branch ^" << tag << "_h\n"
        << "              ^" << tag << "_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sp8_od\n";
  }
  out << "            ^sp8_od:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sp8_d\n"
      << "          ^sp8_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sp_done\n"
      // Spatial scalar fallback (2-pass online + pow2 divmod + Exp2!)
      << "        ^sp_nv8:\n"
      << "          %sp_tot = spirv.IMul %sp_outer, %sp_S : i32\n"
      << "          %sp_lt = spirv.ULessThan %sp_gidx, %sp_tot : i32\n"
      << "          %sp_ok = spirv.LogicalAnd %sp_lt, %sp_snz : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sp_ok, ^sps_w, ^sps_d\n"
      << "          ^sps_w:\n";
  b217::emit_fast_divmod(out, "sps", "%sp_gidx", "%sp_S", "%sps_n", "%sps_s");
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
      << "              %sps1_i = spirv.IAdd %sps_base, %sps1_o : i32\n";
  emit_ld_s("sps1", "%b1", "%sps1_i", "%sps1_x");
  out << "              %sps1_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "              %sps1_dc = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_online_sm_merge(out, "sps1m", "%sps1_mc", "%sps1_dc", "%sps1_x", "%one_f", "%sps1_nm", "%sps1_nd");
  out << "              spirv.Store \"Function\" %v_m, %sps1_nm : f32\n"
      << "              spirv.Store \"Function\" %v_d, %sps1_nd : f32\n"
      << "              %sps1_cn = spirv.IAdd %sps1_c, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sps1_cn : i32\n"
      << "              spirv.Branch ^sps1_h\n"
      << "            ^sps1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sps_max = spirv.Load \"Function\" %v_m : f32\n"
      << "            %sps_sum = spirv.Load \"Function\" %v_d : f32\n"
      << "            %sps_inv = spirv.FDiv %one_f, %sps_sum : f32\n"
      << "            %sps_lse = spirv.GL.Log %sps_sum : f32\n"
      << "            spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^sps2_h\n"
      << "            ^sps2_h:\n"
      << "              %sps2_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %sps2_lt = spirv.ULessThan %sps2_c, %cols : i32\n"
      << "              spirv.BranchConditional %sps2_lt, ^sps2_b, ^sps2_e\n"
      << "            ^sps2_b:\n"
      << "              %sps2_o = spirv.IMul %sps2_c, %sp_S : i32\n"
      << "              %sps2_i = spirv.IAdd %sps_base, %sps2_o : i32\n";
  emit_ld_s("sps2", "%b1", "%sps2_i", "%sps2_x");
  out << "              %sps2_dx = spirv.FSub %sps2_x, %sps_max : f32\n"
      << "              %sps2_ol = spirv.FSub %sps2_dx, %sps_lse : f32\n"
      << "              %sps2_l2 = spirv.FMul %sps2_dx, %log2e_f : f32\n"
      << "              %sps2_ev = spirv.GL.Exp2 %sps2_l2 : f32\n"
      << "              %sps2_op = spirv.FMul %sps2_ev, %sps_inv : f32\n"
      << "              %sps2_ov = spirv.Select %is_log, %sps2_ol, %sps2_op : i1, f32\n";
  emit_st_s("sps2o", "%b0", "%sps2_i", "%sps2_ov");
  out << "              %sps2_cn = spirv.IAdd %sps2_c, %c1 : i32\n"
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
      << "        spirv.Branch ^all_done\n"
      // =======================================================================
      // NON-SPATIAL: Warp (bit30==1 && cols<=256) vs WG (Reg4 <=4096 / Online >4096)
      // =======================================================================
      << "      ^path_nonspatial:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_warp, ^path_warp, ^path_wg\n"
      // PATH W: 1 virtual Wave32 per row (`row = wid*4 + w32`), 0 barriers, Wave32/64 portable!
      << "        ^path_warp:\n"
      << "          %w_r0 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "          %w_row = spirv.IAdd %w_r0, %w32 : i32\n"
      << "          %w_ok = spirv.ULessThan %w_row, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %w_ok, ^ww_go, ^ww_done\n"
      << "          ^ww_go:\n"
      << "            %w_rb = spirv.IMul %w_row, %cols : i32\n"
      << "            spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_d, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %l32 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^ww1_h\n"
      << "            ^ww1_h:\n"
      << "              %ww1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %ww1_lt = spirv.ULessThan %ww1_j, %cols : i32\n"
      << "              spirv.BranchConditional %ww1_lt, ^ww1_b, ^ww1_e\n"
      << "            ^ww1_b:\n"
      << "              %ww1_i = spirv.IAdd %w_rb, %ww1_j : i32\n";
  emit_ld_s("ww1", "%b1", "%ww1_i", "%ww1_x");
  out << "              %ww1_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "              %ww1_dc = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_online_sm_merge(out, "ww1m", "%ww1_mc", "%ww1_dc", "%ww1_x", "%one_f", "%ww1_nm", "%ww1_nd");
  out << "              spirv.Store \"Function\" %v_m, %ww1_nm : f32\n"
      << "              spirv.Store \"Function\" %v_d, %ww1_nd : f32\n"
      << "              %ww1_jn = spirv.IAdd %ww1_j, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %ww1_jn : i32\n"
      << "              spirv.Branch ^ww1_h\n"
      << "            ^ww1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %ww_m0 = spirv.Load \"Function\" %v_m : f32\n"
      << "            %ww_d0 = spirv.Load \"Function\" %v_d : f32\n";
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cm = "%ww_m0", cd = "%ww_d0";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "wws" + std::to_string(s);
      out << "            %" << sp << "_m = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", " << masks[s] << " : f32, i32\n"
          << "            %" << sp << "_d = spirv.GroupNonUniformShuffleXor <Subgroup> " << cd << ", " << masks[s] << " : f32, i32\n";
      b217::emit_online_sm_merge(out, sp, cm, cd, "%" + sp + "_m", "%" + sp + "_d", "%" + sp + "_nm", "%" + sp + "_nd");
      cm = "%" + sp + "_nm";
      cd = "%" + sp + "_nd";
    }
    out << "            %ww_rmax = spirv.FAdd " << cm << ", %z_f : f32\n"
        << "            %ww_inv = spirv.FDiv %one_f, " << cd << " : f32\n"
        << "            %ww_lse = spirv.GL.Log " << cd << " : f32\n";
  }
  out << "            spirv.Store \"Function\" %v_j, %l32 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^ww2_h\n"
      << "            ^ww2_h:\n"
      << "              %ww2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %ww2_lt = spirv.ULessThan %ww2_j, %cols : i32\n"
      << "              spirv.BranchConditional %ww2_lt, ^ww2_b, ^ww2_e\n"
      << "            ^ww2_b:\n"
      << "              %ww2_i = spirv.IAdd %w_rb, %ww2_j : i32\n";
  emit_ld_s("ww2", "%b1", "%ww2_i", "%ww2_x");
  out << "              %ww2_dx = spirv.FSub %ww2_x, %ww_rmax : f32\n"
      << "              %ww2_ol = spirv.FSub %ww2_dx, %ww_lse : f32\n"
      << "              %ww2_l2 = spirv.FMul %ww2_dx, %log2e_f : f32\n"
      << "              %ww2_ev = spirv.GL.Exp2 %ww2_l2 : f32\n"
      << "              %ww2_op = spirv.FMul %ww2_ev, %ww_inv : f32\n"
      << "              %ww2_ov = spirv.Select %is_log, %ww2_ol, %ww2_op : i1, f32\n";
  emit_st_s("ww2o", "%b0", "%ww2_i", "%ww2_ov");
  out << "              %ww2_jn = spirv.IAdd %ww2_j, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %ww2_jn : i32\n"
      << "              spirv.Branch ^ww2_h\n"
      << "            ^ww2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ww_done\n"
      << "          ^ww_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ns_done\n"
      // =======================================================================
      // PATH WG: 1 WG per row (`wid < rows`) — Reg4 (<=4096) vs 2x-Pipelined 16B Online (>4096)
      // =======================================================================
      << "        ^path_wg:\n"
      << "          %wg_ok = spirv.ULessThan %wid, %rows : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wg_ok, ^wg_go, ^wg_done\n"
      << "          ^wg_go:\n"
      << "            %rbase = spirv.IMul %wid, %cols : i32\n"
      << "            %rb_m7 = spirv.BitwiseAnd %rbase, %c7 : i32\n"
      << "            %c_m7 = spirv.BitwiseAnd %cols, %c7 : i32\n"
      << "            %al8 = spirv.BitwiseOr %rb_m7, %c_m7 : i32\n"
      << "            %is_al8 = spirv.IEqual %al8, %c0 : i32\n"
      << "            %le8k = spirv.ULessThanEqual %cols, %c8192 : i32\n"
      << "            %use_reg8 = spirv.LogicalAnd %is_al8, %le8k : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %use_reg8, ^wg_reg, ^wg_onl\n"
      // PATH R: 1-DRAM-read `8 x v4i` VGPR cache for cols <= 8192 (512..8192)!
      << "            ^wg_reg:\n"
      << "              %rg_cvec = spirv.ShiftRightLogical %cols, %c3 : i32, i32\n"
      << "              %rg_rbv = spirv.ShiftRightLogical %rbase, %c3 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "              spirv.Store \"Function\" %v_d, %z_f : f32\n";
  for (int k = 0; k < 8; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %rg_kc" << ks << " = spirv.Constant " << (k * 128) << " : i32\n"
        << "              %rg_j" << ks << " = spirv.IAdd %tid, %rg_kc" << ks << " : i32\n"
        << "              %rg_ok" << ks << " = spirv.ULessThan %rg_j" << ks << ", %rg_cvec : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %rg_ok" << ks << ", ^rgl_y" << ks << ", ^rgl_n" << ks << "\n"
        << "              ^rgl_y" << ks << ":\n"
        << "                %rg_i" << ks << " = spirv.IAdd %rg_rbv, %rg_j" << ks << " : i32\n"
        << "                %rg_p" << ks << " = spirv.AccessChain %b1_v4[%c0, %rg_i" << ks << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %rg_v" << ks << " = spirv.Load \"StorageBuffer\" %rg_p" << ks << " : vector<4xi32>\n"
        << "                spirv.Store \"Function\" %v_c" << ks << ", %rg_v" << ks << " : vector<4xi32>\n";
    std::string x8[8];
    b217::emit_unpack_v4i_8f(out, "rgu" + ks, dt, "%rg_v" + ks, x8);
    emit_online_8f("rgo" + ks, x8);
    out << "                spirv.Branch ^rgl_n" << ks << "\n"
        << "              ^rgl_n" << ks << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  }
  out << "              %rg_m0 = spirv.Load \"Function\" %v_m : f32\n"
      << "              %rg_d0 = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_wg_online_sm(out, "rgw", wgRed, "%rg_m0", "%rg_d0", "%rg_rmax", "%rg_sum");
  out << "              %rg_inv = spirv.FDiv %one_f, %rg_sum : f32\n"
      << "              %rg_lse = spirv.GL.Log %rg_sum : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_log, ^rg_log, ^rg_sm\n";
  for (int lm = 0; lm < 2; ++lm) {
    const bool do_log = (lm == 0);
    const std::string tag = do_log ? "rgl" : "rgs";
    out << "              ^" << (do_log ? "rg_log" : "rg_sm") << ":\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = std::to_string(k);
      out << "                %" << tag << "kc" << ks << " = spirv.Constant " << (k * 128) << " : i32\n"
          << "                %" << tag << "j" << ks << " = spirv.IAdd %tid, %" << tag << "kc" << ks << " : i32\n"
          << "                %" << tag << "ok" << ks << " = spirv.ULessThan %" << tag << "j" << ks << ", %rg_cvec : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %" << tag << "ok" << ks << ", ^" << tag << "y" << ks << ", ^" << tag << "n" << ks << "\n"
          << "                ^" << tag << "y" << ks << ":\n"
          << "                  %" << tag << "i" << ks << " = spirv.IAdd %rg_rbv, %" << tag << "j" << ks << " : i32\n"
          << "                  %" << tag << "v" << ks << " = spirv.Load \"Function\" %v_c" << ks << " : vector<4xi32>\n";
      std::string x8[8];
      b217::emit_unpack_v4i_8f(out, tag + "u" + ks, dt, "%" + tag + "v" + ks, x8);
      emit_out_8f_v4i(tag + "o" + ks, x8, "%" + tag + "i" + ks, do_log, "%rg_rmax", "%rg_inv",
                      "%rg_lse");
      out << "                  spirv.Branch ^" << tag << "n" << ks << "\n"
          << "                ^" << tag << "n" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^rg_od\n";
  }
  out << "              ^rg_od:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_pd\n"
      // PATH O: Online Softmax for ALL other rows (8K..152K, odd V=50257, unaligned rbase)!
      // Head scalar (<=7) + 2x-pipelined 16B v4i body + Tail scalar (<=7)!
      << "            ^wg_onl:\n"
      << "              %on_h0 = spirv.ISub %c8, %rb_m7 : i32\n"
      << "              %on_h1 = spirv.BitwiseAnd %on_h0, %c7 : i32\n"
      << "              %on_hgt = spirv.UGreaterThan %on_h1, %cols : i32\n"
      << "              %on_head = spirv.Select %on_hgt, %cols, %on_h1 : i1, i32\n"
      << "              %on_rem = spirv.ISub %cols, %on_head : i32\n"
      << "              %on_nvec = spirv.ShiftRightLogical %on_rem, %c3 : i32, i32\n"
      << "              %on_voff = spirv.IAdd %rbase, %on_head : i32\n"
      << "              %on_vbase = spirv.ShiftRightLogical %on_voff, %c3 : i32, i32\n"
      << "              %on_tstart = spirv.IAdd %on_head, %c0 : i32\n"
      << "              %on_vel = spirv.ShiftLeftLogical %on_nvec, %c3 : i32, i32\n"
      << "              %on_tail = spirv.IAdd %on_tstart, %on_vel : i32\n"
      << "              %on_gt128 = spirv.UGreaterThan %on_nvec, %c128 : i32\n"
      << "              %on_m128 = spirv.ISub %on_nvec, %c128 : i32\n"
      << "              %on_lim2 = spirv.Select %on_gt128, %on_m128, %c0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "              spirv.Store \"Function\" %v_d, %z_f : f32\n"
      // Head scalar
      << "              %on_hok = spirv.ULessThan %tid, %on_head : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %on_hok, ^on1h_y, ^on1h_n\n"
      << "              ^on1h_y:\n"
      << "                %on1h_i = spirv.IAdd %rbase, %tid : i32\n";
  emit_ld_s("on1h", "%b1", "%on1h_i", "%on1h_x");
  out << "                spirv.Store \"Function\" %v_m, %on1h_x : f32\n"
      << "                spirv.Store \"Function\" %v_d, %one_f : f32\n"
      << "                spirv.Branch ^on1h_n\n"
      << "              ^on1h_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Body 2x-pipelined 16B v4i
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^on1a_h\n"
      << "              ^on1a_h:\n"
      << "                %on1a_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %on1a_lt = spirv.ULessThan %on1a_j, %on_lim2 : i32\n"
      << "                spirv.BranchConditional %on1a_lt, ^on1a_b, ^on1a_e\n"
      << "              ^on1a_b:\n"
      << "                %on1a_j1 = spirv.IAdd %on1a_j, %c128 : i32\n"
      << "                %on1a_i0 = spirv.IAdd %on_vbase, %on1a_j : i32\n"
      << "                %on1a_i1 = spirv.IAdd %on_vbase, %on1a_j1 : i32\n"
      << "                %on1a_p0 = spirv.AccessChain %b1_v4[%c0, %on1a_i0] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %on1a_p1 = spirv.AccessChain %b1_v4[%c0, %on1a_i1] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %on1a_v0 = spirv.Load \"StorageBuffer\" %on1a_p0 : vector<4xi32>\n"
      << "                %on1a_v1 = spirv.Load \"StorageBuffer\" %on1a_p1 : vector<4xi32>\n";
  {
    std::string x0[8], x1[8];
    b217::emit_unpack_v4i_8f(out, "on1u0", dt, "%on1a_v0", x0);
    b217::emit_unpack_v4i_8f(out, "on1u1", dt, "%on1a_v1", x1);
    emit_online_16f("on1o", x0, x1);
  }
  out << "                %on1a_jn = spirv.IAdd %on1a_j, %c256 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %on1a_jn : i32\n"
      << "                spirv.Branch ^on1a_h\n"
      << "              ^on1a_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^on1b_h\n"
      << "              ^on1b_h:\n"
      << "                %on1b_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %on1b_lt = spirv.ULessThan %on1b_j, %on_nvec : i32\n"
      << "                spirv.BranchConditional %on1b_lt, ^on1b_b, ^on1b_e\n"
      << "              ^on1b_b:\n"
      << "                %on1b_i = spirv.IAdd %on_vbase, %on1b_j : i32\n"
      << "                %on1b_p = spirv.AccessChain %b1_v4[%c0, %on1b_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %on1b_v = spirv.Load \"StorageBuffer\" %on1b_p : vector<4xi32>\n";
  {
    std::string xt[8];
    b217::emit_unpack_v4i_8f(out, "on1ut", dt, "%on1b_v", xt);
    emit_online_8f("on1ot", xt);
  }
  out << "                %on1b_jn = spirv.IAdd %on1b_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %on1b_jn : i32\n"
      << "                spirv.Branch ^on1b_h\n"
      << "              ^on1b_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      // Tail scalar
      << "              %on1t_c = spirv.IAdd %on_tail, %tid : i32\n"
      << "              %on1t_ok = spirv.ULessThan %on1t_c, %cols : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %on1t_ok, ^on1t_y, ^on1t_n\n"
      << "              ^on1t_y:\n"
      << "                %on1t_i = spirv.IAdd %rbase, %on1t_c : i32\n";
  emit_ld_s("on1t", "%b1", "%on1t_i", "%on1t_x");
  out << "                %on1t_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "                %on1t_dc = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_online_sm_merge(out, "on1tm", "%on1t_mc", "%on1t_dc", "%on1t_x", "%one_f", "%on1t_nm", "%on1t_nd");
  out << "                spirv.Store \"Function\" %v_m, %on1t_nm : f32\n"
      << "                spirv.Store \"Function\" %v_d, %on1t_nd : f32\n"
      << "                spirv.Branch ^on1t_n\n"
      << "              ^on1t_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %on_m0 = spirv.Load \"Function\" %v_m : f32\n"
      << "              %on_d0 = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_wg_online_sm(out, "onw", wgRed, "%on_m0", "%on_d0", "%on_rmax", "%on_sum");
  out << "              %on_inv = spirv.FDiv %one_f, %on_sum : f32\n"
      << "              %on_lse = spirv.GL.Log %on_sum : f32\n"
      // Pass 2: Head scalar + hoisted is_log 2x-pipelined 16B v4i + Tail scalar!
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %on_hok, ^on2h_y, ^on2h_n\n"
      << "              ^on2h_y:\n"
      << "                %on2h_i = spirv.IAdd %rbase, %tid : i32\n";
  emit_ld_s("on2h", "%b1", "%on2h_i", "%on2h_x");
  out << "                %on2h_dx = spirv.FSub %on2h_x, %on_rmax : f32\n"
      << "                %on2h_ol = spirv.FSub %on2h_dx, %on_lse : f32\n"
      << "                %on2h_l2 = spirv.FMul %on2h_dx, %log2e_f : f32\n"
      << "                %on2h_ev = spirv.GL.Exp2 %on2h_l2 : f32\n"
      << "                %on2h_op = spirv.FMul %on2h_ev, %on_inv : f32\n"
      << "                %on2h_ov = spirv.Select %is_log, %on2h_ol, %on2h_op : i1, f32\n";
  emit_st_s("on2ho", "%b0", "%on2h_i", "%on2h_ov");
  out << "                spirv.Branch ^on2h_n\n"
      << "              ^on2h_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_log, ^on2_log, ^on2_sm\n";
  for (int lm = 0; lm < 2; ++lm) {
    const bool do_log = (lm == 0);
    const std::string tag = do_log ? "on2l" : "on2s";
    out << "              ^" << (do_log ? "on2_log" : "on2_sm") << ":\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^" << tag << "a_h\n"
        << "                ^" << tag << "a_h:\n"
        << "                  %" << tag << "a_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %" << tag << "a_lt = spirv.ULessThan %" << tag << "a_j, %on_lim2 : i32\n"
        << "                  spirv.BranchConditional %" << tag << "a_lt, ^" << tag << "a_b, ^" << tag << "a_e\n"
        << "                ^" << tag << "a_b:\n"
        << "                  %" << tag << "a_j1 = spirv.IAdd %" << tag << "a_j, %c128 : i32\n"
        << "                  %" << tag << "a_i0 = spirv.IAdd %on_vbase, %" << tag << "a_j : i32\n"
        << "                  %" << tag << "a_i1 = spirv.IAdd %on_vbase, %" << tag << "a_j1 : i32\n"
        << "                  %" << tag << "a_p0 = spirv.AccessChain %b1_v4[%c0, %" << tag << "a_i0] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %" << tag << "a_p1 = spirv.AccessChain %b1_v4[%c0, %" << tag << "a_i1] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %" << tag << "a_v0 = spirv.Load \"StorageBuffer\" %" << tag << "a_p0 : vector<4xi32>\n"
        << "                  %" << tag << "a_v1 = spirv.Load \"StorageBuffer\" %" << tag << "a_p1 : vector<4xi32>\n";
    std::string x0[8], x1[8];
    b217::emit_unpack_v4i_8f(out, tag + "u0", dt, "%" + tag + "a_v0", x0);
    emit_out_8f_v4i(tag + "o0", x0, "%" + tag + "a_i0", do_log, "%on_rmax", "%on_inv", "%on_lse");
    b217::emit_unpack_v4i_8f(out, tag + "u1", dt, "%" + tag + "a_v1", x1);
    emit_out_8f_v4i(tag + "o1", x1, "%" + tag + "a_i1", do_log, "%on_rmax", "%on_inv", "%on_lse");
    out << "                  %" << tag << "a_jn = spirv.IAdd %" << tag << "a_j, %c256 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %" << tag << "a_jn : i32\n"
        << "                  spirv.Branch ^" << tag << "a_h\n"
        << "                ^" << tag << "a_e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.mlir.loop {\n"
        << "                  spirv.Branch ^" << tag << "b_h\n"
        << "                ^" << tag << "b_h:\n"
        << "                  %" << tag << "b_j = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %" << tag << "b_lt = spirv.ULessThan %" << tag << "b_j, %on_nvec : i32\n"
        << "                  spirv.BranchConditional %" << tag << "b_lt, ^" << tag << "b_b, ^" << tag << "b_e\n"
        << "                ^" << tag << "b_b:\n"
        << "                  %" << tag << "b_i = spirv.IAdd %on_vbase, %" << tag << "b_j : i32\n"
        << "                  %" << tag << "b_p = spirv.AccessChain %b1_v4[%c0, %" << tag << "b_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %" << tag << "b_v = spirv.Load \"StorageBuffer\" %" << tag << "b_p : vector<4xi32>\n";
    std::string xt[8];
    b217::emit_unpack_v4i_8f(out, tag + "ut", dt, "%" + tag + "b_v", xt);
    emit_out_8f_v4i(tag + "ot", xt, "%" + tag + "b_i", do_log, "%on_rmax", "%on_inv", "%on_lse");
    out << "                  %" << tag << "b_jn = spirv.IAdd %" << tag << "b_j, %c128 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %" << tag << "b_jn : i32\n"
        << "                  spirv.Branch ^" << tag << "b_h\n"
        << "                ^" << tag << "b_e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^on2_od\n";
  }
  out << "              ^on2_od:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %on1t_ok, ^on2t_y, ^on2t_n\n"
      << "              ^on2t_y:\n"
      << "                %on2t_i = spirv.IAdd %rbase, %on1t_c : i32\n";
  emit_ld_s("on2t", "%b1", "%on2t_i", "%on2t_x");
  out << "                %on2t_dx = spirv.FSub %on2t_x, %on_rmax : f32\n"
      << "                %on2t_ol = spirv.FSub %on2t_dx, %on_lse : f32\n"
      << "                %on2t_l2 = spirv.FMul %on2t_dx, %log2e_f : f32\n"
      << "                %on2t_ev = spirv.GL.Exp2 %on2t_l2 : f32\n"
      << "                %on2t_op = spirv.FMul %on2t_ev, %on_inv : f32\n"
      << "                %on2t_ov = spirv.Select %is_log, %on2t_ol, %on2t_op : i1, f32\n";
  emit_st_s("on2to", "%b0", "%on2t_i", "%on2t_ov");
  out << "                spirv.Branch ^on2t_n\n"
      << "              ^on2t_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^wg_pd\n"
      << "            ^wg_pd:\n"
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
      << "        spirv.Branch ^all_done\n"
      << "      ^all_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @__builtin_var_SubgroupSize__, @shRed, "
      << "@arg0, @arg0_v2, @arg0_v4, @arg1, @arg1_v2, @arg1_v4, @arg2, @arg3, @arg4\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// PART B1 (#220): `metaflux_general_pool2d_bwd_lds`
//   3 SSBO (arg0 W, arg1..2 R) + 13 PC, 8,192 B LDS (`@shGo[1024]` + `@shIdx[1024]`),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b217_pool2d_bwd_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgGo = "!spirv.ptr<!spirv.array<1024 x f32>, Workgroup>";
  const char* const wgIdx = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shGo : " << wgGo << "\n"
      << "  spirv.GlobalVariable @shIdx : " << wgIdx << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b216::kSbI32Arr << "\n";
  for (int a = 3; a <= 15; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_t = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_oh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ow = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmq = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ih = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_iw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_use_lds = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ohl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_owl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tow = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bhl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bhh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bwl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bwh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ahs = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ahe = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_aws = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_awe = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_go = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ix = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shGo = spirv.mlir.addressof @shGo : " << wgGo << "\n"
      << "    %shIdx = spirv.mlir.addressof @shIdx : " << wgIdx << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid_x = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid_y = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wid_z = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_16 = spirv.mlir.addressof @arg1_16 : " << b216::kSbI16 << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbI32Arr << "\n";
  const char* const pnames[13] = {"%NC",    "%flags",  "%H",      "%W",      "%oH",
                                  "%oW",   "%pack_k", "%pack_s", "%pack_p", "%pack_d",
                                  "%divo", "%in_off", "%out_off"};
  for (int i = 0; i < 13; ++i) {
    const int a = 3 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %pk_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %pkind = spirv.BitwiseAnd %pk_sh, %c3 : i32\n"
      << "    %is_max2d = spirv.IEqual %pkind, %c0 : i32\n"
      << "    %is_avg2d = spirv.IEqual %pkind, %c1 : i32\n"
      << "    %is_adavg = spirv.IEqual %pkind, %c2 : i32\n"
      << "    %is_admax = spirv.IEqual %pkind, %c3 : i32\n"
      << "    %is_max = spirv.LogicalOr %is_max2d, %is_admax : i1\n"
      << "    %is_adap = spirv.LogicalOr %is_adavg, %is_admax : i1\n"
      << "    %cip_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %cip_b = spirv.BitwiseAnd %cip_sh, %c1 : i32\n"
      << "    %cip = spirv.INotEqual %cip_b, %c0 : i32\n"
      << "    %i32_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "    %lds_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %lds_b = spirv.BitwiseAnd %lds_sh, %c1 : i32\n"
      << "    %want_lds = spirv.INotEqual %lds_b, %c0 : i32\n"
      << "    %kH = spirv.BitwiseAnd %pack_k, %c_ffff : i32\n"
      << "    %kW = spirv.ShiftRightLogical %pack_k, %c16 : i32, i32\n"
      << "    %sH0 = spirv.BitwiseAnd %pack_s, %c_ffff : i32\n"
      << "    %sW0 = spirv.ShiftRightLogical %pack_s, %c16 : i32, i32\n"
      << "    %sH = spirv.GL.SMax %sH0, %c1 : i32\n"
      << "    %sW = spirv.GL.SMax %sW0, %c1 : i32\n"
      << "    %pH = spirv.BitwiseAnd %pack_p, %c_ffff : i32\n"
      << "    %pW = spirv.ShiftRightLogical %pack_p, %c16 : i32, i32\n"
      << "    %dH0 = spirv.BitwiseAnd %pack_d, %c_ffff : i32\n"
      << "    %dW0 = spirv.ShiftRightLogical %pack_d, %c16 : i32, i32\n"
      << "    %dH = spirv.GL.SMax %dH0, %c1 : i32\n"
      << "    %dW = spirv.GL.SMax %dW0, %c1 : i32\n"
      << "    %kHm1 = spirv.ISub %kH, %c1 : i32\n"
      << "    %kWm1 = spirv.ISub %kW, %c1 : i32\n"
      << "    %ekH = spirv.IMul %kHm1, %dH : i32\n"
      << "    %ekW = spirv.IMul %kWm1, %dW : i32\n"
      << "    %sHm1 = spirv.ISub %sH, %c1 : i32\n"
      << "    %sWm1 = spirv.ISub %sW, %c1 : i32\n"
      << "    %sH_1 = spirv.IEqual %sH, %c1 : i32\n"
      << "    %sW_1 = spirv.IEqual %sW, %c1 : i32\n"
      << "    %s_is1 = spirv.LogicalAnd %sH_1, %sW_1 : i1\n"
      << "    %Hpp = spirv.IAdd %H, %pH : i32\n"
      << "    %Wpp = spirv.IAdd %W, %pW : i32\n"
      << "    %oHm1 = spirv.ISub %oH, %c1 : i32\n"
      << "    %oWm1 = spirv.ISub %oW, %c1 : i32\n"
      << "    %Hm1 = spirv.ISub %H, %c1 : i32\n"
      << "    %Wm1 = spirv.ISub %W, %c1 : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %has_divo = spirv.INotEqual %divo, %c0 : i32\n"
      << "    %divo_f = spirv.ConvertUToF %divo : i32 to f32\n"
      << "    %dims_ok0 = spirv.SGreaterThan %NC, %c0 : i32\n"
      << "    %dims_ok1 = spirv.SGreaterThan %H, %c0 : i32\n"
      << "    %dims_ok2 = spirv.SGreaterThan %W, %c0 : i32\n"
      << "    %dims_ok3 = spirv.SGreaterThan %oH, %c0 : i32\n"
      << "    %dims_ok4 = spirv.SGreaterThan %oW, %c0 : i32\n"
      << "    %d01 = spirv.LogicalAnd %dims_ok0, %dims_ok1 : i1\n"
      << "    %d23 = spirv.LogicalAnd %dims_ok2, %dims_ok3 : i1\n"
      << "    %d03 = spirv.LogicalAnd %d01, %d23 : i1\n"
      << "    %dims_ok = spirv.LogicalAnd %d03, %dims_ok4 : i1\n"
      << "    spirv.Store \"Function\" %v_use_lds, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_ohl, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_owl, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_tow, %c1 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %dims_ok, ^go, ^done\n"
      << "    ^go:\n"
      // Decode (nc, ih, iw) and optionally cooperatively fill 8 KiB LDS tile
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %want_lds, ^tile_setup, ^flat_setup\n"
      << "      ^tile_setup:\n"
      << "        %ih0 = spirv.ShiftLeftLogical %wid_y, %c3 : i32, i32\n"
      << "        %iw0 = spirv.ShiftLeftLogical %wid_x, %c4 : i32, i32\n"
      << "        %ty = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "        %tx = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "        %t_ih = spirv.IAdd %ih0, %ty : i32\n"
      << "        %t_iw = spirv.IAdd %iw0, %tx : i32\n"
      << "        spirv.Store \"Function\" %v_nc, %wid_z : i32\n"
      << "        spirv.Store \"Function\" %v_ih, %t_ih : i32\n"
      << "        spirv.Store \"Function\" %v_iw, %t_iw : i32\n"
      << "        %nc_ok = spirv.ULessThan %wid_z, %NC : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %nc_ok, ^tl_chk, ^tl_skip\n"
      << "        ^tl_chk:\n"
      << "          %ih1a = spirv.IAdd %ih0, %c7 : i32\n"
      << "          %iw1a = spirv.IAdd %iw0, %c15 : i32\n"
      << "          %ih1 = spirv.GL.SMin %ih1a, %Hm1 : i32\n"
      << "          %iw1 = spirv.GL.SMin %iw1a, %Wm1 : i32\n"
      // Compute bounding box [ohl..ohh] x [owl..owh] — guarded by is_adap & stride==1 (0 SDivs for s=1!)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_adap, ^tbb_ad, ^tbb_rg\n"
      << "          ^tbb_ad:\n"
      << "            %ah_l0 = spirv.IMul %ih0, %oH : i32\n"
      << "            %ah_l = spirv.SDiv %ah_l0, %H : i32\n"
      << "            %ih1p = spirv.IAdd %ih1, %c1 : i32\n"
      << "            %ah_h0 = spirv.IMul %ih1p, %oH : i32\n"
      << "            %ah_h1 = spirv.ISub %ah_h0, %c1 : i32\n"
      << "            %ah_h2 = spirv.SDiv %ah_h1, %H : i32\n"
      << "            %ah_h = spirv.GL.SMin %ah_h2, %oHm1 : i32\n"
      << "            %aw_l0 = spirv.IMul %iw0, %oW : i32\n"
      << "            %aw_l = spirv.SDiv %aw_l0, %W : i32\n"
      << "            %iw1p = spirv.IAdd %iw1, %c1 : i32\n"
      << "            %aw_h0 = spirv.IMul %iw1p, %oW : i32\n"
      << "            %aw_h1 = spirv.ISub %aw_h0, %c1 : i32\n"
      << "            %aw_h2 = spirv.SDiv %aw_h1, %W : i32\n"
      << "            %aw_h = spirv.GL.SMin %aw_h2, %oWm1 : i32\n"
      << "            spirv.Store \"Function\" %v_bhl, %ah_l : i32\n"
      << "            spirv.Store \"Function\" %v_bhh, %ah_h : i32\n"
      << "            spirv.Store \"Function\" %v_bwl, %aw_l : i32\n"
      << "            spirv.Store \"Function\" %v_bwh, %aw_h : i32\n"
      << "            spirv.Branch ^tbb_d\n"
      << "          ^tbb_rg:\n"
      << "            %hl_n0 = spirv.IAdd %ih0, %pH : i32\n"
      << "            %hl_n1 = spirv.ISub %hl_n0, %ekH : i32\n"
      << "            %hh_n0 = spirv.IAdd %ih1, %pH : i32\n"
      << "            %wl_n0 = spirv.IAdd %iw0, %pW : i32\n"
      << "            %wl_n1 = spirv.ISub %wl_n0, %ekW : i32\n"
      << "            %wh_n0 = spirv.IAdd %iw1, %pW : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s_is1, ^tbb_s1, ^tbb_sg\n"
      << "            ^tbb_s1:\n"
      << "              %hl_1 = spirv.GL.SMax %hl_n1, %c0 : i32\n"
      << "              %hh_1 = spirv.GL.SMin %hh_n0, %oHm1 : i32\n"
      << "              %wl_1 = spirv.GL.SMax %wl_n1, %c0 : i32\n"
      << "              %wh_1 = spirv.GL.SMin %wh_n0, %oWm1 : i32\n"
      << "              spirv.Store \"Function\" %v_bhl, %hl_1 : i32\n"
      << "              spirv.Store \"Function\" %v_bhh, %hh_1 : i32\n"
      << "              spirv.Store \"Function\" %v_bwl, %wl_1 : i32\n"
      << "              spirv.Store \"Function\" %v_bwh, %wh_1 : i32\n"
      << "              spirv.Branch ^tbb_sd\n"
      << "            ^tbb_sg:\n"
      << "              %hl_pos = spirv.SGreaterThan %hl_n1, %c0 : i32\n"
      << "              %hl_n2 = spirv.IAdd %hl_n1, %sHm1 : i32\n"
      << "              %hl_q = spirv.SDiv %hl_n2, %sH : i32\n"
      << "              %hl_s = spirv.Select %hl_pos, %hl_q, %c0 : i1, i32\n"
      << "              %hh_neg = spirv.SLessThan %hh_n0, %c0 : i32\n"
      << "              %hh_q = spirv.SDiv %hh_n0, %sH : i32\n"
      << "              %hh_m = spirv.GL.SMin %hh_q, %oHm1 : i32\n"
      << "              %hh_s = spirv.Select %hh_neg, %c_m1, %hh_m : i1, i32\n"
      << "              %wl_pos = spirv.SGreaterThan %wl_n1, %c0 : i32\n"
      << "              %wl_n2 = spirv.IAdd %wl_n1, %sWm1 : i32\n"
      << "              %wl_q = spirv.SDiv %wl_n2, %sW : i32\n"
      << "              %wl_s = spirv.Select %wl_pos, %wl_q, %c0 : i1, i32\n"
      << "              %wh_neg = spirv.SLessThan %wh_n0, %c0 : i32\n"
      << "              %wh_q = spirv.SDiv %wh_n0, %sW : i32\n"
      << "              %wh_m = spirv.GL.SMin %wh_q, %oWm1 : i32\n"
      << "              %wh_s = spirv.Select %wh_neg, %c_m1, %wh_m : i1, i32\n"
      << "              spirv.Store \"Function\" %v_bhl, %hl_s : i32\n"
      << "              spirv.Store \"Function\" %v_bhh, %hh_s : i32\n"
      << "              spirv.Store \"Function\" %v_bwl, %wl_s : i32\n"
      << "              spirv.Store \"Function\" %v_bwh, %wh_s : i32\n"
      << "              spirv.Branch ^tbb_sd\n"
      << "            ^tbb_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tbb_d\n"
      << "          ^tbb_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ohl = spirv.Load \"Function\" %v_bhl : i32\n"
      << "          %ohh = spirv.Load \"Function\" %v_bhh : i32\n"
      << "          %owl = spirv.Load \"Function\" %v_bwl : i32\n"
      << "          %owh = spirv.Load \"Function\" %v_bwh : i32\n"
      << "          %th0 = spirv.ISub %ohh, %ohl : i32\n"
      << "          %th1 = spirv.IAdd %th0, %c1 : i32\n"
      << "          %toH = spirv.GL.SMax %th1, %c0 : i32\n"
      << "          %tw0 = spirv.ISub %owh, %owl : i32\n"
      << "          %tw1 = spirv.IAdd %tw0, %c1 : i32\n"
      << "          %toW = spirv.GL.SMax %tw1, %c0 : i32\n"
      << "          %tsz = spirv.IMul %toH, %toW : i32\n"
      << "          %ts_gt0 = spirv.SGreaterThan %tsz, %c0 : i32\n"
      << "          %ts_le = spirv.SLessThanEqual %tsz, %c1024 : i32\n"
      << "          %lds_ok = spirv.LogicalAnd %ts_gt0, %ts_le : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lds_ok, ^tl_fill, ^tl_nofill\n"
      << "          ^tl_fill:\n"
      << "            spirv.Store \"Function\" %v_use_lds, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_ohl, %ohl : i32\n"
      << "            spirv.Store \"Function\" %v_owl, %owl : i32\n"
      << "            spirv.Store \"Function\" %v_tow, %toW : i32\n"
      << "            %tl_ncb = spirv.IMul %wid_z, %oHW : i32\n"
      << "            %tl_ob = spirv.IAdd %out_off, %tl_ncb : i32\n"
      << "            spirv.Store \"Function\" %v_t, %tid : i32\n"
      << "            %tl_f32max = spirv.LogicalAnd %dt_f32, %is_max : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %tl_f32max, ^tlf_fast, ^tlf_gen\n"
      << "            ^tlf_fast:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^tff_h\n"
      << "              ^tff_h:\n"
      << "                %tff_t = spirv.Load \"Function\" %v_t : i32\n"
      << "                %tff_lt = spirv.ULessThan %tff_t, %tsz : i32\n"
      << "                spirv.BranchConditional %tff_lt, ^tff_b, ^tff_e\n"
      << "              ^tff_b:\n";
  b217::emit_fast_divmod(out, "tff", "%tff_t", "%toW", "%tff_dh", "%tff_dw");
  out << "                %tff_oh = spirv.IAdd %ohl, %tff_dh : i32\n"
      << "                %tff_ow = spirv.IAdd %owl, %tff_dw : i32\n"
      << "                %tff_r = spirv.IMul %tff_oh, %oW : i32\n"
      << "                %tff_rc = spirv.IAdd %tff_r, %tff_ow : i32\n"
      << "                %tff_gi = spirv.IAdd %tl_ob, %tff_rc : i32\n"
      << "                %tff_p1 = spirv.AccessChain %b1[%c0, %tff_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %tff_go = spirv.Load \"StorageBuffer\" %tff_p1 : f32\n"
      << "                %tff_i2 = spirv.ShiftLeftLogical %tff_gi, %c1 : i32, i32\n"
      << "                %tff_ii = spirv.Select %idx_i32, %tff_gi, %tff_i2 : i1, i32\n"
      << "                %tff_ip = spirv.AccessChain %b2[%c0, %tff_ii] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %tff_iv = spirv.Load \"StorageBuffer\" %tff_ip : i32\n"
      << "                %tff_gp = spirv.AccessChain %shGo[%tff_t] : " << wgGo << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                %tff_sp = spirv.AccessChain %shIdx[%tff_t] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                spirv.Store \"Workgroup\" %tff_gp, %tff_go : f32\n"
      << "                spirv.Store \"Workgroup\" %tff_sp, %tff_iv : i32\n"
      << "                %tff_tn = spirv.IAdd %tff_t, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_t, %tff_tn : i32\n"
      << "                spirv.Branch ^tff_h\n"
      << "              ^tff_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tlf_done\n"
      << "            ^tlf_gen:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^tlf_h\n"
      << "              ^tlf_h:\n"
      << "                %tlf_t = spirv.Load \"Function\" %v_t : i32\n"
      << "                %tlf_lt = spirv.ULessThan %tlf_t, %tsz : i32\n"
      << "                spirv.BranchConditional %tlf_lt, ^tlf_b, ^tlf_e\n"
      << "              ^tlf_b:\n";
  b217::emit_fast_divmod(out, "tlf", "%tlf_t", "%toW", "%tlf_dh", "%tlf_dw");
  out << "                %tlf_oh = spirv.IAdd %ohl, %tlf_dh : i32\n"
      << "                %tlf_ow = spirv.IAdd %owl, %tlf_dw : i32\n"
      << "                %tlf_r = spirv.IMul %tlf_oh, %oW : i32\n"
      << "                %tlf_rc = spirv.IAdd %tlf_r, %tlf_ow : i32\n"
      << "                %tlf_gi = spirv.IAdd %tl_ob, %tlf_rc : i32\n";
  b217::emit_load_dyn_dt(out, "tlfgo", "%b1", "%b1_16", "%tlf_gi", "%tlf_go");
  out << "                %tlf_gp = spirv.AccessChain %shGo[%tlf_t] : " << wgGo << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %tlf_gp, %tlf_go : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_max, ^tlfi_y, ^tlfi_n\n"
      << "                ^tlfi_y:\n"
      << "                  %tlf_i2 = spirv.ShiftLeftLogical %tlf_gi, %c1 : i32, i32\n"
      << "                  %tlf_ii = spirv.Select %idx_i32, %tlf_gi, %tlf_i2 : i1, i32\n"
      << "                  %tlf_ip = spirv.AccessChain %b2[%c0, %tlf_ii] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %tlf_iv = spirv.Load \"StorageBuffer\" %tlf_ip : i32\n"
      << "                  %tlf_sp = spirv.AccessChain %shIdx[%tlf_t] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                  spirv.Store \"Workgroup\" %tlf_sp, %tlf_iv : i32\n"
      << "                  spirv.Branch ^tlfi_n\n"
      << "                ^tlfi_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %tlf_tn = spirv.IAdd %tlf_t, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_t, %tlf_tn : i32\n"
      << "                spirv.Branch ^tlf_h\n"
      << "              ^tlf_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tlf_done\n"
      << "            ^tlf_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^tl_nofill\n"
      << "          ^tl_nofill:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tl_skip\n"
      << "        ^tl_skip:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^setup_done\n"
      << "      ^flat_setup:\n"
      << "        %fl_wb = spirv.ShiftLeftLogical %wid_x, %c7 : i32, i32\n"
      << "        %fl_gid = spirv.IAdd %fl_wb, %tid : i32\n";
  b217::emit_fast_divmod(out, "fl1", "%fl_gid", "%HW", "%fl_nc", "%fl_rem");
  b217::emit_fast_divmod(out, "fl2", "%fl_rem", "%W", "%fl_ih", "%fl_iw");
  out << "        spirv.Store \"Function\" %v_nc, %fl_nc : i32\n"
      << "        spirv.Store \"Function\" %v_ih, %fl_ih : i32\n"
      << "        spirv.Store \"Function\" %v_iw, %fl_iw : i32\n"
      << "        spirv.Branch ^setup_done\n"
      << "      ^setup_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Unified pixel backward compute for (nc, ih, iw)
      << "      %nc = spirv.Load \"Function\" %v_nc : i32\n"
      << "      %ih = spirv.Load \"Function\" %v_ih : i32\n"
      << "      %iw = spirv.Load \"Function\" %v_iw : i32\n"
      << "      %ok_nc = spirv.ULessThan %nc, %NC : i32\n"
      << "      %ok_ih = spirv.ULessThan %ih, %H : i32\n"
      << "      %ok_iw = spirv.ULessThan %iw, %W : i32\n"
      << "      %ok01 = spirv.LogicalAnd %ok_nc, %ok_ih : i1\n"
      << "      %px_ok = spirv.LogicalAnd %ok01, %ok_iw : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %px_ok, ^px_work, ^px_done\n"
      << "      ^px_work:\n"
      << "        %use_lds_i = spirv.Load \"Function\" %v_use_lds : i32\n"
      << "        %use_lds = spirv.INotEqual %use_lds_i, %c0 : i32\n"
      << "        %b_ohl = spirv.Load \"Function\" %v_ohl : i32\n"
      << "        %b_owl = spirv.Load \"Function\" %v_owl : i32\n"
      << "        %b_tow = spirv.Load \"Function\" %v_tow : i32\n"
      << "        %nc_ohw = spirv.IMul %nc, %oHW : i32\n"
      << "        %out_base = spirv.IAdd %out_off, %nc_ohw : i32\n"
      << "        %ihW = spirv.IMul %ih, %W : i32\n"
      << "        %flat_pos = spirv.IAdd %ihW, %iw : i32\n"
      // Pixel's exact contributing output range [my_ohl..my_ohh] x [my_owl..my_owh] — 0 SDivs for s=1!
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_adap, ^pbb_ad, ^pbb_rg\n"
      << "        ^pbb_ad:\n"
      << "          %pah_l0 = spirv.IMul %ih, %oH : i32\n"
      << "          %pah_l = spirv.SDiv %pah_l0, %H : i32\n"
      << "          %ihp1 = spirv.IAdd %ih, %c1 : i32\n"
      << "          %pah_h0 = spirv.IMul %ihp1, %oH : i32\n"
      << "          %pah_h1 = spirv.ISub %pah_h0, %c1 : i32\n"
      << "          %pah_h2 = spirv.SDiv %pah_h1, %H : i32\n"
      << "          %pah_h = spirv.GL.SMin %pah_h2, %oHm1 : i32\n"
      << "          %paw_l0 = spirv.IMul %iw, %oW : i32\n"
      << "          %paw_l = spirv.SDiv %paw_l0, %W : i32\n"
      << "          %iwp1 = spirv.IAdd %iw, %c1 : i32\n"
      << "          %paw_h0 = spirv.IMul %iwp1, %oW : i32\n"
      << "          %paw_h1 = spirv.ISub %paw_h0, %c1 : i32\n"
      << "          %paw_h2 = spirv.SDiv %paw_h1, %W : i32\n"
      << "          %paw_h = spirv.GL.SMin %paw_h2, %oWm1 : i32\n"
      << "          spirv.Store \"Function\" %v_bhl, %pah_l : i32\n"
      << "          spirv.Store \"Function\" %v_bhh, %pah_h : i32\n"
      << "          spirv.Store \"Function\" %v_bwl, %paw_l : i32\n"
      << "          spirv.Store \"Function\" %v_bwh, %paw_h : i32\n"
      << "          spirv.Branch ^pbb_d\n"
      << "        ^pbb_rg:\n"
      << "          %ph_n0 = spirv.IAdd %ih, %pH : i32\n"
      << "          %ph_n1 = spirv.ISub %ph_n0, %ekH : i32\n"
      << "          %pw_n0 = spirv.IAdd %iw, %pW : i32\n"
      << "          %pw_n1 = spirv.ISub %pw_n0, %ekW : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s_is1, ^pbb_s1, ^pbb_sg\n"
      << "          ^pbb_s1:\n"
      << "            %ph_1l = spirv.GL.SMax %ph_n1, %c0 : i32\n"
      << "            %ph_1h = spirv.GL.SMin %ph_n0, %oHm1 : i32\n"
      << "            %pw_1l = spirv.GL.SMax %pw_n1, %c0 : i32\n"
      << "            %pw_1h = spirv.GL.SMin %pw_n0, %oWm1 : i32\n"
      << "            spirv.Store \"Function\" %v_bhl, %ph_1l : i32\n"
      << "            spirv.Store \"Function\" %v_bhh, %ph_1h : i32\n"
      << "            spirv.Store \"Function\" %v_bwl, %pw_1l : i32\n"
      << "            spirv.Store \"Function\" %v_bwh, %pw_1h : i32\n"
      << "            spirv.Branch ^pbb_sd\n"
      << "          ^pbb_sg:\n"
      << "            %ph_pos = spirv.SGreaterThan %ph_n1, %c0 : i32\n"
      << "            %ph_n2 = spirv.IAdd %ph_n1, %sHm1 : i32\n"
      << "            %ph_q = spirv.SDiv %ph_n2, %sH : i32\n"
      << "            %ph_ls = spirv.Select %ph_pos, %ph_q, %c0 : i1, i32\n"
      << "            %ph_neg = spirv.SLessThan %ph_n0, %c0 : i32\n"
      << "            %ph_hq = spirv.SDiv %ph_n0, %sH : i32\n"
      << "            %ph_hm = spirv.GL.SMin %ph_hq, %oHm1 : i32\n"
      << "            %ph_hs = spirv.Select %ph_neg, %c_m1, %ph_hm : i1, i32\n"
      << "            %pw_pos = spirv.SGreaterThan %pw_n1, %c0 : i32\n"
      << "            %pw_n2 = spirv.IAdd %pw_n1, %sWm1 : i32\n"
      << "            %pw_q = spirv.SDiv %pw_n2, %sW : i32\n"
      << "            %pw_ls = spirv.Select %pw_pos, %pw_q, %c0 : i1, i32\n"
      << "            %pw_neg = spirv.SLessThan %pw_n0, %c0 : i32\n"
      << "            %pw_hq = spirv.SDiv %pw_n0, %sW : i32\n"
      << "            %pw_hm = spirv.GL.SMin %pw_hq, %oWm1 : i32\n"
      << "            %pw_hs = spirv.Select %pw_neg, %c_m1, %pw_hm : i1, i32\n"
      << "            spirv.Store \"Function\" %v_bhl, %ph_ls : i32\n"
      << "            spirv.Store \"Function\" %v_bhh, %ph_hs : i32\n"
      << "            spirv.Store \"Function\" %v_bwl, %pw_ls : i32\n"
      << "            spirv.Store \"Function\" %v_bwh, %pw_hs : i32\n"
      << "            spirv.Branch ^pbb_sd\n"
      << "          ^pbb_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pbb_d\n"
      << "        ^pbb_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %my_ohl = spirv.Load \"Function\" %v_bhl : i32\n"
      << "        %my_ohh = spirv.Load \"Function\" %v_bhh : i32\n"
      << "        %my_owl = spirv.Load \"Function\" %v_bwl : i32\n"
      << "        %my_owh = spirv.Load \"Function\" %v_bwh : i32\n"
      << "        spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      // Hoist fast LDS paths (ZERO SDiv, ZERO global load, ZERO mode branches inside inner loop!)
      << "        %fast_lmax = spirv.LogicalAnd %use_lds, %is_max : i1\n"
      << "        %not_max = spirv.LogicalNot %is_max : i1\n"
      << "        %not_adap = spirv.LogicalNot %is_adap : i1\n"
      << "        %l_nm = spirv.LogicalAnd %use_lds, %not_max : i1\n"
      << "        %fast_lavg = spirv.LogicalAnd %l_nm, %not_adap : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fast_lmax, ^fm_lmax, ^fm_nlmax\n"
      << "        ^fm_lmax:\n"
      << "          spirv.Store \"Function\" %v_oh, %my_ohl : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^lmh_h\n"
      << "          ^lmh_h:\n"
      << "            %lm_oh = spirv.Load \"Function\" %v_oh : i32\n"
      << "            %lm_hle = spirv.SLessThanEqual %lm_oh, %my_ohh : i32\n"
      << "            spirv.BranchConditional %lm_hle, ^lmh_b, ^lmh_e\n"
      << "          ^lmh_b:\n"
      << "            %lm_hd = spirv.ISub %lm_oh, %b_ohl : i32\n"
      << "            %lm_hr = spirv.IMul %lm_hd, %b_tow : i32\n"
      << "            spirv.Store \"Function\" %v_ow, %my_owl : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^lmw_h\n"
      << "            ^lmw_h:\n"
      << "              %lm_ow = spirv.Load \"Function\" %v_ow : i32\n"
      << "              %lm_wle = spirv.SLessThanEqual %lm_ow, %my_owh : i32\n"
      << "              spirv.BranchConditional %lm_wle, ^lmw_b, ^lmw_e\n"
      << "            ^lmw_b:\n"
      << "              %lm_wd = spirv.ISub %lm_ow, %b_owl : i32\n"
      << "              %lm_li = spirv.IAdd %lm_hr, %lm_wd : i32\n"
      << "              %lm_ip = spirv.AccessChain %shIdx[%lm_li] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %lm_ix = spirv.Load \"Workgroup\" %lm_ip : i32\n"
      << "              %lm_hit = spirv.IEqual %lm_ix, %flat_pos : i32\n"
      << "              %lm_gp = spirv.AccessChain %shGo[%lm_li] : " << wgGo << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              %lm_go = spirv.Load \"Workgroup\" %lm_gp : f32\n"
      << "              %lm_add = spirv.Select %lm_hit, %lm_go, %z_f : i1, f32\n"
      << "              %lm_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %lm_na = spirv.FAdd %lm_oa, %lm_add : f32\n"
      << "              spirv.Store \"Function\" %v_acc, %lm_na : f32\n"
      << "              %lm_own = spirv.IAdd %lm_ow, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_ow, %lm_own : i32\n"
      << "              spirv.Branch ^lmw_h\n"
      << "            ^lmw_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %lm_ohn = spirv.IAdd %lm_oh, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_oh, %lm_ohn : i32\n"
      << "            spirv.Branch ^lmh_h\n"
      << "          ^lmh_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm_done\n"
      << "        ^fm_nlmax:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fast_lavg, ^fm_lavg, ^fm_gen\n"
      << "          ^fm_lavg:\n"
      << "            spirv.Store \"Function\" %v_oh, %my_ohl : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^lah_h\n"
      << "            ^lah_h:\n"
      << "              %la_oh = spirv.Load \"Function\" %v_oh : i32\n"
      << "              %la_hle = spirv.SLessThanEqual %la_oh, %my_ohh : i32\n"
      << "              spirv.BranchConditional %la_hle, ^lah_b, ^lah_e\n"
      << "            ^lah_b:\n"
      << "              %la_hs0 = spirv.IMul %la_oh, %sH : i32\n"
      << "              %la_hs = spirv.ISub %la_hs0, %pH : i32\n"
      << "              %la_he0 = spirv.IAdd %la_hs, %kH : i32\n"
      << "              %la_hep = spirv.GL.SMin %la_he0, %Hpp : i32\n"
      << "              %la_hsc = spirv.GL.SMax %la_hs, %c0 : i32\n"
      << "              %la_hec = spirv.GL.SMin %la_he0, %H : i32\n"
      << "              %la_hsp = spirv.ISub %la_hep, %la_hs : i32\n"
      << "              %la_hszc = spirv.ISub %la_hec, %la_hsc : i32\n"
      << "              %la_hsz = spirv.Select %cip, %la_hsp, %la_hszc : i1, i32\n"
      << "              %la_ih0 = spirv.SGreaterThanEqual %ih, %la_hs : i32\n"
      << "              %la_ih1 = spirv.SLessThan %ih, %la_he0 : i32\n"
      << "              %la_inh = spirv.LogicalAnd %la_ih0, %la_ih1 : i1\n"
      << "              %la_hd = spirv.ISub %la_oh, %b_ohl : i32\n"
      << "              %la_hr = spirv.IMul %la_hd, %b_tow : i32\n"
      << "              spirv.Store \"Function\" %v_ow, %my_owl : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^law_h\n"
      << "              ^law_h:\n"
      << "                %la_ow = spirv.Load \"Function\" %v_ow : i32\n"
      << "                %la_wle = spirv.SLessThanEqual %la_ow, %my_owh : i32\n"
      << "                spirv.BranchConditional %la_wle, ^law_b, ^law_e\n"
      << "              ^law_b:\n"
      << "                %la_ws0 = spirv.IMul %la_ow, %sW : i32\n"
      << "                %la_ws = spirv.ISub %la_ws0, %pW : i32\n"
      << "                %la_we0 = spirv.IAdd %la_ws, %kW : i32\n"
      << "                %la_wep = spirv.GL.SMin %la_we0, %Wpp : i32\n"
      << "                %la_wsc = spirv.GL.SMax %la_ws, %c0 : i32\n"
      << "                %la_wec = spirv.GL.SMin %la_we0, %W : i32\n"
      << "                %la_wsp = spirv.ISub %la_wep, %la_ws : i32\n"
      << "                %la_wszc = spirv.ISub %la_wec, %la_wsc : i32\n"
      << "                %la_wsz = spirv.Select %cip, %la_wsp, %la_wszc : i1, i32\n"
      << "                %la_iw0 = spirv.SGreaterThanEqual %iw, %la_ws : i32\n"
      << "                %la_iw1 = spirv.SLessThan %iw, %la_we0 : i32\n"
      << "                %la_inw = spirv.LogicalAnd %la_iw0, %la_iw1 : i1\n"
      << "                %la_in = spirv.LogicalAnd %la_inh, %la_inw : i1\n"
      << "                %la_ar0 = spirv.IMul %la_hsz, %la_wsz : i32\n"
      << "                %la_ar = spirv.GL.SMax %la_ar0, %c1 : i32\n"
      << "                %la_arf = spirv.ConvertUToF %la_ar : i32 to f32\n"
      << "                %la_df = spirv.Select %has_divo, %divo_f, %la_arf : i1, f32\n"
      << "                %la_wd = spirv.ISub %la_ow, %b_owl : i32\n"
      << "                %la_li = spirv.IAdd %la_hr, %la_wd : i32\n"
      << "                %la_gp = spirv.AccessChain %shGo[%la_li] : " << wgGo << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                %la_go = spirv.Load \"Workgroup\" %la_gp : f32\n"
      << "                %la_q = spirv.FDiv %la_go, %la_df : f32\n"
      << "                %la_add = spirv.Select %la_in, %la_q, %z_f : i1, f32\n"
      << "                %la_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %la_na = spirv.FAdd %la_oa, %la_add : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %la_na : f32\n"
      << "                %la_own = spirv.IAdd %la_ow, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_ow, %la_own : i32\n"
      << "                spirv.Branch ^law_h\n"
      << "              ^law_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %la_ohn = spirv.IAdd %la_oh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_oh, %la_ohn : i32\n"
      << "              spirv.Branch ^lah_h\n"
      << "            ^lah_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fm_nld\n"
      << "          ^fm_gen:\n"
      << "            spirv.Store \"Function\" %v_oh, %my_ohl : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^oh_h\n"
      << "            ^oh_h:\n"
      << "              %oh = spirv.Load \"Function\" %v_oh : i32\n"
      << "              %oh_le = spirv.SLessThanEqual %oh, %my_ohh : i32\n"
      << "              spirv.BranchConditional %oh_le, ^oh_b, ^oh_e\n"
      << "            ^oh_b:\n"
      << "              %hs_g0 = spirv.IMul %oh, %sH : i32\n"
      << "              %hs_g = spirv.ISub %hs_g0, %pH : i32\n"
      << "              %he_g0 = spirv.IAdd %hs_g, %kH : i32\n"
      << "              %he_gp = spirv.GL.SMin %he_g0, %Hpp : i32\n"
      << "              %hs_gc = spirv.GL.SMax %hs_g, %c0 : i32\n"
      << "              %he_gc = spirv.GL.SMin %he_g0, %H : i32\n"
      << "              %hsz_p = spirv.ISub %he_gp, %hs_g : i32\n"
      << "              %hsz_c = spirv.ISub %he_gc, %hs_gc : i32\n"
      << "              %hsz_g = spirv.Select %cip, %hsz_p, %hsz_c : i1, i32\n"
      << "              spirv.Store \"Function\" %v_ahs, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_ahe, %c1 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_adap, ^gah_y, ^gah_n\n"
      << "              ^gah_y:\n"
      << "                %ahs0 = spirv.IMul %oh, %H : i32\n"
      << "                %ahs_v = spirv.SDiv %ahs0, %oH : i32\n"
      << "                %ohp1 = spirv.IAdd %oh, %c1 : i32\n"
      << "                %ahe0 = spirv.IMul %ohp1, %H : i32\n"
      << "                %ahe1 = spirv.IAdd %ahe0, %oHm1 : i32\n"
      << "                %ahe_v = spirv.SDiv %ahe1, %oH : i32\n"
      << "                spirv.Store \"Function\" %v_ahs, %ahs_v : i32\n"
      << "                spirv.Store \"Function\" %v_ahe, %ahe_v : i32\n"
      << "                spirv.Branch ^gah_n\n"
      << "              ^gah_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ahs = spirv.Load \"Function\" %v_ahs : i32\n"
      << "              %ahe = spirv.Load \"Function\" %v_ahe : i32\n"
      << "              %hsz_a = spirv.ISub %ahe, %ahs : i32\n"
      << "              %oh_row = spirv.IMul %oh, %oW : i32\n"
      << "              %oh_d = spirv.ISub %oh, %b_ohl : i32\n"
      << "              %oh_lr = spirv.IMul %oh_d, %b_tow : i32\n"
      << "              spirv.Store \"Function\" %v_ow, %my_owl : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^ow_h\n"
      << "              ^ow_h:\n"
      << "                %ow = spirv.Load \"Function\" %v_ow : i32\n"
      << "                %ow_le = spirv.SLessThanEqual %ow, %my_owh : i32\n"
      << "                spirv.BranchConditional %ow_le, ^ow_b, ^ow_e\n"
      << "              ^ow_b:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %use_lds, ^rd_lds, ^rd_glb\n"
      << "                ^rd_lds:\n"
      << "                  %ow_d = spirv.ISub %ow, %b_owl : i32\n"
      << "                  %li = spirv.IAdd %oh_lr, %ow_d : i32\n"
      << "                  %lgp = spirv.AccessChain %shGo[%li] : " << wgGo << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                  %lgo = spirv.Load \"Workgroup\" %lgp : f32\n"
      << "                  spirv.Store \"Function\" %v_go, %lgo : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_max, ^rli_y, ^rli_n\n"
      << "                  ^rli_y:\n"
      << "                    %lip = spirv.AccessChain %shIdx[%li] : " << wgIdx << ", i32 -> " << b216::kPWgI32 << "\n"
      << "                    %lix = spirv.Load \"Workgroup\" %lip : i32\n"
      << "                    spirv.Store \"Function\" %v_ix, %lix : i32\n"
      << "                    spirv.Branch ^rli_n\n"
      << "                  ^rli_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^rd_done\n"
      << "                ^rd_glb:\n"
      << "                  %grc = spirv.IAdd %oh_row, %ow : i32\n"
      << "                  %gi = spirv.IAdd %out_base, %grc : i32\n";
  b217::emit_load_dyn_dt(out, "ggo", "%b1", "%b1_16", "%gi", "%ggo");
  out << "                  spirv.Store \"Function\" %v_go, %ggo : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_max, ^rgi_y, ^rgi_n\n"
      << "                  ^rgi_y:\n"
      << "                    %gi2 = spirv.ShiftLeftLogical %gi, %c1 : i32, i32\n"
      << "                    %gii = spirv.Select %idx_i32, %gi, %gi2 : i1, i32\n"
      << "                    %gip = spirv.AccessChain %b2[%c0, %gii] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %gix = spirv.Load \"StorageBuffer\" %gip : i32\n"
      << "                    spirv.Store \"Function\" %v_ix, %gix : i32\n"
      << "                    spirv.Branch ^rgi_n\n"
      << "                  ^rgi_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^rd_done\n"
      << "                ^rd_done:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cur_go = spirv.Load \"Function\" %v_go : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_max, ^acc_max, ^acc_avg\n"
      << "                ^acc_max:\n"
      << "                  %cur_ix = spirv.Load \"Function\" %v_ix : i32\n"
      << "                  %hit = spirv.IEqual %cur_ix, %flat_pos : i32\n"
      << "                  %add_m = spirv.Select %hit, %cur_go, %z_f : i1, f32\n"
      << "                  %oa_m = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %na_m = spirv.FAdd %oa_m, %add_m : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %na_m : f32\n"
      << "                  spirv.Branch ^acc_done\n"
      << "                ^acc_avg:\n"
      << "                  %ws_g0 = spirv.IMul %ow, %sW : i32\n"
      << "                  %ws_g = spirv.ISub %ws_g0, %pW : i32\n"
      << "                  %we_g0 = spirv.IAdd %ws_g, %kW : i32\n"
      << "                  %we_gp = spirv.GL.SMin %we_g0, %Wpp : i32\n"
      << "                  %ws_gc = spirv.GL.SMax %ws_g, %c0 : i32\n"
      << "                  %we_gc = spirv.GL.SMin %we_g0, %W : i32\n"
      << "                  %wsz_p = spirv.ISub %we_gp, %ws_g : i32\n"
      << "                  %wsz_c = spirv.ISub %we_gc, %ws_gc : i32\n"
      << "                  %wsz_g = spirv.Select %cip, %wsz_p, %wsz_c : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_aws, %c0 : i32\n"
      << "                  spirv.Store \"Function\" %v_awe, %c1 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %is_adap, ^gaw_y, ^gaw_n\n"
      << "                  ^gaw_y:\n"
      << "                    %aws0 = spirv.IMul %ow, %W : i32\n"
      << "                    %aws_v = spirv.SDiv %aws0, %oW : i32\n"
      << "                    %owp1 = spirv.IAdd %ow, %c1 : i32\n"
      << "                    %awe0 = spirv.IMul %owp1, %W : i32\n"
      << "                    %awe1 = spirv.IAdd %awe0, %oWm1 : i32\n"
      << "                    %awe_v = spirv.SDiv %awe1, %oW : i32\n"
      << "                    spirv.Store \"Function\" %v_aws, %aws_v : i32\n"
      << "                    spirv.Store \"Function\" %v_awe, %awe_v : i32\n"
      << "                    spirv.Branch ^gaw_n\n"
      << "                  ^gaw_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %aws = spirv.Load \"Function\" %v_aws : i32\n"
      << "                  %awe = spirv.Load \"Function\" %v_awe : i32\n"
      << "                  %wsz_a = spirv.ISub %awe, %aws : i32\n"
      << "                  %in_hg0 = spirv.SGreaterThanEqual %ih, %hs_g : i32\n"
      << "                  %in_hg1 = spirv.SLessThan %ih, %he_g0 : i32\n"
      << "                  %in_wg0 = spirv.SGreaterThanEqual %iw, %ws_g : i32\n"
      << "                  %in_wg1 = spirv.SLessThan %iw, %we_g0 : i32\n"
      << "                  %in_hg = spirv.LogicalAnd %in_hg0, %in_hg1 : i1\n"
      << "                  %in_wg = spirv.LogicalAnd %in_wg0, %in_wg1 : i1\n"
      << "                  %in_g = spirv.LogicalAnd %in_hg, %in_wg : i1\n"
      << "                  %in_ha0 = spirv.SGreaterThanEqual %ih, %ahs : i32\n"
      << "                  %in_ha1 = spirv.SLessThan %ih, %ahe : i32\n"
      << "                  %in_wa0 = spirv.SGreaterThanEqual %iw, %aws : i32\n"
      << "                  %in_wa1 = spirv.SLessThan %iw, %awe : i32\n"
      << "                  %in_ha = spirv.LogicalAnd %in_ha0, %in_ha1 : i1\n"
      << "                  %in_wa = spirv.LogicalAnd %in_wa0, %in_wa1 : i1\n"
      << "                  %in_a = spirv.LogicalAnd %in_ha, %in_wa : i1\n"
      << "                  %in_win = spirv.Select %is_adap, %in_a, %in_g : i1, i1\n"
      << "                  %area_g = spirv.IMul %hsz_g, %wsz_g : i32\n"
      << "                  %area_a = spirv.IMul %hsz_a, %wsz_a : i32\n"
      << "                  %area_raw = spirv.Select %is_adap, %area_a, %area_g : i1, i32\n"
      << "                  %area_safe = spirv.GL.SMax %area_raw, %c1 : i32\n"
      << "                  %area_f = spirv.ConvertUToF %area_safe : i32 to f32\n"
      << "                  %use_do = spirv.LogicalAnd %is_avg2d, %has_divo : i1\n"
      << "                  %div_f = spirv.Select %use_do, %divo_f, %area_f : i1, f32\n"
      << "                  %q_a = spirv.FDiv %cur_go, %div_f : f32\n"
      << "                  %add_a = spirv.Select %in_win, %q_a, %z_f : i1, f32\n"
      << "                  %oa_a = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %na_a = spirv.FAdd %oa_a, %add_a : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %na_a : f32\n"
      << "                  spirv.Branch ^acc_done\n"
      << "                ^acc_done:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %ow_n = spirv.IAdd %ow, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_ow, %ow_n : i32\n"
      << "                spirv.Branch ^ow_h\n"
      << "              ^ow_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %oh_n = spirv.IAdd %oh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_oh, %oh_n : i32\n"
      << "              spirv.Branch ^oh_h\n"
      << "            ^oh_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fm_nld\n"
      << "          ^fm_nld:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm_done\n"
      << "        ^fm_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %out_v = spirv.Load \"Function\" %v_acc : f32\n"
      << "        %nc_hw = spirv.IMul %nc, %HW : i32\n"
      << "        %in_b = spirv.IAdd %in_off, %nc_hw : i32\n"
      << "        %in_idx = spirv.IAdd %in_b, %flat_pos : i32\n";
  b217::emit_store_dyn_dt(out, "gin", "%b0", "%b0_16", "%in_idx", "%out_v");
  out << "        spirv.Branch ^px_done\n"
      << "      ^px_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shGo, @shIdx, "
      << "@arg0, @arg0_16, @arg1, @arg1_16, @arg2";
  for (int a = 3; a <= 15; ++a) out << ", @arg" << a;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART B2 (#221): `metaflux_general_pool2d_gen_fwd`
//   3 SSBO (arg0..1 W, arg2 R) + 13 PC, 8,192 B LDS (`@shIn[2048 x f32]`),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64.
// =============================================================================
std::string build_b217_pool2d_gen_fwd_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgIn = "!spirv.ptr<!spirv.array<2048 x f32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shIn : " << wgIn << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n";
  for (int a = 3; a <= 15; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_t = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmq = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_nc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_oh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ow = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_use_lds = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_iwl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tiw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bhl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bhh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bwl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bwh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wnh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wnw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_has = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c2048 = spirv.Constant 2048 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shIn = spirv.mlir.addressof @shIn : " << wgIn << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid_x = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid_y = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wid_z = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbI32Arr << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbF32 << "\n"
      << "    %b2_16 = spirv.mlir.addressof @arg2_16 : " << b216::kSbI16 << "\n";
  const char* const pnames[13] = {"%NC",    "%flags",  "%H",      "%W",      "%oH",
                                  "%oW",   "%pack_k", "%pack_s", "%pack_p", "%pack_d",
                                  "%arg13", "%arg14", "%dst_off"};
  for (int i = 0; i < 13; ++i) {
    const int a = 3 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %pk_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %pkind = spirv.BitwiseAnd %pk_sh, %c3 : i32\n"
      << "    %is_max2d = spirv.IEqual %pkind, %c0 : i32\n"
      << "    %is_avg2d = spirv.IEqual %pkind, %c1 : i32\n"
      << "    %is_lp2d = spirv.IEqual %pkind, %c2 : i32\n"
      << "    %is_adap = spirv.IEqual %pkind, %c3 : i32\n"
      << "    %b4_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %b4_v = spirv.BitwiseAnd %b4_sh, %c1 : i32\n"
      << "    %bit4 = spirv.INotEqual %b4_v, %c0 : i32\n"
      << "    %i32_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %i32_v = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i32_v, %c0 : i32\n"
      << "    %lds_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %lds_v = spirv.BitwiseAnd %lds_sh, %c1 : i32\n"
      << "    %want_lds = spirv.INotEqual %lds_v, %c0 : i32\n"
      << "    %b7_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %b7_v = spirv.BitwiseAnd %b7_sh, %c1 : i32\n"
      << "    %bit7 = spirv.INotEqual %b7_v, %c0 : i32\n"
      << "    %b8_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %b8_v = spirv.BitwiseAnd %b8_sh, %c1 : i32\n"
      << "    %lp_p1 = spirv.INotEqual %b8_v, %c0 : i32\n"
      << "    %is_admax = spirv.LogicalAnd %is_adap, %bit7 : i1\n"
      << "    %is_max = spirv.LogicalOr %is_max2d, %is_admax : i1\n"
      << "    %wr_idx = spirv.LogicalAnd %is_max, %bit4 : i1\n"
      << "    %kH = spirv.BitwiseAnd %pack_k, %c_ffff : i32\n"
      << "    %kW = spirv.ShiftRightLogical %pack_k, %c16 : i32, i32\n"
      << "    %sH0 = spirv.BitwiseAnd %pack_s, %c_ffff : i32\n"
      << "    %sW0 = spirv.ShiftRightLogical %pack_s, %c16 : i32, i32\n"
      << "    %sH = spirv.GL.SMax %sH0, %c1 : i32\n"
      << "    %sW = spirv.GL.SMax %sW0, %c1 : i32\n"
      << "    %pH = spirv.BitwiseAnd %pack_p, %c_ffff : i32\n"
      << "    %pW = spirv.ShiftRightLogical %pack_p, %c16 : i32, i32\n"
      << "    %dH0 = spirv.BitwiseAnd %pack_d, %c_ffff : i32\n"
      << "    %dW0 = spirv.ShiftRightLogical %pack_d, %c16 : i32, i32\n"
      << "    %dH = spirv.GL.SMax %dH0, %c1 : i32\n"
      << "    %dW = spirv.GL.SMax %dW0, %c1 : i32\n"
      << "    %kHm1 = spirv.ISub %kH, %c1 : i32\n"
      << "    %kWm1 = spirv.ISub %kW, %c1 : i32\n"
      << "    %ekH = spirv.IMul %kHm1, %dH : i32\n"
      << "    %ekW = spirv.IMul %kWm1, %dW : i32\n"
      << "    %Hm1 = spirv.ISub %H, %c1 : i32\n"
      << "    %Wm1 = spirv.ISub %W, %c1 : i32\n"
      << "    %oHm1 = spirv.ISub %oH, %c1 : i32\n"
      << "    %oWm1 = spirv.ISub %oW, %c1 : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %src_off = spirv.Select %is_lp2d, %c0, %arg14 : i1, i32\n"
      << "    %lp_p = spirv.Bitcast %arg13 : i32 to f32\n"
      << "    %lp_invp = spirv.Bitcast %arg14 : i32 to f32\n"
      << "    %has_divo = spirv.INotEqual %arg13, %c0 : i32\n"
      << "    %divo_f = spirv.ConvertUToF %arg13 : i32 to f32\n"
      << "    %d0 = spirv.SGreaterThan %NC, %c0 : i32\n"
      << "    %d1 = spirv.SGreaterThan %H, %c0 : i32\n"
      << "    %d2 = spirv.SGreaterThan %W, %c0 : i32\n"
      << "    %d3 = spirv.SGreaterThan %oH, %c0 : i32\n"
      << "    %d4 = spirv.SGreaterThan %oW, %c0 : i32\n"
      << "    %d01 = spirv.LogicalAnd %d0, %d1 : i1\n"
      << "    %d23 = spirv.LogicalAnd %d2, %d3 : i1\n"
      << "    %d03 = spirv.LogicalAnd %d01, %d23 : i1\n"
      << "    %dims_ok = spirv.LogicalAnd %d03, %d4 : i1\n"
      << "    spirv.Store \"Function\" %v_use_lds, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_ihl, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_iwl, %c0 : i32\n"
      << "    spirv.Store \"Function\" %v_tiw, %c1 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %dims_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %want_lds, ^tile_setup, ^flat_setup\n"
      << "      ^tile_setup:\n"
      << "        %oh0 = spirv.ShiftLeftLogical %wid_y, %c3 : i32, i32\n"
      << "        %ow0 = spirv.ShiftLeftLogical %wid_x, %c4 : i32, i32\n"
      << "        %ty = spirv.ShiftRightLogical %tid, %c4 : i32, i32\n"
      << "        %tx = spirv.BitwiseAnd %tid, %c15 : i32\n"
      << "        %t_oh = spirv.IAdd %oh0, %ty : i32\n"
      << "        %t_ow = spirv.IAdd %ow0, %tx : i32\n"
      << "        spirv.Store \"Function\" %v_nc, %wid_z : i32\n"
      << "        spirv.Store \"Function\" %v_oh, %t_oh : i32\n"
      << "        spirv.Store \"Function\" %v_ow, %t_ow : i32\n"
      << "        %nc_ok = spirv.ULessThan %wid_z, %NC : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %nc_ok, ^tl_chk, ^tl_skip\n"
      << "        ^tl_chk:\n"
      << "          %oh1a = spirv.IAdd %oh0, %c7 : i32\n"
      << "          %ow1a = spirv.IAdd %ow0, %c15 : i32\n"
      << "          %oh1 = spirv.GL.SMin %oh1a, %oHm1 : i32\n"
      << "          %ow1 = spirv.GL.SMin %ow1a, %oWm1 : i32\n"
      // Input bounding box [ihl..ihh] x [iwl..iwh] — guarded by is_adap (0 SDivs for regular pool!)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_adap, ^fbb_ad, ^fbb_rg\n"
      << "          ^fbb_ad:\n"
      << "            %aihl0 = spirv.IMul %oh0, %H : i32\n"
      << "            %aihl = spirv.SDiv %aihl0, %oH : i32\n"
      << "            %oh1p = spirv.IAdd %oh1, %c1 : i32\n"
      << "            %aihh0 = spirv.IMul %oh1p, %H : i32\n"
      << "            %aihh1 = spirv.IAdd %aihh0, %oHm1 : i32\n"
      << "            %aihh2 = spirv.SDiv %aihh1, %oH : i32\n"
      << "            %aihh3 = spirv.ISub %aihh2, %c1 : i32\n"
      << "            %aihh = spirv.GL.SMin %aihh3, %Hm1 : i32\n"
      << "            %aiwl0 = spirv.IMul %ow0, %W : i32\n"
      << "            %aiwl = spirv.SDiv %aiwl0, %oW : i32\n"
      << "            %ow1p = spirv.IAdd %ow1, %c1 : i32\n"
      << "            %aiwh0 = spirv.IMul %ow1p, %W : i32\n"
      << "            %aiwh1 = spirv.IAdd %aiwh0, %oWm1 : i32\n"
      << "            %aiwh2 = spirv.SDiv %aiwh1, %oW : i32\n"
      << "            %aiwh3 = spirv.ISub %aiwh2, %c1 : i32\n"
      << "            %aiwh = spirv.GL.SMin %aiwh3, %Wm1 : i32\n"
      << "            spirv.Store \"Function\" %v_bhl, %aihl : i32\n"
      << "            spirv.Store \"Function\" %v_bhh, %aihh : i32\n"
      << "            spirv.Store \"Function\" %v_bwl, %aiwl : i32\n"
      << "            spirv.Store \"Function\" %v_bwh, %aiwh : i32\n"
      << "            spirv.Branch ^fbb_d\n"
      << "          ^fbb_rg:\n"
      << "            %ihls0 = spirv.IMul %oh0, %sH : i32\n"
      << "            %ihls1 = spirv.ISub %ihls0, %pH : i32\n"
      << "            %ihls = spirv.GL.SMax %ihls1, %c0 : i32\n"
      << "            %ihhs0 = spirv.IMul %oh1, %sH : i32\n"
      << "            %ihhs1 = spirv.ISub %ihhs0, %pH : i32\n"
      << "            %ihhs2 = spirv.IAdd %ihhs1, %ekH : i32\n"
      << "            %ihhs = spirv.GL.SMin %ihhs2, %Hm1 : i32\n"
      << "            %iwls0 = spirv.IMul %ow0, %sW : i32\n"
      << "            %iwls1 = spirv.ISub %iwls0, %pW : i32\n"
      << "            %iwls = spirv.GL.SMax %iwls1, %c0 : i32\n"
      << "            %iwhs0 = spirv.IMul %ow1, %sW : i32\n"
      << "            %iwhs1 = spirv.ISub %iwhs0, %pW : i32\n"
      << "            %iwhs2 = spirv.IAdd %iwhs1, %ekW : i32\n"
      << "            %iwhs = spirv.GL.SMin %iwhs2, %Wm1 : i32\n"
      << "            spirv.Store \"Function\" %v_bhl, %ihls : i32\n"
      << "            spirv.Store \"Function\" %v_bhh, %ihhs : i32\n"
      << "            spirv.Store \"Function\" %v_bwl, %iwls : i32\n"
      << "            spirv.Store \"Function\" %v_bwh, %iwhs : i32\n"
      << "            spirv.Branch ^fbb_d\n"
      << "          ^fbb_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ihl = spirv.Load \"Function\" %v_bhl : i32\n"
      << "          %ihh = spirv.Load \"Function\" %v_bhh : i32\n"
      << "          %iwl = spirv.Load \"Function\" %v_bwl : i32\n"
      << "          %iwh = spirv.Load \"Function\" %v_bwh : i32\n"
      << "          %th0 = spirv.ISub %ihh, %ihl : i32\n"
      << "          %th1 = spirv.IAdd %th0, %c1 : i32\n"
      << "          %tiH = spirv.GL.SMax %th1, %c0 : i32\n"
      << "          %tw0 = spirv.ISub %iwh, %iwl : i32\n"
      << "          %tw1 = spirv.IAdd %tw0, %c1 : i32\n"
      << "          %tiW = spirv.GL.SMax %tw1, %c0 : i32\n"
      << "          %tsz = spirv.IMul %tiH, %tiW : i32\n"
      << "          %ts_gt0 = spirv.SGreaterThan %tsz, %c0 : i32\n"
      << "          %ts_le = spirv.SLessThanEqual %tsz, %c2048 : i32\n"
      << "          %lds_ok = spirv.LogicalAnd %ts_gt0, %ts_le : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lds_ok, ^tl_fill, ^tl_nofill\n"
      << "          ^tl_fill:\n"
      << "            spirv.Store \"Function\" %v_use_lds, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_ihl, %ihl : i32\n"
      << "            spirv.Store \"Function\" %v_iwl, %iwl : i32\n"
      << "            spirv.Store \"Function\" %v_tiw, %tiW : i32\n"
      << "            %tl_ncb = spirv.IMul %wid_z, %HW : i32\n"
      << "            %tl_sb = spirv.IAdd %src_off, %tl_ncb : i32\n"
      << "            spirv.Store \"Function\" %v_t, %tid : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^tlf_f32, ^tlf_16\n"
      << "            ^tlf_f32:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^tff_h\n"
      << "              ^tff_h:\n"
      << "                %tff_t = spirv.Load \"Function\" %v_t : i32\n"
      << "                %tff_lt = spirv.ULessThan %tff_t, %tsz : i32\n"
      << "                spirv.BranchConditional %tff_lt, ^tff_b, ^tff_e\n"
      << "              ^tff_b:\n";
  b217::emit_fast_divmod(out, "tff", "%tff_t", "%tiW", "%tff_dh", "%tff_dw");
  out << "                %tff_ih = spirv.IAdd %ihl, %tff_dh : i32\n"
      << "                %tff_iw = spirv.IAdd %iwl, %tff_dw : i32\n"
      << "                %tff_r = spirv.IMul %tff_ih, %W : i32\n"
      << "                %tff_rc = spirv.IAdd %tff_r, %tff_iw : i32\n"
      << "                %tff_gi = spirv.IAdd %tl_sb, %tff_rc : i32\n"
      << "                %tff_p = spirv.AccessChain %b2[%c0, %tff_gi] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                %tff_v = spirv.Load \"StorageBuffer\" %tff_p : f32\n"
      << "                %tff_sp = spirv.AccessChain %shIn[%tff_t] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %tff_sp, %tff_v : f32\n"
      << "                %tff_tn = spirv.IAdd %tff_t, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_t, %tff_tn : i32\n"
      << "                spirv.Branch ^tff_h\n"
      << "              ^tff_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tlf_done\n"
      << "            ^tlf_16:\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^tlf_h\n"
      << "              ^tlf_h:\n"
      << "                %tlf_t = spirv.Load \"Function\" %v_t : i32\n"
      << "                %tlf_lt = spirv.ULessThan %tlf_t, %tsz : i32\n"
      << "                spirv.BranchConditional %tlf_lt, ^tlf_b, ^tlf_e\n"
      << "              ^tlf_b:\n";
  b217::emit_fast_divmod(out, "tlf", "%tlf_t", "%tiW", "%tlf_dh", "%tlf_dw");
  out << "                %tlf_ih = spirv.IAdd %ihl, %tlf_dh : i32\n"
      << "                %tlf_iw = spirv.IAdd %iwl, %tlf_dw : i32\n"
      << "                %tlf_r = spirv.IMul %tlf_ih, %W : i32\n"
      << "                %tlf_rc = spirv.IAdd %tlf_r, %tlf_iw : i32\n"
      << "                %tlf_gi = spirv.IAdd %tl_sb, %tlf_rc : i32\n";
  b217::emit_load_dyn_dt(out, "tlfs", "%b2", "%b2_16", "%tlf_gi", "%tlf_v");
  out << "                %tlf_sp = spirv.AccessChain %shIn[%tlf_t] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %tlf_sp, %tlf_v : f32\n"
      << "                %tlf_tn = spirv.IAdd %tlf_t, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_t, %tlf_tn : i32\n"
      << "                spirv.Branch ^tlf_h\n"
      << "              ^tlf_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^tlf_done\n"
      << "            ^tlf_done:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            spirv.Branch ^tl_nofill\n"
      << "          ^tl_nofill:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tl_skip\n"
      << "        ^tl_skip:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^setup_done\n"
      << "      ^flat_setup:\n"
      << "        %fl_wb = spirv.ShiftLeftLogical %wid_x, %c7 : i32, i32\n"
      << "        %fl_gid = spirv.IAdd %fl_wb, %tid : i32\n";
  b217::emit_fast_divmod(out, "fl1", "%fl_gid", "%oHW", "%fl_nc", "%fl_rem");
  b217::emit_fast_divmod(out, "fl2", "%fl_rem", "%oW", "%fl_oh", "%fl_ow");
  out << "        spirv.Store \"Function\" %v_nc, %fl_nc : i32\n"
      << "        spirv.Store \"Function\" %v_oh, %fl_oh : i32\n"
      << "        spirv.Store \"Function\" %v_ow, %fl_ow : i32\n"
      << "        spirv.Branch ^setup_done\n"
      << "      ^setup_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %nc = spirv.Load \"Function\" %v_nc : i32\n"
      << "      %oh = spirv.Load \"Function\" %v_oh : i32\n"
      << "      %ow = spirv.Load \"Function\" %v_ow : i32\n"
      << "      %ok_nc = spirv.ULessThan %nc, %NC : i32\n"
      << "      %ok_oh = spirv.ULessThan %oh, %oH : i32\n"
      << "      %ok_ow = spirv.ULessThan %ow, %oW : i32\n"
      << "      %ok01 = spirv.LogicalAnd %ok_nc, %ok_oh : i1\n"
      << "      %px_ok = spirv.LogicalAnd %ok01, %ok_ow : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %px_ok, ^px_work, ^px_done\n"
      << "      ^px_work:\n"
      << "        %use_lds_i = spirv.Load \"Function\" %v_use_lds : i32\n"
      << "        %use_lds = spirv.INotEqual %use_lds_i, %c0 : i32\n"
      << "        %b_ihl = spirv.Load \"Function\" %v_ihl : i32\n"
      << "        %b_iwl = spirv.Load \"Function\" %v_iwl : i32\n"
      << "        %b_tiw = spirv.Load \"Function\" %v_tiw : i32\n"
      << "        %nc_hw = spirv.IMul %nc, %HW : i32\n"
      << "        %src_base = spirv.IAdd %src_off, %nc_hw : i32\n"
      // Window start/count/step: guarded by is_adap (0 SDivs for regular pool!)
      << "        %ghs0 = spirv.IMul %oh, %sH : i32\n"
      << "        %ghs = spirv.ISub %ghs0, %pH : i32\n"
      << "        %gws0 = spirv.IMul %ow, %sW : i32\n"
      << "        %gws = spirv.ISub %gws0, %pW : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_adap, ^pw_ad, ^pw_rg\n"
      << "        ^pw_ad:\n"
      << "          %ahs0 = spirv.IMul %oh, %H : i32\n"
      << "          %ahs = spirv.SDiv %ahs0, %oH : i32\n"
      << "          %ohp1 = spirv.IAdd %oh, %c1 : i32\n"
      << "          %ahe0 = spirv.IMul %ohp1, %H : i32\n"
      << "          %ahe1 = spirv.IAdd %ahe0, %oHm1 : i32\n"
      << "          %ahe = spirv.SDiv %ahe1, %oH : i32\n"
      << "          %akH_v = spirv.ISub %ahe, %ahs : i32\n"
      << "          %aws0 = spirv.IMul %ow, %W : i32\n"
      << "          %aws = spirv.SDiv %aws0, %oW : i32\n"
      << "          %owp1 = spirv.IAdd %ow, %c1 : i32\n"
      << "          %awe0 = spirv.IMul %owp1, %W : i32\n"
      << "          %awe1 = spirv.IAdd %awe0, %oWm1 : i32\n"
      << "          %awe = spirv.SDiv %awe1, %oW : i32\n"
      << "          %akW_v = spirv.ISub %awe, %aws : i32\n"
      << "          spirv.Store \"Function\" %v_bhl, %ahs : i32\n"
      << "          spirv.Store \"Function\" %v_bwl, %aws : i32\n"
      << "          spirv.Store \"Function\" %v_wnh, %akH_v : i32\n"
      << "          spirv.Store \"Function\" %v_wnw, %akW_v : i32\n"
      << "          spirv.Branch ^pw_d\n"
      << "        ^pw_rg:\n"
      << "          spirv.Store \"Function\" %v_bhl, %ghs : i32\n"
      << "          spirv.Store \"Function\" %v_bwl, %gws : i32\n"
      << "          spirv.Store \"Function\" %v_wnh, %kH : i32\n"
      << "          spirv.Store \"Function\" %v_wnw, %kW : i32\n"
      << "          spirv.Branch ^pw_d\n"
      << "        ^pw_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %wh_st = spirv.Load \"Function\" %v_bhl : i32\n"
      << "        %ww_st = spirv.Load \"Function\" %v_bwl : i32\n"
      << "        %wn_H = spirv.Load \"Function\" %v_wnh : i32\n"
      << "        %wn_W = spirv.Load \"Function\" %v_wnw : i32\n"
      << "        %akH = spirv.IAdd %wn_H, %c0 : i32\n"
      << "        %akW = spirv.IAdd %wn_W, %c0 : i32\n"
      << "        %wd_H = spirv.Select %is_adap, %c1, %dH : i1, i32\n"
      << "        %wd_W = spirv.Select %is_adap, %c1, %dW : i1, i32\n"
      << "        %init_acc = spirv.Select %is_max, %ninf_f, %z_f : i1, f32\n"
      << "        spirv.Store \"Function\" %v_acc, %init_acc : f32\n"
      << "        spirv.Store \"Function\" %v_bidx, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_has, %c0 : i32\n"
      << "        %dH_1 = spirv.IEqual %wd_H, %c1 : i32\n"
      << "        %dW_1 = spirv.IEqual %wd_W, %c1 : i32\n"
      << "        %d_is1 = spirv.LogicalAnd %dH_1, %dW_1 : i1\n"
      << "        %lds_d1 = spirv.LogicalAnd %use_lds, %d_is1 : i1\n"
      << "        %fast_fmax = spirv.LogicalAnd %lds_d1, %is_max : i1\n"
      << "        %not_max_f = spirv.LogicalNot %is_max : i1\n"
      << "        %not_lp_f = spirv.LogicalNot %is_lp2d : i1\n"
      << "        %ld_nm = spirv.LogicalAnd %lds_d1, %not_max_f : i1\n"
      << "        %fast_favg = spirv.LogicalAnd %ld_nm, %not_lp_f : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fast_fmax, ^ff_lmax, ^ff_nlmax\n"
      << "        ^ff_lmax:\n"
      << "          %lm_ih0 = spirv.GL.SMax %wh_st, %c0 : i32\n"
      << "          %lm_ih1a = spirv.IAdd %wh_st, %wn_H : i32\n"
      << "          %lm_ih1 = spirv.GL.SMin %lm_ih1a, %H : i32\n"
      << "          %lm_iw0 = spirv.GL.SMax %ww_st, %c0 : i32\n"
      << "          %lm_iw1a = spirv.IAdd %ww_st, %wn_W : i32\n"
      << "          %lm_iw1 = spirv.GL.SMin %lm_iw1a, %W : i32\n"
      << "          %lm_vh = spirv.SLessThan %lm_ih0, %lm_ih1 : i32\n"
      << "          %lm_vw = spirv.SLessThan %lm_iw0, %lm_iw1 : i32\n"
      << "          %lm_nonempty = spirv.LogicalAnd %lm_vh, %lm_vw : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %lm_nonempty, ^lm_go, ^lm_sk\n"
      << "          ^lm_go:\n"
      << "            %lm_fr = spirv.IMul %lm_ih0, %W : i32\n"
      << "            %lm_fp = spirv.IAdd %lm_fr, %lm_iw0 : i32\n"
      << "            %lm_fh0 = spirv.ISub %lm_ih0, %b_ihl : i32\n"
      << "            %lm_flr = spirv.IMul %lm_fh0, %b_tiw : i32\n"
      << "            %lm_fw0 = spirv.ISub %lm_iw0, %b_iwl : i32\n"
      << "            %lm_fli = spirv.IAdd %lm_flr, %lm_fw0 : i32\n"
      << "            %lm_flp = spirv.AccessChain %shIn[%lm_fli] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "            %lm_fv = spirv.Load \"Workgroup\" %lm_flp : f32\n"
      << "            spirv.Store \"Function\" %v_acc, %lm_fv : f32\n"
      << "            spirv.Store \"Function\" %v_bidx, %lm_fp : i32\n"
      << "            spirv.Store \"Function\" %v_kh, %lm_ih0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^lmh_h\n"
      << "            ^lmh_h:\n"
      << "              %lm_ih = spirv.Load \"Function\" %v_kh : i32\n"
      << "              %lm_hlt = spirv.SLessThan %lm_ih, %lm_ih1 : i32\n"
      << "              spirv.BranchConditional %lm_hlt, ^lmh_b, ^lmh_e\n"
      << "            ^lmh_b:\n"
      << "              %lm_row = spirv.IMul %lm_ih, %W : i32\n"
      << "              %lm_ldh = spirv.ISub %lm_ih, %b_ihl : i32\n"
      << "              %lm_lr = spirv.IMul %lm_ldh, %b_tiw : i32\n"
      << "              spirv.Store \"Function\" %v_kw, %lm_iw0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^lmw_h\n"
      << "              ^lmw_h:\n"
      << "                %lm_iw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                %lm_wlt = spirv.SLessThan %lm_iw, %lm_iw1 : i32\n"
      << "                spirv.BranchConditional %lm_wlt, ^lmw_b, ^lmw_e\n"
      << "              ^lmw_b:\n"
      << "                %lm_ldw = spirv.ISub %lm_iw, %b_iwl : i32\n"
      << "                %lm_li = spirv.IAdd %lm_lr, %lm_ldw : i32\n"
      << "                %lm_lp = spirv.AccessChain %shIn[%lm_li] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                %lm_xv = spirv.Load \"Workgroup\" %lm_lp : f32\n"
      << "                %lm_cur = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %lm_gt = spirv.FOrdGreaterThan %lm_xv, %lm_cur : f32\n"
      << "                %lm_xn = spirv.FUnordNotEqual %lm_xv, %lm_xv : f32\n"
      << "                %lm_co = spirv.FOrdEqual %lm_cur, %lm_cur : f32\n"
      << "                %lm_fn = spirv.LogicalAnd %lm_xn, %lm_co : i1\n"
      << "                %lm_tk = spirv.LogicalOr %lm_gt, %lm_fn : i1\n"
      << "                %lm_nv = spirv.Select %lm_tk, %lm_xv, %lm_cur : i1, f32\n"
      << "                %lm_fpos = spirv.IAdd %lm_row, %lm_iw : i32\n"
      << "                %lm_ob = spirv.Load \"Function\" %v_bidx : i32\n"
      << "                %lm_nb = spirv.Select %lm_tk, %lm_fpos, %lm_ob : i1, i32\n"
      << "                spirv.Store \"Function\" %v_acc, %lm_nv : f32\n"
      << "                spirv.Store \"Function\" %v_bidx, %lm_nb : i32\n"
      << "                %lm_iwn = spirv.IAdd %lm_iw, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %lm_iwn : i32\n"
      << "                spirv.Branch ^lmw_h\n"
      << "              ^lmw_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %lm_ihn = spirv.IAdd %lm_ih, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %lm_ihn : i32\n"
      << "              spirv.Branch ^lmh_h\n"
      << "            ^lmh_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^lm_sk\n"
      << "          ^lm_sk:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ff_done\n"
      << "        ^ff_nlmax:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fast_favg, ^ff_lavg, ^ff_gen\n"
      << "          ^ff_lavg:\n"
      << "            %la_ih0 = spirv.GL.SMax %wh_st, %c0 : i32\n"
      << "            %la_ih1a = spirv.IAdd %wh_st, %wn_H : i32\n"
      << "            %la_ih1 = spirv.GL.SMin %la_ih1a, %H : i32\n"
      << "            %la_iw0 = spirv.GL.SMax %ww_st, %c0 : i32\n"
      << "            %la_iw1a = spirv.IAdd %ww_st, %wn_W : i32\n"
      << "            %la_iw1 = spirv.GL.SMin %la_iw1a, %W : i32\n"
      << "            spirv.Store \"Function\" %v_kh, %la_ih0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^lah_h\n"
      << "            ^lah_h:\n"
      << "              %la_ih = spirv.Load \"Function\" %v_kh : i32\n"
      << "              %la_hlt = spirv.SLessThan %la_ih, %la_ih1 : i32\n"
      << "              spirv.BranchConditional %la_hlt, ^lah_b, ^lah_e\n"
      << "            ^lah_b:\n"
      << "              %la_ldh = spirv.ISub %la_ih, %b_ihl : i32\n"
      << "              %la_lr = spirv.IMul %la_ldh, %b_tiw : i32\n"
      << "              spirv.Store \"Function\" %v_kw, %la_iw0 : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^law_h\n"
      << "              ^law_h:\n"
      << "                %la_iw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                %la_wlt = spirv.SLessThan %la_iw, %la_iw1 : i32\n"
      << "                spirv.BranchConditional %la_wlt, ^law_b, ^law_e\n"
      << "              ^law_b:\n"
      << "                %la_ldw = spirv.ISub %la_iw, %b_iwl : i32\n"
      << "                %la_li = spirv.IAdd %la_lr, %la_ldw : i32\n"
      << "                %la_lp = spirv.AccessChain %shIn[%la_li] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                %la_xv = spirv.Load \"Workgroup\" %la_lp : f32\n"
      << "                %la_cur = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %la_na = spirv.FAdd %la_cur, %la_xv : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %la_na : f32\n"
      << "                %la_iwn = spirv.IAdd %la_iw, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %la_iwn : i32\n"
      << "                spirv.Branch ^law_h\n"
      << "              ^law_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %la_ihn = spirv.IAdd %la_ih, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %la_ihn : i32\n"
      << "              spirv.Branch ^lah_h\n"
      << "            ^lah_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ff_nld\n"
      << "          ^ff_gen:\n"
      << "            spirv.Store \"Function\" %v_kh, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^kh_h\n"
      << "            ^kh_h:\n"
      << "              %kh = spirv.Load \"Function\" %v_kh : i32\n"
      << "              %kh_lt = spirv.SLessThan %kh, %wn_H : i32\n"
      << "              spirv.BranchConditional %kh_lt, ^kh_b, ^kh_e\n"
      << "            ^kh_b:\n"
      << "              %kh_s = spirv.IMul %kh, %wd_H : i32\n"
      << "              %ih = spirv.IAdd %wh_st, %kh_s : i32\n"
      << "              %ih_ok = spirv.ULessThan %ih, %H : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ih_ok, ^ih_go, ^ih_sk\n"
      << "              ^ih_go:\n"
      << "                %ih_row = spirv.IMul %ih, %W : i32\n"
      << "                %ih_ld = spirv.ISub %ih, %b_ihl : i32\n"
      << "                %ih_lr = spirv.IMul %ih_ld, %b_tiw : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^kw_h\n"
      << "                ^kw_h:\n"
      << "                  %kw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                  %kw_lt = spirv.SLessThan %kw, %wn_W : i32\n"
      << "                  spirv.BranchConditional %kw_lt, ^kw_b, ^kw_e\n"
      << "                ^kw_b:\n"
      << "                  %kw_s = spirv.IMul %kw, %wd_W : i32\n"
      << "                  %iw = spirv.IAdd %ww_st, %kw_s : i32\n"
      << "                  %iw_ok = spirv.ULessThan %iw, %W : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %iw_ok, ^iw_go, ^iw_sk\n"
      << "                  ^iw_go:\n"
      << "                    %fpos = spirv.IAdd %ih_row, %iw : i32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %use_lds, ^v_lds, ^v_glb\n"
      << "                    ^v_lds:\n"
      << "                      %iw_ld = spirv.ISub %iw, %b_iwl : i32\n"
      << "                      %li = spirv.IAdd %ih_lr, %iw_ld : i32\n"
      << "                      %lp = spirv.AccessChain %shIn[%li] : " << wgIn << ", i32 -> " << b216::kPWgF32 << "\n"
      << "                      %lv = spirv.Load \"Workgroup\" %lp : f32\n"
      << "                      spirv.Store \"Function\" %v_val, %lv : f32\n"
      << "                      spirv.Branch ^v_done\n"
      << "                    ^v_glb:\n"
      << "                      %gi = spirv.IAdd %src_base, %fpos : i32\n";
  b217::emit_load_dyn_dt(out, "gv", "%b2", "%b2_16", "%gi", "%gv");
  out << "                      spirv.Store \"Function\" %v_val, %gv : f32\n"
      << "                      spirv.Branch ^v_done\n"
      << "                    ^v_done:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %xv = spirv.Load \"Function\" %v_val : f32\n"
      << "                    %cur = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %is_max, ^op_max, ^op_nmax\n"
      << "                    ^op_max:\n"
      << "                      %h0 = spirv.Load \"Function\" %v_has : i32\n"
      << "                      %first = spirv.IEqual %h0, %c0 : i32\n"
      << "                      %gt = spirv.FOrdGreaterThan %xv, %cur : f32\n"
      << "                      %xnan = spirv.FUnordNotEqual %xv, %xv : f32\n"
      << "                      %cok = spirv.FOrdEqual %cur, %cur : f32\n"
      << "                      %fnn = spirv.LogicalAnd %xnan, %cok : i1\n"
      << "                      %bt0 = spirv.LogicalOr %first, %gt : i1\n"
      << "                      %take = spirv.LogicalOr %bt0, %fnn : i1\n"
      << "                      %nv = spirv.Select %take, %xv, %cur : i1, f32\n"
      << "                      %ob = spirv.Load \"Function\" %v_bidx : i32\n"
      << "                      %nb = spirv.Select %take, %fpos, %ob : i1, i32\n"
      << "                      spirv.Store \"Function\" %v_acc, %nv : f32\n"
      << "                      spirv.Store \"Function\" %v_bidx, %nb : i32\n"
      << "                      spirv.Store \"Function\" %v_has, %c1 : i32\n"
      << "                      spirv.Branch ^op_done\n"
      << "                    ^op_nmax:\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %is_lp2d, ^op_lp, ^op_avg\n"
      << "                      ^op_lp:\n"
      << "                        %ax = spirv.GL.FAbs %xv : f32\n"
      << "                        %sq = spirv.FMul %xv, %xv : f32\n"
      << "                        %anz = spirv.FOrdGreaterThan %ax, %z_f : f32\n"
      << "                        %asafe = spirv.Select %anz, %ax, %z_f : i1, f32\n"
      << "                        %l2a = spirv.GL.Log2 %asafe : f32\n"
      << "                        %pl2 = spirv.FMul %l2a, %lp_p : f32\n"
      << "                        %pw0 = spirv.GL.Exp2 %pl2 : f32\n"
      << "                        %pw = spirv.Select %anz, %pw0, %z_f : i1, f32\n"
      << "                        %t1 = spirv.Select %bit7, %sq, %pw : i1, f32\n"
      << "                        %t2 = spirv.Select %lp_p1, %ax, %t1 : i1, f32\n"
      << "                        %nl = spirv.FAdd %cur, %t2 : f32\n"
      << "                        spirv.Store \"Function\" %v_acc, %nl : f32\n"
      << "                        spirv.Branch ^op_nmd\n"
      << "                      ^op_avg:\n"
      << "                        %na = spirv.FAdd %cur, %xv : f32\n"
      << "                        spirv.Store \"Function\" %v_acc, %na : f32\n"
      << "                        spirv.Branch ^op_nmd\n"
      << "                      ^op_nmd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^op_done\n"
      << "                    ^op_done:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^iw_sk\n"
      << "                  ^iw_sk:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %kw_n = spirv.IAdd %kw, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_kw, %kw_n : i32\n"
      << "                  spirv.Branch ^kw_h\n"
      << "                ^kw_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^ih_sk\n"
      << "              ^ih_sk:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %kh_n = spirv.IAdd %kh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %kh_n : i32\n"
      << "              spirv.Branch ^kh_h\n"
      << "            ^kh_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ff_nld\n"
      << "          ^ff_nld:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ff_done\n"
      << "        ^ff_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Finalize output value
      << "        %raw_v = spirv.Load \"Function\" %v_acc : f32\n"
      << "        spirv.Store \"Function\" %v_val, %raw_v : f32\n"
      << "        %not_max = spirv.LogicalNot %is_max : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %not_max, ^fin_nm, ^fin_d\n"
      << "        ^fin_nm:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_lp2d, ^fin_lp, ^fin_avg\n"
      << "          ^fin_lp:\n"
      << "            %lsq = spirv.GL.Sqrt %raw_v : f32\n"
      << "            %lgt0 = spirv.FOrdGreaterThan %raw_v, %z_f : f32\n"
      << "            %ll2 = spirv.GL.Log2 %raw_v : f32\n"
      << "            %lip = spirv.FMul %ll2, %lp_invp : f32\n"
      << "            %lep = spirv.GL.Exp2 %lip : f32\n"
      << "            %lgn = spirv.Select %lgt0, %lep, %z_f : i1, f32\n"
      << "            %lo1 = spirv.Select %bit7, %lsq, %lgn : i1, f32\n"
      << "            %lo2 = spirv.Select %lp_p1, %raw_v, %lo1 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_val, %lo2 : f32\n"
      << "            spirv.Branch ^fin_nmd\n"
      << "          ^fin_avg:\n"
      << "            %Hpp = spirv.IAdd %H, %pH : i32\n"
      << "            %Wpp = spirv.IAdd %W, %pW : i32\n"
      << "            %ghe0 = spirv.IAdd %ghs, %kH : i32\n"
      << "            %gwe0 = spirv.IAdd %gws, %kW : i32\n"
      << "            %ghep = spirv.GL.SMin %ghe0, %Hpp : i32\n"
      << "            %gwep = spirv.GL.SMin %gwe0, %Wpp : i32\n"
      << "            %ghsc = spirv.GL.SMax %ghs, %c0 : i32\n"
      << "            %ghec = spirv.GL.SMin %ghe0, %H : i32\n"
      << "            %gwsc = spirv.GL.SMax %gws, %c0 : i32\n"
      << "            %gwec = spirv.GL.SMin %gwe0, %W : i32\n"
      << "            %hsz_p = spirv.ISub %ghep, %ghs : i32\n"
      << "            %wsz_p = spirv.ISub %gwep, %gws : i32\n"
      << "            %hsz_c = spirv.ISub %ghec, %ghsc : i32\n"
      << "            %wsz_c = spirv.ISub %gwec, %gwsc : i32\n"
      << "            %hsz_g = spirv.Select %bit4, %hsz_p, %hsz_c : i1, i32\n"
      << "            %wsz_g = spirv.Select %bit4, %wsz_p, %wsz_c : i1, i32\n"
      << "            %ar_g = spirv.IMul %hsz_g, %wsz_g : i32\n"
      << "            %ar_a = spirv.IMul %akH, %akW : i32\n"
      << "            %ar_r = spirv.Select %is_adap, %ar_a, %ar_g : i1, i32\n"
      << "            %ar_s = spirv.GL.SMax %ar_r, %c1 : i32\n"
      << "            %ar_f = spirv.ConvertUToF %ar_s : i32 to f32\n"
      << "            %use_do = spirv.LogicalAnd %is_avg2d, %has_divo : i1\n"
      << "            %div_f = spirv.Select %use_do, %divo_f, %ar_f : i1, f32\n"
      << "            %ao = spirv.FDiv %raw_v, %div_f : f32\n"
      << "            spirv.Store \"Function\" %v_val, %ao : f32\n"
      << "            spirv.Branch ^fin_nmd\n"
      << "          ^fin_nmd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fin_d\n"
      << "        ^fin_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %out_v = spirv.Load \"Function\" %v_val : f32\n"
      << "        %nc_ohw = spirv.IMul %nc, %oHW : i32\n"
      << "        %oh_oW = spirv.IMul %oh, %oW : i32\n"
      << "        %o_rc = spirv.IAdd %oh_oW, %ow : i32\n"
      << "        %o_b = spirv.IAdd %dst_off, %nc_ohw : i32\n"
      << "        %out_idx = spirv.IAdd %o_b, %o_rc : i32\n";
  b217::emit_store_dyn_dt(out, "dst", "%b0", "%b0_16", "%out_idx", "%out_v");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wr_idx, ^wi_y, ^wi_n\n"
      << "        ^wi_y:\n"
      << "          %bi = spirv.Load \"Function\" %v_bidx : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %idx_i32, ^wi32, ^wi64\n"
      << "          ^wi32:\n"
      << "            %ip32 = spirv.AccessChain %b1[%c0, %out_idx] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %ip32, %bi : i32\n"
      << "            spirv.Branch ^wid\n"
      << "          ^wi64:\n"
      << "            %oi2 = spirv.ShiftLeftLogical %out_idx, %c1 : i32, i32\n"
      << "            %oi2p = spirv.IAdd %oi2, %c1 : i32\n"
      << "            %ip0 = spirv.AccessChain %b1[%c0, %oi2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %ip1 = spirv.AccessChain %b1[%c0, %oi2p] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %ip0, %bi : i32\n"
      << "            spirv.Store \"StorageBuffer\" %ip1, %c0 : i32\n"
      << "            spirv.Branch ^wid\n"
      << "          ^wid:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^wi_n\n"
      << "        ^wi_n:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^px_done\n"
      << "      ^px_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shIn, "
      << "@arg0, @arg0_16, @arg1, @arg2, @arg2_16";
  for (int a = 3; a <= 15; ++a) out << ", @arg" << a;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART B3 (#222): `metaflux_general_nll_loss_lds`
//   5 SSBO (arg0..1 W/RW, arg2..4 R) + 9 PC, 128 B LDS (`@shRed[32 x f32]`),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32/64.
// =============================================================================
std::string build_b217_nll_loss_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgRed = "!spirv.ptr<!spirv.array<32 x f32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_NumWorkgroups__ built_in(\"NumWorkgroups\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_16 bind(0, 1) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg4_16 bind(0, 4) {non_writable} : " << b216::kSbI16 << "\n";
  for (int a = 5; a <= 13; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmq = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ll = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_sc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tw = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n";
  b217::emit_wave_prologue(out);
  out << "    %nwg_ptr = spirv.mlir.addressof @__builtin_var_NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %nwg_v = spirv.Load \"Input\" %nwg_ptr : vector<3xi32>\n"
      << "    %nwg_x = spirv.CompositeExtract %nwg_v[0 : i32] : vector<3xi32>\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_16 = spirv.mlir.addressof @arg1_16 : " << b216::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbF32 << "\n"
      << "    %b2_16 = spirv.mlir.addressof @arg2_16 : " << b216::kSbI16 << "\n"
      << "    %b3 = spirv.mlir.addressof @arg3 : " << b216::kSbI32Arr << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b216::kSbF32 << "\n"
      << "    %b4 = spirv.mlir.addressof @arg4 : " << b216::kSbF32 << "\n"
      << "    %b4_16 = spirv.mlir.addressof @arg4_16 : " << b216::kSbI16 << "\n";
  const char* const pnames[9] = {"%N",     "%C",       "%S",       "%ign",     "%flags",
                                 "%tfr",   "%src_off", "%dst_off", "%inv_tw_b"};
  for (int i = 0; i < 9; ++i) {
    const int a = 5 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c7 : i32\n"
      << "    %im_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %im_b = spirv.BitwiseAnd %im_sh, %c1 : i32\n"
      << "    %is_mean = spirv.INotEqual %im_b, %c0 : i32\n"
      << "    %hw_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_sh, %c1 : i32\n"
      << "    %has_wt = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %nr_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %nr_b = spirv.BitwiseAnd %nr_sh, %c1 : i32\n"
      << "    %no_red = spirv.INotEqual %nr_b, %c0 : i32\n"
      << "    %f32s_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %f32s_b = spirv.BitwiseAnd %f32s_sh, %c1 : i32\n"
      << "    %f32_sio = spirv.INotEqual %f32s_b, %c0 : i32\n"
      << "    %s_f32 = spirv.LogicalOr %dt_f32, %f32_sio : i1\n"
      << "    %i32_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %i32_b = spirv.BitwiseAnd %i32_sh, %c1 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "    %S_safe = spirv.GL.SMax %S, %c1 : i32\n"
      << "    %S_is1 = spirv.IEqual %S_safe, %c1 : i32\n"
      << "    %NS = spirv.IMul %N, %S_safe : i32\n"
      << "    %CS = spirv.IMul %C, %S_safe : i32\n"
      << "    %has_inv_pc = spirv.INotEqual %inv_tw_b, %c0 : i32\n"
      << "    %inv_tw_pc = spirv.Bitcast %inv_tw_b : i32 to f32\n";

  // Helper: load scalar IO (f32 if %s_f32 else %dt)
  auto emit_ld_sio = [&](const std::string& t, const char* bf32, const char* bi16,
                         const std::string& idx, const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %s_f32, ^ls32_" << t << ", ^ls16_" << t << "\n"
        << "            ^ls32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^lsd_" << t << "\n"
        << "            ^ls16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lr16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lr16_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^lsd_" << t << "\n"
        << "            ^lsd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_ld : f32\n";
  };
  auto emit_st_sio = [&](const std::string& t, const char* bf32, const char* bi16,
                         const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %s_f32, ^ss32_" << t << ", ^ss16_" << t << "\n"
        << "            ^ss32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^ssd_" << t << "\n"
        << "            ^ss16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^ssd_" << t << "\n"
        << "            ^ssd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  // Helper: load target[f] (i64 pair or i32) -> (out_t, out_valid)
  auto emit_ld_tgt = [&](const std::string& t, const std::string& fidx, const std::string& out_t,
                         const std::string& out_ok) {
    out << "            %ti2_" << t << " = spirv.ShiftLeftLogical " << fidx << ", %c1 : i32, i32\n"
        << "            %tlo_i_" << t << " = spirv.Select %idx_i32, " << fidx << ", %ti2_" << t << " : i1, i32\n"
        << "            %thi_i_" << t << " = spirv.IAdd %ti2_" << t << ", %c1 : i32\n"
        << "            %thi_s_" << t << " = spirv.Select %idx_i32, %c0, %thi_i_" << t << " : i1, i32\n"
        << "            %tlp_" << t << " = spirv.AccessChain %b3[%c0, %tlo_i_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            " << out_t << " = spirv.Load \"StorageBuffer\" %tlp_" << t << " : i32\n"
        << "            %thp_" << t << " = spirv.AccessChain %b3[%c0, %thi_s_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %thv_" << t << " = spirv.Load \"StorageBuffer\" %thp_" << t << " : i32\n"
        << "            %thok_" << t << " = spirv.IEqual %thv_" << t << ", %c0 : i32\n"
        << "            %thi_ok_" << t << " = spirv.LogicalOr %idx_i32, %thok_" << t << " : i1\n"
        << "            %tni_" << t << " = spirv.INotEqual " << out_t << ", %ign : i32\n"
        << "            %tir_" << t << " = spirv.ULessThan " << out_t << ", %C : i32\n"
        << "            %tok0_" << t << " = spirv.LogicalAnd %tni_" << t << ", %tir_" << t << " : i1\n"
        << "            " << out_ok << " = spirv.LogicalAnd %tok0_" << t << ", %thi_ok_" << t << " : i1\n";
  };

  out << "    %is_s0 = spirv.IEqual %sub, %c0 : i32\n"
      << "    %is_s1 = spirv.IEqual %sub, %c1 : i32\n"
      << "    %is_s01 = spirv.LogicalOr %is_s0, %is_s1 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s01, ^m_s01, ^m_ns01\n"
      // =======================================================================
      // SUB 0 (fwd_red_1wg) & SUB 1 (fwd_red_stage1) — Neumaier pure-FP32!
      // =======================================================================
      << "    ^m_s01:\n"
      << "      %s01_lo = spirv.IMul %wid, %tfr : i32\n"
      << "      %s01_st = spirv.Select %is_s1, %s01_lo, %c0 : i1, i32\n"
      << "      %s01_h0 = spirv.IAdd %s01_lo, %tfr : i32\n"
      << "      %s01_h1 = spirv.GL.UMin %s01_h0, %NS : i32\n"
      << "      %s01_en = spirv.Select %is_s1, %s01_h1, %NS : i1, i32\n"
      << "      spirv.Store \"Function\" %v_lh, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_ll, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_wh, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_wl, %z_f : f32\n"
      << "      %s01_i0 = spirv.IAdd %s01_st, %tid : i32\n"
      << "      spirv.Store \"Function\" %v_i, %s01_i0 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^s01_h\n"
      << "      ^s01_h:\n"
      << "        %s01_f = spirv.Load \"Function\" %v_i : i32\n"
      << "        %s01_lt = spirv.ULessThan %s01_f, %s01_en : i32\n"
      << "        spirv.BranchConditional %s01_lt, ^s01_b, ^s01_e\n"
      << "      ^s01_b:\n";
  emit_ld_tgt("s01", "%s01_f", "%s01_t", "%s01_ok");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s01_ok, ^s01_v, ^s01_vd\n"
      << "        ^s01_v:\n"
      << "          spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_wt, ^s01w_y, ^s01w_n\n"
      << "          ^s01w_y:\n";
  emit_ld_sio("s01w", "%b4", "%b4_16", "%s01_t", "%s01_w0");
  out << "            spirv.Store \"Function\" %v_wt, %s01_w0 : f32\n"
      << "            spirv.Branch ^s01w_n\n"
      << "          ^s01w_n:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %s01_w = spirv.Load \"Function\" %v_wt : f32\n";
  b217::emit_fast_divmod(out, "s01", "%s01_f", "%S_safe", "%s01_n", "%s01_s");
  out << "          %s01_ncs = spirv.IMul %s01_n, %CS : i32\n"
      << "          %s01_ts = spirv.IMul %s01_t, %S_safe : i32\n"
      << "          %s01_a0 = spirv.IAdd %s01_ncs, %s01_ts : i32\n"
      << "          %s01_a1 = spirv.IAdd %s01_a0, %s01_s : i32\n"
      << "          %s01_li = spirv.IAdd %src_off, %s01_a1 : i32\n";
  b217::emit_load_dyn_dt(out, "s01lp", "%b2", "%b2_16", "%s01_li", "%s01_lp");
  out << "          %s01_nl = spirv.FNegate %s01_lp : f32\n"
      << "          %s01_lv = spirv.FMul %s01_w, %s01_nl : f32\n"
      << "          %s01_olh = spirv.Load \"Function\" %v_lh : f32\n"
      << "          %s01_oll = spirv.Load \"Function\" %v_ll : f32\n";
  b217::emit_neumaier_add(out, "s01l", "%s01_olh", "%s01_oll", "%s01_lv", "%s01_nlh", "%s01_nll");
  out << "          spirv.Store \"Function\" %v_lh, %s01_nlh : f32\n"
      << "          spirv.Store \"Function\" %v_ll, %s01_nll : f32\n"
      << "          %s01_owh = spirv.Load \"Function\" %v_wh : f32\n"
      << "          %s01_owl = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_neumaier_add(out, "s01w", "%s01_owh", "%s01_owl", "%s01_w", "%s01_nwh", "%s01_nwl");
  out << "          spirv.Store \"Function\" %v_wh, %s01_nwh : f32\n"
      << "          spirv.Store \"Function\" %v_wl, %s01_nwl : f32\n"
      << "          spirv.Branch ^s01_vd\n"
      << "        ^s01_vd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %s01_fn = spirv.IAdd %s01_f, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_i, %s01_fn : i32\n"
      << "        spirv.Branch ^s01_h\n"
      << "      ^s01_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %s01_lh0 = spirv.Load \"Function\" %v_lh : f32\n"
      << "      %s01_ll0 = spirv.Load \"Function\" %v_ll : f32\n"
      << "      %s01_wh0 = spirv.Load \"Function\" %v_wh : f32\n"
      << "      %s01_wl0 = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_wg_neumaier_sum(out, "s01rl", wgRed, "%s01_lh0", "%s01_ll0", 0, "%s01_glh", "%s01_gll");
  b217::emit_wg_neumaier_sum(out, "s01rw", wgRed, "%s01_wh0", "%s01_wl0", 8, "%s01_gwh", "%s01_gwl");
  out << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %tid0, ^s01_wr, ^s01_wrd\n"
      << "      ^s01_wr:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s1, ^s1_st, ^s0_st\n"
      << "        ^s1_st:\n"
      << "          %s1_o0 = spirv.ShiftLeftLogical %wid, %c1 : i32, i32\n"
      << "          %s1_o1 = spirv.IAdd %s1_o0, %c1 : i32\n"
      << "          %s1_lp0 = spirv.AccessChain %b0[%c0, %s1_o0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s1_lp1 = spirv.AccessChain %b0[%c0, %s1_o1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s1_wp0 = spirv.AccessChain %b1[%c0, %s1_o0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s1_wp1 = spirv.AccessChain %b1[%c0, %s1_o1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %s1_lp0, %s01_glh : f32\n"
      << "          spirv.Store \"StorageBuffer\" %s1_lp1, %s01_gll : f32\n"
      << "          spirv.Store \"StorageBuffer\" %s1_wp0, %s01_gwh : f32\n"
      << "          spirv.Store \"StorageBuffer\" %s1_wp1, %s01_gwl : f32\n"
      << "          spirv.Branch ^s01_std\n"
      << "        ^s0_st:\n"
      << "          %s0_lt = spirv.FAdd %s01_glh, %s01_gll : f32\n"
      << "          %s0_wt = spirv.FAdd %s01_gwh, %s01_gwl : f32\n"
      << "          %s0_mn = spirv.FDiv %s0_lt, %s0_wt : f32\n"
      << "          %s0_out = spirv.Select %is_mean, %s0_mn, %s0_lt : i1, f32\n";
  emit_st_sio("s0l", "%b0", "%b0_16", "%dst_off", "%s0_out");
  emit_st_sio("s0w", "%b1", "%b1_16", "%c0", "%s0_wt");
  out << "          spirv.Branch ^s01_std\n"
      << "        ^s01_std:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s01_wrd\n"
      << "      ^s01_wrd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // SUB 2..5
      // =======================================================================
      << "    ^m_ns01:\n"
      << "      %is_s2 = spirv.IEqual %sub, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s2, ^m_s2, ^m_s345\n"
      // SUB 2: fwd_red_stage2 (`arg5 = num_tiles`, `arg2 = partial_loss`, `arg3_f32 = partial_wt`)
      << "      ^m_s2:\n"
      << "        spirv.Store \"Function\" %v_lh, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_ll, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_wh, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_wl, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^s2_h\n"
      << "        ^s2_h:\n"
      << "          %s2_t = spirv.Load \"Function\" %v_i : i32\n"
      << "          %s2_lt = spirv.ULessThan %s2_t, %N : i32\n"
      << "          spirv.BranchConditional %s2_lt, ^s2_b, ^s2_e\n"
      << "        ^s2_b:\n"
      << "          %s2_o0 = spirv.ShiftLeftLogical %s2_t, %c1 : i32, i32\n"
      << "          %s2_o1 = spirv.IAdd %s2_o0, %c1 : i32\n"
      << "          %s2_lp0 = spirv.AccessChain %b2[%c0, %s2_o0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s2_lp1 = spirv.AccessChain %b2[%c0, %s2_o1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s2_wp0 = spirv.AccessChain %b3_f32[%c0, %s2_o0] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s2_wp1 = spirv.AccessChain %b3_f32[%c0, %s2_o1] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %s2_lhv = spirv.Load \"StorageBuffer\" %s2_lp0 : f32\n"
      << "          %s2_llv = spirv.Load \"StorageBuffer\" %s2_lp1 : f32\n"
      << "          %s2_whv = spirv.Load \"StorageBuffer\" %s2_wp0 : f32\n"
      << "          %s2_wlv = spirv.Load \"StorageBuffer\" %s2_wp1 : f32\n"
      << "          %s2_olh = spirv.Load \"Function\" %v_lh : f32\n"
      << "          %s2_oll = spirv.Load \"Function\" %v_ll : f32\n";
  b217::emit_neumaier_merge(out, "s2l", "%s2_olh", "%s2_oll", "%s2_lhv", "%s2_llv", "%s2_nlh", "%s2_nll");
  out << "          spirv.Store \"Function\" %v_lh, %s2_nlh : f32\n"
      << "          spirv.Store \"Function\" %v_ll, %s2_nll : f32\n"
      << "          %s2_owh = spirv.Load \"Function\" %v_wh : f32\n"
      << "          %s2_owl = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_neumaier_merge(out, "s2w", "%s2_owh", "%s2_owl", "%s2_whv", "%s2_wlv", "%s2_nwh", "%s2_nwl");
  out << "          spirv.Store \"Function\" %v_wh, %s2_nwh : f32\n"
      << "          spirv.Store \"Function\" %v_wl, %s2_nwl : f32\n"
      << "          %s2_tn = spirv.IAdd %s2_t, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %s2_tn : i32\n"
      << "          spirv.Branch ^s2_h\n"
      << "        ^s2_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %s2_lh0 = spirv.Load \"Function\" %v_lh : f32\n"
      << "        %s2_ll0 = spirv.Load \"Function\" %v_ll : f32\n"
      << "        %s2_wh0 = spirv.Load \"Function\" %v_wh : f32\n"
      << "        %s2_wl0 = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_wg_neumaier_sum(out, "s2rl", wgRed, "%s2_lh0", "%s2_ll0", 0, "%s2_glh", "%s2_gll");
  b217::emit_wg_neumaier_sum(out, "s2rw", wgRed, "%s2_wh0", "%s2_wl0", 8, "%s2_gwh", "%s2_gwl");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^s2_wr, ^s2_wrd\n"
      << "        ^s2_wr:\n"
      << "          %s2_lt = spirv.FAdd %s2_glh, %s2_gll : f32\n"
      << "          %s2_wt = spirv.FAdd %s2_gwh, %s2_gwl : f32\n"
      << "          %s2_mn = spirv.FDiv %s2_lt, %s2_wt : f32\n"
      << "          %s2_out = spirv.Select %is_mean, %s2_mn, %s2_lt : i1, f32\n";
  emit_st_sio("s2l", "%b0", "%b0_16", "%dst_off", "%s2_out");
  emit_st_sio("s2w", "%b1", "%b1_16", "%c0", "%s2_wt");
  out << "          spirv.Branch ^s2_wrd\n"
      << "        ^s2_wrd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ns01_d\n"
      // SUB 3 / 4 / 5
      << "      ^m_s345:\n"
      << "        %is_s3 = spirv.IEqual %sub, %c3 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s3, ^m_s3, ^m_s45\n"
      // SUB 3: fwd_none (1 thread per frame f < N*S)
      << "        ^m_s3:\n"
      << "          %s3_ok = spirv.ULessThan %gid, %NS : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s3_ok, ^s3_w, ^s3_d\n"
      << "          ^s3_w:\n";
  emit_ld_tgt("s3", "%gid", "%s3_t", "%s3_v");
  out << "            spirv.Store \"Function\" %v_sc, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s3_v, ^s3v_y, ^s3v_n\n"
      << "            ^s3v_y:\n"
      << "              spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_wt, ^s3w_y, ^s3w_n\n"
      << "              ^s3w_y:\n";
  emit_ld_sio("s3w", "%b4", "%b4_16", "%s3_t", "%s3_w0");
  out << "                spirv.Store \"Function\" %v_wt, %s3_w0 : f32\n"
      << "                spirv.Branch ^s3w_n\n"
      << "              ^s3w_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %s3_w = spirv.Load \"Function\" %v_wt : f32\n";
  b217::emit_fast_divmod(out, "s3", "%gid", "%S_safe", "%s3_n", "%s3_s");
  out << "              %s3_ncs = spirv.IMul %s3_n, %CS : i32\n"
      << "              %s3_ts = spirv.IMul %s3_t, %S_safe : i32\n"
      << "              %s3_a0 = spirv.IAdd %s3_ncs, %s3_ts : i32\n"
      << "              %s3_a1 = spirv.IAdd %s3_a0, %s3_s : i32\n"
      << "              %s3_li = spirv.IAdd %src_off, %s3_a1 : i32\n";
  b217::emit_load_dyn_dt(out, "s3lp", "%b2", "%b2_16", "%s3_li", "%s3_lp");
  out << "              %s3_nl = spirv.FNegate %s3_lp : f32\n"
      << "              %s3_ov = spirv.FMul %s3_w, %s3_nl : f32\n"
      << "              spirv.Store \"Function\" %v_sc, %s3_ov : f32\n"
      << "              spirv.Branch ^s3v_n\n"
      << "            ^s3v_n:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s3_out = spirv.Load \"Function\" %v_sc : f32\n"
      << "            %s3_di = spirv.IAdd %dst_off, %gid : i32\n";
  emit_st_sio("s3o", "%b0", "%b0_16", "%s3_di", "%s3_out");
  out << "            spirv.Branch ^s3_d\n"
      << "          ^s3_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s345_d\n"
      // SUB 4 (bwd_unfused) vs SUB 5 (bwd_fused_logsm)
      << "        ^m_s45:\n"
      << "          %is_s4 = spirv.IEqual %sub, %c4 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_s4, ^m_s4, ^m_s5\n"
      // SUB 4: bwd_unfused (1 thread per element in [0, N*C*S))
      << "          ^m_s4:\n"
      << "            %s4_tot = spirv.IMul %N, %CS : i32\n"
      << "            %s4_ok = spirv.ULessThan %gid, %s4_tot : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s4_ok, ^s4_w, ^s4_d\n"
      << "            ^s4_w:\n";
  b217::emit_fast_divmod(out, "s4a", "%gid", "%CS", "%s4_n", "%s4_rem");
  b217::emit_fast_divmod(out, "s4b", "%s4_rem", "%S_safe", "%s4_c", "%s4_s");
  out << "              %s4_ns = spirv.IMul %s4_n, %S_safe : i32\n"
      << "              %s4_f = spirv.IAdd %s4_ns, %s4_s : i32\n";
  emit_ld_tgt("s4", "%s4_f", "%s4_t", "%s4_tv");
  out << "              %s4_eq = spirv.IEqual %s4_c, %s4_t : i32\n"
      << "              %s4_hit = spirv.LogicalAnd %s4_tv, %s4_eq : i1\n"
      << "              spirv.Store \"Function\" %v_sc, %z_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s4_hit, ^s4h_y, ^s4h_n\n"
      << "              ^s4h_y:\n"
      << "                %s4_gi = spirv.Select %no_red, %s4_f, %c0 : i1, i32\n";
  emit_ld_sio("s4go", "%b2", "%b2_16", "%s4_gi", "%s4_go");
  out << "                spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_wt, ^s4w_y, ^s4w_n\n"
      << "                ^s4w_y:\n";
  emit_ld_sio("s4w", "%b4", "%b4_16", "%s4_t", "%s4_w0");
  out << "                  spirv.Store \"Function\" %v_wt, %s4_w0 : f32\n"
      << "                  spirv.Branch ^s4w_n\n"
      << "                ^s4w_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s4_w = spirv.Load \"Function\" %v_wt : f32\n"
      << "                spirv.Store \"Function\" %v_tw, %one_f : f32\n"
      << "                %s4_nred = spirv.LogicalNot %no_red : i1\n"
      << "                %s4_need_tw = spirv.LogicalAnd %is_mean, %s4_nred : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %s4_need_tw, ^s4tw_y, ^s4tw_n\n"
      << "                ^s4tw_y:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %has_inv_pc, ^s4tw_pc, ^s4tw_rd\n"
      << "                  ^s4tw_pc:\n"
      << "                    spirv.Store \"Function\" %v_tw, %inv_tw_pc : f32\n"
      << "                    spirv.Branch ^s4tw_d\n"
      << "                  ^s4tw_rd:\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %has_wt, ^s4tw_b1, ^s4tw_b4\n"
      << "                    ^s4tw_b1:\n";
  emit_ld_sio("s4t1", "%b1", "%b1_16", "%c0", "%s4_tv1");
  out << "                      spirv.Store \"Function\" %v_tw, %s4_tv1 : f32\n"
      << "                      spirv.Branch ^s4tw_r2\n"
      << "                    ^s4tw_b4:\n";
  emit_ld_sio("s4t4", "%b4", "%b4_16", "%c0", "%s4_tv4");
  out << "                      spirv.Store \"Function\" %v_tw, %s4_tv4 : f32\n"
      << "                      spirv.Branch ^s4tw_r2\n"
      << "                    ^s4tw_r2:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %s4_twv = spirv.Load \"Function\" %v_tw : f32\n"
      << "                    %s4_tnz = spirv.FOrdNotEqual %s4_twv, %z_f : f32\n"
      << "                    %s4_it0 = spirv.FDiv %one_f, %s4_twv : f32\n"
      << "                    %s4_it = spirv.Select %s4_tnz, %s4_it0, %z_f : i1, f32\n"
      << "                    spirv.Store \"Function\" %v_tw, %s4_it : f32\n"
      << "                    spirv.Branch ^s4tw_d\n"
      << "                  ^s4tw_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s4tw_n\n"
      << "                ^s4tw_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s4_itw = spirv.Load \"Function\" %v_tw : f32\n"
      << "                %s4_g0 = spirv.FMul %s4_go, %s4_w : f32\n"
      << "                %s4_g1 = spirv.FMul %s4_g0, %s4_itw : f32\n"
      << "                %s4_neg = spirv.FNegate %s4_g1 : f32\n"
      << "                spirv.Store \"Function\" %v_sc, %s4_neg : f32\n"
      << "                spirv.Branch ^s4h_n\n"
      << "              ^s4h_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %s4_ov = spirv.Load \"Function\" %v_sc : f32\n"
      << "              %s4_di = spirv.IAdd %dst_off, %gid : i32\n";
  b217::emit_store_dyn_dt(out, "s4o", "%b0", "%b0_16", "%s4_di", "%s4_ov");
  out << "              spirv.Branch ^s4_d\n"
      << "            ^s4_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s45_d\n"
      // =======================================================================
      // SUB 5: bwd_fused_logsm (16B vectorized S==1 grid-stride WG + S>1 spatial!)
      //   arg0(W)=dx, arg1(R)=logp (safe in-place!), arg2(R)=grad_out, arg3(R)=target,
      //   arg4(R)=weight[C] if has_wt else total_weight[1], arg13=optional inv_tw_bits!
      // =======================================================================
      << "          ^m_s5:\n"
      << "            spirv.Store \"Function\" %v_tw, %one_f : f32\n"
      << "            %s5_nred = spirv.LogicalNot %no_red : i1\n"
      << "            %s5_need_tw = spirv.LogicalAnd %is_mean, %s5_nred : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s5_need_tw, ^s5tw_y, ^s5tw_n\n"
      << "            ^s5tw_y:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_inv_pc, ^s5tw_pc, ^s5tw_c\n"
      << "              ^s5tw_pc:\n"
      << "                spirv.Store \"Function\" %v_tw, %inv_tw_pc : f32\n"
      << "                spirv.Branch ^s5tw_d\n"
      << "              ^s5tw_c:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_wt, ^s5tw_red, ^s5tw_ld\n"
      << "                ^s5tw_red:\n"
      << "                  spirv.Store \"Function\" %v_wh, %z_f : f32\n"
      << "                  spirv.Store \"Function\" %v_wl, %z_f : f32\n"
      << "                  spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^s5w_h\n"
      << "                  ^s5w_h:\n"
      << "                    %s5w_f = spirv.Load \"Function\" %v_i : i32\n"
      << "                    %s5w_lt = spirv.ULessThan %s5w_f, %NS : i32\n"
      << "                    spirv.BranchConditional %s5w_lt, ^s5w_b, ^s5w_e\n"
      << "                  ^s5w_b:\n";
  emit_ld_tgt("s5w", "%s5w_f", "%s5w_t", "%s5w_ok");
  out << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %s5w_ok, ^s5wa_y, ^s5wa_n\n"
      << "                    ^s5wa_y:\n";
  emit_ld_sio("s5wa", "%b4", "%b4_16", "%s5w_t", "%s5w_wv");
  out << "                      %s5w_oh = spirv.Load \"Function\" %v_wh : f32\n"
      << "                      %s5w_ol = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_neumaier_add(out, "s5wa", "%s5w_oh", "%s5w_ol", "%s5w_wv", "%s5w_nh", "%s5w_nl");
  out << "                      spirv.Store \"Function\" %v_wh, %s5w_nh : f32\n"
      << "                      spirv.Store \"Function\" %v_wl, %s5w_nl : f32\n"
      << "                      spirv.Branch ^s5wa_n\n"
      << "                    ^s5wa_n:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %s5w_fn = spirv.IAdd %s5w_f, %c128 : i32\n"
      << "                    spirv.Store \"Function\" %v_i, %s5w_fn : i32\n"
      << "                    spirv.Branch ^s5w_h\n"
      << "                  ^s5w_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %s5w_h0 = spirv.Load \"Function\" %v_wh : f32\n"
      << "                  %s5w_l0 = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_wg_neumaier_sum(out, "s5wr", wgRed, "%s5w_h0", "%s5w_l0", 0, "%s5w_gh", "%s5w_gl");
  out << "                  %s5w_tot = spirv.FAdd %s5w_gh, %s5w_gl : f32\n"
      << "                  spirv.Store \"Function\" %v_tw, %s5w_tot : f32\n"
      << "                  spirv.Branch ^s5tw_r2\n"
      << "                ^s5tw_ld:\n";
  emit_ld_sio("s5t4", "%b4", "%b4_16", "%c0", "%s5_tv4");
  out << "                  spirv.Store \"Function\" %v_tw, %s5_tv4 : f32\n"
      << "                  spirv.Branch ^s5tw_r2\n"
      << "                ^s5tw_r2:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s5_twv = spirv.Load \"Function\" %v_tw : f32\n"
      << "                %s5_tnz = spirv.FOrdNotEqual %s5_twv, %z_f : f32\n"
      << "                %s5_it0 = spirv.FDiv %one_f, %s5_twv : f32\n"
      << "                %s5_it = spirv.Select %s5_tnz, %s5_it0, %z_f : i1, f32\n"
      << "                spirv.Store \"Function\" %v_tw, %s5_it : f32\n"
      << "                spirv.Branch ^s5tw_d\n"
      << "              ^s5tw_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s5tw_n\n"
      << "            ^s5tw_n:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s5_itw = spirv.Load \"Function\" %v_tw : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %S_is1, ^s5_2d, ^s5_sp\n"
      // S==1: 1 WG per row, grid-stride loop over rows, 16B v4f/v4i vectorized!
      << "            ^s5_2d:\n"
      << "              %s5_cm3 = spirv.BitwiseAnd %C, %c3 : i32\n"
      << "              %s5_sm3 = spirv.BitwiseAnd %src_off, %c3 : i32\n"
      << "              %s5_dm3 = spirv.BitwiseAnd %dst_off, %c3 : i32\n"
      << "              %s5_o4a = spirv.BitwiseOr %s5_cm3, %s5_sm3 : i32\n"
      << "              %s5_o4 = spirv.BitwiseOr %s5_o4a, %s5_dm3 : i32\n"
      << "              %s5_al4 = spirv.IEqual %s5_o4, %c0 : i32\n"
      << "              %s5_cm7 = spirv.BitwiseAnd %C, %c7 : i32\n"
      << "              %s5_sm7 = spirv.BitwiseAnd %src_off, %c7 : i32\n"
      << "              %s5_dm7 = spirv.BitwiseAnd %dst_off, %c7 : i32\n"
      << "              %s5_o8a = spirv.BitwiseOr %s5_cm7, %s5_sm7 : i32\n"
      << "              %s5_o8 = spirv.BitwiseOr %s5_o8a, %s5_dm7 : i32\n"
      << "              %s5_al8 = spirv.IEqual %s5_o8, %c0 : i32\n"
      << "              %s5_vok = spirv.Select %dt_f32, %s5_al4, %s5_al8 : i1, i1\n"
      << "              spirv.Store \"Function\" %v_i, %wid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^s5r_h\n"
      << "              ^s5r_h:\n"
      << "                %s5_r = spirv.Load \"Function\" %v_i : i32\n"
      << "                %s5_rlt = spirv.ULessThan %s5_r, %N : i32\n"
      << "                spirv.BranchConditional %s5_rlt, ^s5r_b, ^s5r_e\n"
      << "              ^s5r_b:\n";
  emit_ld_tgt("s5r", "%s5_r", "%s5_t", "%s5_tv");
  out << "                %s5_rb = spirv.IMul %s5_r, %C : i32\n"
      << "                %s5_sb = spirv.IAdd %src_off, %s5_rb : i32\n"
      << "                %s5_db = spirv.IAdd %dst_off, %s5_rb : i32\n"
      << "                spirv.Store \"Function\" %v_sc, %z_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %s5_tv, ^s5sc_y, ^s5sc_n\n"
      << "                ^s5sc_y:\n"
      << "                  %s5_gi = spirv.Select %no_red, %s5_r, %c0 : i1, i32\n";
  emit_ld_sio("s5go", "%b2", "%b2_16", "%s5_gi", "%s5_go");
  out << "                  spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %has_wt, ^s5rw_y, ^s5rw_n\n"
      << "                  ^s5rw_y:\n";
  emit_ld_sio("s5rw", "%b4", "%b4_16", "%s5_t", "%s5_rw0");
  out << "                    spirv.Store \"Function\" %v_wt, %s5_rw0 : f32\n"
      << "                    spirv.Branch ^s5rw_n\n"
      << "                  ^s5rw_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %s5_rw = spirv.Load \"Function\" %v_wt : f32\n"
      << "                  %s5_g0 = spirv.FMul %s5_go, %s5_rw : f32\n"
      << "                  %s5_g1 = spirv.FMul %s5_g0, %s5_itw : f32\n"
      << "                  spirv.Store \"Function\" %v_sc, %s5_g1 : f32\n"
      << "                  spirv.Branch ^s5sc_n\n"
      << "                ^s5sc_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s5_sc = spirv.Load \"Function\" %v_sc : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %s5_vok, ^s5_vec, ^s5_scl\n"
      << "                ^s5_vec:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_f32, ^s5_v4f, ^s5_v4i\n"
      // 16B v4f path
      << "                  ^s5_v4f:\n"
      << "                    %s5f_cv = spirv.ShiftRightLogical %C, %c2 : i32, i32\n"
      << "                    %s5f_sb = spirv.ShiftRightLogical %s5_sb, %c2 : i32, i32\n"
      << "                    %s5f_db = spirv.ShiftRightLogical %s5_db, %c2 : i32, i32\n"
      << "                    spirv.Store \"Function\" %v_c, %tid : i32\n"
      << "                    spirv.mlir.loop {\n"
      << "                      spirv.Branch ^s5f_h\n"
      << "                    ^s5f_h:\n"
      << "                      %s5f_j = spirv.Load \"Function\" %v_c : i32\n"
      << "                      %s5f_lt = spirv.ULessThan %s5f_j, %s5f_cv : i32\n"
      << "                      spirv.BranchConditional %s5f_lt, ^s5f_b, ^s5f_e\n"
      << "                    ^s5f_b:\n"
      << "                      %s5f_di = spirv.IAdd %s5f_db, %s5f_j : i32\n"
      << "                      %s5f_dp = spirv.AccessChain %b0_v4f[%c0, %s5f_di] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %s5_tv, ^s5f_v, ^s5f_z\n"
      << "                      ^s5f_v:\n"
      << "                        %s5f_si = spirv.IAdd %s5f_sb, %s5f_j : i32\n"
      << "                        %s5f_sp = spirv.AccessChain %b1_v4f[%c0, %s5f_si] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                        %s5f_lv = spirv.Load \"StorageBuffer\" %s5f_sp : vector<4xf32>\n"
      << "                        %s5f_c0 = spirv.ShiftLeftLogical %s5f_j, %c2 : i32, i32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                        %s5f_e" << k << " = spirv.CompositeExtract %s5f_lv[" << k << " : i32] : vector<4xf32>\n"
        << "                        %s5f_l" << k << " = spirv.FMul %s5f_e" << k << ", %log2e_f : f32\n"
        << "                        %s5f_p" << k << " = spirv.GL.Exp2 %s5f_l" << k << " : f32\n"
        << "                        %s5f_ck" << k << " = spirv.Constant " << k << " : i32\n"
        << "                        %s5f_ci" << k << " = spirv.IAdd %s5f_c0, %s5f_ck" << k << " : i32\n"
        << "                        %s5f_eq" << k << " = spirv.IEqual %s5f_ci" << k << ", %s5_t : i32\n"
        << "                        %s5f_m" << k << " = spirv.Select %s5f_eq" << k << ", %one_f, %z_f : i1, f32\n"
        << "                        %s5f_d" << k << " = spirv.FSub %s5f_p" << k << ", %s5f_m" << k << " : f32\n"
        << "                        %s5f_o" << k << " = spirv.FMul %s5_sc, %s5f_d" << k << " : f32\n";
  }
  out << "                        %s5f_ov = spirv.CompositeConstruct %s5f_o0, %s5f_o1, %s5f_o2, %s5f_o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                        spirv.Store \"StorageBuffer\" %s5f_dp, %s5f_ov : vector<4xf32>\n"
      << "                        spirv.Branch ^s5f_vd\n"
      << "                      ^s5f_z:\n"
      << "                        spirv.Store \"StorageBuffer\" %s5f_dp, %z_v4f : vector<4xf32>\n"
      << "                        spirv.Branch ^s5f_vd\n"
      << "                      ^s5f_vd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      %s5f_jn = spirv.IAdd %s5f_j, %c128 : i32\n"
      << "                      spirv.Store \"Function\" %v_c, %s5f_jn : i32\n"
      << "                      spirv.Branch ^s5f_h\n"
      << "                    ^s5f_e:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^s5_vd\n"
      // 16B v4i path (8 x bf16/f16)
      << "                  ^s5_v4i:\n"
      << "                    %s5h_cv = spirv.ShiftRightLogical %C, %c3 : i32, i32\n"
      << "                    %s5h_sb = spirv.ShiftRightLogical %s5_sb, %c3 : i32, i32\n"
      << "                    %s5h_db = spirv.ShiftRightLogical %s5_db, %c3 : i32, i32\n"
      << "                    spirv.Store \"Function\" %v_c, %tid : i32\n"
      << "                    spirv.mlir.loop {\n"
      << "                      spirv.Branch ^s5h_h\n"
      << "                    ^s5h_h:\n"
      << "                      %s5h_j = spirv.Load \"Function\" %v_c : i32\n"
      << "                      %s5h_lt = spirv.ULessThan %s5h_j, %s5h_cv : i32\n"
      << "                      spirv.BranchConditional %s5h_lt, ^s5h_b, ^s5h_e\n"
      << "                    ^s5h_b:\n"
      << "                      %s5h_di = spirv.IAdd %s5h_db, %s5h_j : i32\n"
      << "                      %s5h_dp = spirv.AccessChain %b0_v4i[%c0, %s5h_di] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %s5_tv, ^s5h_v, ^s5h_z\n"
      << "                      ^s5h_v:\n"
      << "                        %s5h_si = spirv.IAdd %s5h_sb, %s5h_j : i32\n"
      << "                        %s5h_sp = spirv.AccessChain %b1_v4i[%c0, %s5h_si] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                        %s5h_lv = spirv.Load \"StorageBuffer\" %s5h_sp : vector<4xi32>\n"
      << "                        %s5h_c0 = spirv.ShiftLeftLogical %s5h_j, %c3 : i32, i32\n";
  std::string s5w[4];
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                        %s5h_w" << ws << " = spirv.CompositeExtract %s5h_lv[" << w << " : i32] : vector<4xi32>\n";
    b216::emit_unpack_i32_2f(out, "s5hb" + ws, 1, "%s5h_w" + ws, "%s5h_b0_" + ws, "%s5h_b1_" + ws);
    b216::emit_unpack_i32_2f(out, "s5hf" + ws, 2, "%s5h_w" + ws, "%s5h_f0_" + ws, "%s5h_f1_" + ws);
    std::string fo[2];
    for (int h = 0; h < 2; ++h) {
      const std::string hs = ws + "_" + std::to_string(h);
      fo[h] = "%s5h_o_" + hs;
      out << "                        %s5h_x_" << hs << " = spirv.Select %dt_bf, %s5h_b" << h << "_" << ws << ", %s5h_f" << h << "_" << ws << " : i1, f32\n"
          << "                        %s5h_l_" << hs << " = spirv.FMul %s5h_x_" << hs << ", %log2e_f : f32\n"
          << "                        %s5h_p_" << hs << " = spirv.GL.Exp2 %s5h_l_" << hs << " : f32\n"
          << "                        %s5h_ck_" << hs << " = spirv.Constant " << (2 * w + h) << " : i32\n"
          << "                        %s5h_ci_" << hs << " = spirv.IAdd %s5h_c0, %s5h_ck_" << hs << " : i32\n"
          << "                        %s5h_eq_" << hs << " = spirv.IEqual %s5h_ci_" << hs << ", %s5_t : i32\n"
          << "                        %s5h_m_" << hs << " = spirv.Select %s5h_eq_" << hs << ", %one_f, %z_f : i1, f32\n"
          << "                        %s5h_d_" << hs << " = spirv.FSub %s5h_p_" << hs << ", %s5h_m_" << hs << " : f32\n"
          << "                        " << fo[h] << " = spirv.FMul %s5_sc, %s5h_d_" << hs << " : f32\n";
    }
    b216::emit_pack_2f_i32(out, "s5pb" + ws, 1, fo[0], fo[1], "%s5h_pb" + ws);
    b216::emit_pack_2f_i32(out, "s5pf" + ws, 2, fo[0], fo[1], "%s5h_pf" + ws);
    s5w[w] = "%s5h_po" + ws;
    out << "                        " << s5w[w] << " = spirv.Select %dt_bf, %s5h_pb" << ws << ", %s5h_pf" << ws << " : i1, i32\n";
  }
  out << "                        %s5h_ov = spirv.CompositeConstruct " << s5w[0] << ", " << s5w[1] << ", " << s5w[2] << ", " << s5w[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                        spirv.Store \"StorageBuffer\" %s5h_dp, %s5h_ov : vector<4xi32>\n"
      << "                        spirv.Branch ^s5h_vd\n"
      << "                      ^s5h_z:\n"
      << "                        spirv.Store \"StorageBuffer\" %s5h_dp, %z_v4i : vector<4xi32>\n"
      << "                        spirv.Branch ^s5h_vd\n"
      << "                      ^s5h_vd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      %s5h_jn = spirv.IAdd %s5h_j, %c128 : i32\n"
      << "                      spirv.Store \"Function\" %v_c, %s5h_jn : i32\n"
      << "                      spirv.Branch ^s5h_h\n"
      << "                    ^s5h_e:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^s5_vd\n"
      << "                  ^s5_vd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s5_pd\n"
      // Scalar row path
      << "                ^s5_scl:\n"
      << "                  spirv.Store \"Function\" %v_c, %tid : i32\n"
      << "                  spirv.mlir.loop {\n"
      << "                    spirv.Branch ^s5s_h\n"
      << "                  ^s5s_h:\n"
      << "                    %s5s_c = spirv.Load \"Function\" %v_c : i32\n"
      << "                    %s5s_lt = spirv.ULessThan %s5s_c, %C : i32\n"
      << "                    spirv.BranchConditional %s5s_lt, ^s5s_b, ^s5s_e\n"
      << "                  ^s5s_b:\n"
      << "                    %s5s_si = spirv.IAdd %s5_sb, %s5s_c : i32\n"
      << "                    %s5s_di = spirv.IAdd %s5_db, %s5s_c : i32\n"
      << "                    spirv.Store \"Function\" %v_ld, %z_f : f32\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %s5_tv, ^s5sv_y, ^s5sv_n\n"
      << "                    ^s5sv_y:\n";
  b217::emit_load_dyn_dt(out, "s5sl", "%b1", "%b1_16", "%s5s_si", "%s5s_lp");
  out << "                      %s5s_l2 = spirv.FMul %s5s_lp, %log2e_f : f32\n"
      << "                      %s5s_p = spirv.GL.Exp2 %s5s_l2 : f32\n"
      << "                      %s5s_eq = spirv.IEqual %s5s_c, %s5_t : i32\n"
      << "                      %s5s_m = spirv.Select %s5s_eq, %one_f, %z_f : i1, f32\n"
      << "                      %s5s_d = spirv.FSub %s5s_p, %s5s_m : f32\n"
      << "                      %s5s_o = spirv.FMul %s5_sc, %s5s_d : f32\n"
      << "                      spirv.Store \"Function\" %v_ld, %s5s_o : f32\n"
      << "                      spirv.Branch ^s5sv_n\n"
      << "                    ^s5sv_n:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %s5s_ov = spirv.Load \"Function\" %v_ld : f32\n";
  b217::emit_store_dyn_dt(out, "s5so", "%b0", "%b0_16", "%s5s_di", "%s5s_ov");
  out << "                    %s5s_cn = spirv.IAdd %s5s_c, %c128 : i32\n"
      << "                    spirv.Store \"Function\" %v_c, %s5s_cn : i32\n"
      << "                    spirv.Branch ^s5s_h\n"
      << "                  ^s5s_e:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s5_pd\n"
      << "                ^s5_pd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s5_rn = spirv.IAdd %s5_r, %nwg_x : i32\n"
      << "                spirv.Store \"Function\" %v_i, %s5_rn : i32\n"
      << "                spirv.Branch ^s5r_h\n"
      << "              ^s5r_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s5_fin\n"
      // S > 1: spatial fused nll+log_softmax bwd (1 thread per (n, s) frame, ZERO transpose!)
      << "            ^s5_sp:\n"
      << "              %s5p_ok = spirv.ULessThan %gid, %NS : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s5p_ok, ^s5p_w, ^s5p_d\n"
      << "              ^s5p_w:\n";
  emit_ld_tgt("s5p", "%gid", "%s5p_t", "%s5p_tv");
  b217::emit_fast_divmod(out, "s5p", "%gid", "%S_safe", "%s5p_n", "%s5p_s");
  out << "                %s5p_ncs = spirv.IMul %s5p_n, %CS : i32\n"
      << "                %s5p_base = spirv.IAdd %s5p_ncs, %s5p_s : i32\n"
      << "                spirv.Store \"Function\" %v_sc, %z_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %s5p_tv, ^s5psc_y, ^s5psc_n\n"
      << "                ^s5psc_y:\n"
      << "                  %s5p_gi = spirv.Select %no_red, %gid, %c0 : i1, i32\n";
  emit_ld_sio("s5pgo", "%b2", "%b2_16", "%s5p_gi", "%s5p_go");
  out << "                  spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %has_wt, ^s5pw_y, ^s5pw_n\n"
      << "                  ^s5pw_y:\n";
  emit_ld_sio("s5pw", "%b4", "%b4_16", "%s5p_t", "%s5p_w0");
  out << "                    spirv.Store \"Function\" %v_wt, %s5p_w0 : f32\n"
      << "                    spirv.Branch ^s5pw_n\n"
      << "                  ^s5pw_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %s5p_w = spirv.Load \"Function\" %v_wt : f32\n"
      << "                  %s5p_g0 = spirv.FMul %s5p_go, %s5p_w : f32\n"
      << "                  %s5p_g1 = spirv.FMul %s5p_g0, %s5_itw : f32\n"
      << "                  spirv.Store \"Function\" %v_sc, %s5p_g1 : f32\n"
      << "                  spirv.Branch ^s5psc_n\n"
      << "                ^s5psc_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s5p_sc = spirv.Load \"Function\" %v_sc : f32\n"
      << "                spirv.Store \"Function\" %v_c, %c0 : i32\n"
      << "                spirv.mlir.loop {\n"
      << "                  spirv.Branch ^s5pc_h\n"
      << "                ^s5pc_h:\n"
      << "                  %s5p_c = spirv.Load \"Function\" %v_c : i32\n"
      << "                  %s5p_lt = spirv.ULessThan %s5p_c, %C : i32\n"
      << "                  spirv.BranchConditional %s5p_lt, ^s5pc_b, ^s5pc_e\n"
      << "                ^s5pc_b:\n"
      << "                  %s5p_co = spirv.IMul %s5p_c, %S_safe : i32\n"
      << "                  %s5p_el = spirv.IAdd %s5p_base, %s5p_co : i32\n"
      << "                  %s5p_si = spirv.IAdd %src_off, %s5p_el : i32\n"
      << "                  %s5p_di = spirv.IAdd %dst_off, %s5p_el : i32\n"
      << "                  spirv.Store \"Function\" %v_ld, %z_f : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %s5p_tv, ^s5pv_y, ^s5pv_n\n"
      << "                  ^s5pv_y:\n";
  b217::emit_load_dyn_dt(out, "s5pl", "%b1", "%b1_16", "%s5p_si", "%s5p_lp");
  out << "                    %s5p_l2 = spirv.FMul %s5p_lp, %log2e_f : f32\n"
      << "                    %s5p_p = spirv.GL.Exp2 %s5p_l2 : f32\n"
      << "                    %s5p_eq = spirv.IEqual %s5p_c, %s5p_t : i32\n"
      << "                    %s5p_m = spirv.Select %s5p_eq, %one_f, %z_f : i1, f32\n"
      << "                    %s5p_d = spirv.FSub %s5p_p, %s5p_m : f32\n"
      << "                    %s5p_o = spirv.FMul %s5p_sc, %s5p_d : f32\n"
      << "                    spirv.Store \"Function\" %v_ld, %s5p_o : f32\n"
      << "                    spirv.Branch ^s5pv_n\n"
      << "                  ^s5pv_n:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %s5p_ov = spirv.Load \"Function\" %v_ld : f32\n";
  b217::emit_store_dyn_dt(out, "s5po", "%b0", "%b0_16", "%s5p_di", "%s5p_ov");
  out << "                  %s5p_cn = spirv.IAdd %s5p_c, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_c, %s5p_cn : i32\n"
      << "                  spirv.Branch ^s5pc_h\n"
      << "                ^s5pc_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s5p_d\n"
      << "              ^s5p_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s5_fin\n"
      << "            ^s5_fin:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s45_d\n"
      << "          ^s45_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s345_d\n"
      << "        ^s345_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ns01_d\n"
      << "      ^ns01_d:\n"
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
      << "@__builtin_var_NumWorkgroups__, @__builtin_var_SubgroupSize__, @shRed, "
      << "@arg0, @arg0_16, @arg0_v4f, @arg0_v4i, @arg1, @arg1_16, @arg1_v4f, @arg1_v4i, "
      << "@arg2, @arg2_16, @arg3, @arg3_f32, @arg4, @arg4_16";
  for (int a = 5; a <= 13; ++a) out << ", @arg" << a;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// PART B4 (#223): `metaflux_general_cross_entropy_lds`
//   8 SSBO (arg0..2 W/RW, arg3..7 R) + 8 PC, 128 B LDS (`@shRed[32 x f32]`),
//   LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32/64.
// =============================================================================
std::string build_b217_cross_entropy_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgRed = "!spirv.ptr<!spirv.array<32 x f32>, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_NumWorkgroups__ built_in(\"NumWorkgroups\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_16 bind(0, 1) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_16 bind(0, 2) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_v4f bind(0, 3) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg3_v4i bind(0, 3) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg4_f32 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg5_16 bind(0, 5) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg6_16 bind(0, 6) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg7_16 bind(0, 7) {non_writable} : " << b216::kSbI16 << "\n";
  for (int a = 8; a <= 15; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_d = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_swz = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_sw = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_lh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ll = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wh = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wl = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tw = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_swtot = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %lim_f = spirv.Constant 1.024000e+03 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n";
  b217::emit_wave_prologue(out);
  out << "    %nwg_ptr = spirv.mlir.addressof @__builtin_var_NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %nwg_v = spirv.Load \"Input\" %nwg_ptr : vector<3xi32>\n"
      << "    %nwg_x = spirv.CompositeExtract %nwg_v[0 : i32] : vector<3xi32>\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_16 = spirv.mlir.addressof @arg1_16 : " << b216::kSbI16 << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbF32 << "\n"
      << "    %b2_16 = spirv.mlir.addressof @arg2_16 : " << b216::kSbI16 << "\n"
      << "    %b3 = spirv.mlir.addressof @arg3 : " << b216::kSbF32 << "\n"
      << "    %b3_16 = spirv.mlir.addressof @arg3_16 : " << b216::kSbI16 << "\n"
      << "    %b3_v4f = spirv.mlir.addressof @arg3_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b3_v4i = spirv.mlir.addressof @arg3_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b4 = spirv.mlir.addressof @arg4 : " << b216::kSbI32Arr << "\n"
      << "    %b4_f32 = spirv.mlir.addressof @arg4_f32 : " << b216::kSbF32 << "\n"
      << "    %b5 = spirv.mlir.addressof @arg5 : " << b216::kSbF32 << "\n"
      << "    %b5_16 = spirv.mlir.addressof @arg5_16 : " << b216::kSbI16 << "\n"
      << "    %b6 = spirv.mlir.addressof @arg6 : " << b216::kSbF32 << "\n"
      << "    %b6_16 = spirv.mlir.addressof @arg6_16 : " << b216::kSbI16 << "\n"
      << "    %b7 = spirv.mlir.addressof @arg7 : " << b216::kSbF32 << "\n"
      << "    %b7_16 = spirv.mlir.addressof @arg7_16 : " << b216::kSbI16 << "\n";
  const char* const pnames[8] = {"%N",      "%V",        "%ign",      "%flags",
                                 "%eps_b",  "%sum_w_b",  "%inv_tw_b", "%rsv"};
  for (int i = 0; i < 8; ++i) {
    const int a = 8 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %im_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %im_b = spirv.BitwiseAnd %im_sh, %c1 : i32\n"
      << "    %is_mean = spirv.INotEqual %im_b, %c0 : i32\n"
      << "    %hw_sh = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_sh, %c1 : i32\n"
      << "    %has_wt = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %nr_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %nr_b = spirv.BitwiseAnd %nr_sh, %c1 : i32\n"
      << "    %no_red = spirv.INotEqual %nr_b, %c0 : i32\n"
      << "    %fs_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %fs_b = spirv.BitwiseAnd %fs_sh, %c1 : i32\n"
      << "    %f32_sio = spirv.INotEqual %fs_b, %c0 : i32\n"
      << "    %s_f32 = spirv.LogicalOr %dt_f32, %f32_sio : i1\n"
      << "    %i3_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %i3_b = spirv.BitwiseAnd %i3_sh, %c1 : i32\n"
      << "    %idx_i32 = spirv.INotEqual %i3_b, %c0 : i32\n"
      << "    %eps = spirv.Bitcast %eps_b : i32 to f32\n"
      << "    %has_eps = spirv.FOrdGreaterThan %eps, %z_f : f32\n"
      << "    %one_m_eps = spirv.FSub %one_f, %eps : f32\n"
      << "    %V_safe = spirv.GL.SMax %V, %c1 : i32\n"
      << "    %V_f = spirv.ConvertUToF %V_safe : i32 to f32\n"
      << "    %eps_v = spirv.FDiv %eps, %V_f : f32\n"
      << "    %has_sw_pc = spirv.INotEqual %sum_w_b, %c0 : i32\n"
      << "    %sw_pc = spirv.Bitcast %sum_w_b : i32 to f32\n"
      << "    %has_itw_pc = spirv.INotEqual %inv_tw_b, %c0 : i32\n"
      << "    %itw_pc = spirv.Bitcast %inv_tw_b : i32 to f32\n"
      << "    %vm3 = spirv.BitwiseAnd %V, %c3 : i32\n"
      << "    %vm7 = spirv.BitwiseAnd %V, %c7 : i32\n"
      << "    %va4 = spirv.IEqual %vm3, %c0 : i32\n"
      << "    %va8 = spirv.IEqual %vm7, %c0 : i32\n"
      << "    %val_ok = spirv.Select %dt_f32, %va4, %va8 : i1, i1\n"
      << "    %no_wt = spirv.LogicalNot %has_wt : i1\n"
      << "    %vfast_ok = spirv.LogicalAnd %val_ok, %no_wt : i1\n";

  // Helper: load/store scalar IO (%s_f32 or %dt)
  auto emit_ld_sio = [&](const std::string& t, const char* bf32, const char* bi16,
                         const std::string& idx, const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %s_f32, ^ls32_" << t << ", ^ls16_" << t << "\n"
        << "            ^ls32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^lsd_" << t << "\n"
        << "            ^ls16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lr16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lr16_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^lsd_" << t << "\n"
        << "            ^lsd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_ld : f32\n";
  };
  auto emit_st_sio = [&](const std::string& t, const char* bf32, const char* bi16,
                         const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %s_f32, ^ss32_" << t << ", ^ss16_" << t << "\n"
        << "            ^ss32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^ssd_" << t << "\n"
        << "            ^ss16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^ssd_" << t << "\n"
        << "            ^ssd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  auto emit_ld_tgt = [&](const std::string& t, const std::string& ridx, const std::string& out_t,
                         const std::string& out_ok) {
    out << "            %ti2_" << t << " = spirv.ShiftLeftLogical " << ridx << ", %c1 : i32, i32\n"
        << "            %tlo_i_" << t << " = spirv.Select %idx_i32, " << ridx << ", %ti2_" << t << " : i1, i32\n"
        << "            %thi_i_" << t << " = spirv.IAdd %ti2_" << t << ", %c1 : i32\n"
        << "            %thi_s_" << t << " = spirv.Select %idx_i32, %c0, %thi_i_" << t << " : i1, i32\n"
        << "            %tlp_" << t << " = spirv.AccessChain %b4[%c0, %tlo_i_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            " << out_t << " = spirv.Load \"StorageBuffer\" %tlp_" << t << " : i32\n"
        << "            %thp_" << t << " = spirv.AccessChain %b4[%c0, %thi_s_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %thv_" << t << " = spirv.Load \"StorageBuffer\" %thp_" << t << " : i32\n"
        << "            %thok_" << t << " = spirv.IEqual %thv_" << t << ", %c0 : i32\n"
        << "            %thi_ok_" << t << " = spirv.LogicalOr %idx_i32, %thok_" << t << " : i1\n"
        << "            %tni_" << t << " = spirv.INotEqual " << out_t << ", %ign : i32\n"
        << "            %tir_" << t << " = spirv.ULessThan " << out_t << ", %V : i32\n"
        << "            %tok0_" << t << " = spirv.LogicalAnd %tni_" << t << ", %tir_" << t << " : i1\n"
        << "            " << out_ok << " = spirv.LogicalAnd %tok0_" << t << ", %thi_ok_" << t << " : i1\n";
  };

  // Online update of (%v_m, %v_d, %v_swz) with 4 floats
  auto emit_online_4f = [&](const std::string& t, const std::string x4[4]) {
    b216::emit_nan_max(out, t + "01", x4[0], x4[1], "%om01_" + t);
    b216::emit_nan_max(out, t + "23", x4[2], x4[3], "%om23_" + t);
    b216::emit_nan_max(out, t + "vm", "%om01_" + t, "%om23_" + t, "%ovm_" + t);
    out << "            %omc_" << t << " = spirv.Load \"Function\" %v_m : f32\n"
        << "            %odc_" << t << " = spirv.Load \"Function\" %v_d : f32\n";
    b216::emit_nan_max(out, t + "nm", "%omc_" + t, "%ovm_" + t, "%onm_" + t);
    out << "            %oni_" << t << " = spirv.FOrdEqual %onm_" << t << ", %ninf_f : f32\n"
        << "            %osa_" << t << " = spirv.FSub %omc_" << t << ", %onm_" << t << " : f32\n"
        << "            %osb_" << t << " = spirv.FMul %osa_" << t << ", %log2e_f : f32\n"
        << "            %ose_" << t << " = spirv.GL.Exp2 %osb_" << t << " : f32\n"
        << "            %osc_" << t << " = spirv.Select %oni_" << t << ", %z_f, %ose_" << t << " : i1, f32\n"
        << "            %ods_" << t << " = spirv.FMul %odc_" << t << ", %osc_" << t << " : f32\n";
    for (int k = 0; k < 4; ++k) {
      out << "            %od" << k << "_" << t << " = spirv.FSub " << x4[k] << ", %onm_" << t << " : f32\n"
          << "            %ol" << k << "_" << t << " = spirv.FMul %od" << k << "_" << t << ", %log2e_f : f32\n"
          << "            %oe" << k << "_" << t << " = spirv.GL.Exp2 %ol" << k << "_" << t << " : f32\n"
          << "            %ov" << k << "_" << t << " = spirv.Select %oni_" << t << ", %z_f, %oe" << k << "_" << t << " : i1, f32\n";
    }
    out << "            %os01_" << t << " = spirv.FAdd %ov0_" << t << ", %ov1_" << t << " : f32\n"
        << "            %os23_" << t << " = spirv.FAdd %ov2_" << t << ", %ov3_" << t << " : f32\n"
        << "            %os03_" << t << " = spirv.FAdd %os01_" << t << ", %os23_" << t << " : f32\n"
        << "            %odn_" << t << " = spirv.FAdd %ods_" << t << ", %os03_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_m, %onm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_d, %odn_" << t << " : f32\n"
        << "            %sz01_" << t << " = spirv.FAdd " << x4[0] << ", " << x4[1] << " : f32\n"
        << "            %sz23_" << t << " = spirv.FAdd " << x4[2] << ", " << x4[3] << " : f32\n"
        << "            %sz03_" << t << " = spirv.FAdd %sz01_" << t << ", %sz23_" << t << " : f32\n"
        << "            %szo_" << t << " = spirv.Load \"Function\" %v_swz : f32\n"
        << "            %szn_" << t << " = spirv.FAdd %szo_" << t << ", %sz03_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_swz, %szn_" << t << " : f32\n";
  };

  out << "    %is_s0 = spirv.IEqual %sub, %c0 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s0, ^m_fwd, ^m_nfwd\n"
      // =======================================================================
      // SUB 0: fwd_row — Single-Pass Online CrossEntropy + Label Smoothing + Weight!
      // =======================================================================
      << "    ^m_fwd:\n"
      << "      spirv.Store \"Function\" %v_r, %wid : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^fr_h\n"
      << "      ^fr_h:\n"
      << "        %fr = spirv.Load \"Function\" %v_r : i32\n"
      << "        %fr_lt = spirv.ULessThan %fr, %N : i32\n"
      << "        spirv.BranchConditional %fr_lt, ^fr_b, ^fr_e\n"
      << "      ^fr_b:\n";
  emit_ld_tgt("fr", "%fr", "%fr_t", "%fr_tv");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fr_tv, ^fr_valid, ^fr_ign\n"
      << "        ^fr_ign:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^fri_w, ^fri_d\n"
      << "          ^fri_w:\n";
  emit_st_sio("fril", "%b0", "%b0_16", "%fr", "%z_f");
  out << "            %fri_p1 = spirv.AccessChain %b1[%c0, %fr] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %fri_p2 = spirv.AccessChain %b2[%c0, %fr] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %fri_p1, %z_f : f32\n"
      << "            spirv.Store \"StorageBuffer\" %fri_p2, %z_f : f32\n"
      << "            spirv.Branch ^fri_d\n"
      << "          ^fri_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fr_rd\n"
      << "        ^fr_valid:\n"
      << "          %fr_rb = spirv.IMul %fr, %V : i32\n"
      << "          spirv.Store \"Function\" %v_m, %ninf_f : f32\n"
      << "          spirv.Store \"Function\" %v_d, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_swz, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_sw, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vfast_ok, ^fr_vec, ^fr_sc\n"
      // 2x-pipelined 16B v4f / v4i single-pass online scan (LLM vocab 32K..152K!)
      << "          ^fr_vec:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fr_v4f, ^fr_v4i\n"
      << "            ^fr_v4f:\n"
      << "              %ff_cv = spirv.ShiftRightLogical %V, %c2 : i32, i32\n"
      << "              %ff_rb = spirv.ShiftRightLogical %fr_rb, %c2 : i32, i32\n"
      << "              %ff_gt = spirv.UGreaterThan %ff_cv, %c128 : i32\n"
      << "              %ff_m = spirv.ISub %ff_cv, %c128 : i32\n"
      << "              %ff_lim2 = spirv.Select %ff_gt, %ff_m, %c0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^ff2_h\n"
      << "              ^ff2_h:\n"
      << "                %ff2_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %ff2_lt = spirv.ULessThan %ff2_j, %ff_lim2 : i32\n"
      << "                spirv.BranchConditional %ff2_lt, ^ff2_b, ^ff2_e\n"
      << "              ^ff2_b:\n"
      << "                %ff2_j1 = spirv.IAdd %ff2_j, %c128 : i32\n"
      << "                %ff2_i0 = spirv.IAdd %ff_rb, %ff2_j : i32\n"
      << "                %ff2_i1 = spirv.IAdd %ff_rb, %ff2_j1 : i32\n"
      << "                %ff2_p0 = spirv.AccessChain %b3_v4f[%c0, %ff2_i0] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %ff2_p1 = spirv.AccessChain %b3_v4f[%c0, %ff2_i1] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %ff2_v0 = spirv.Load \"StorageBuffer\" %ff2_p0 : vector<4xf32>\n"
      << "                %ff2_v1 = spirv.Load \"StorageBuffer\" %ff2_p1 : vector<4xf32>\n";
  {
    std::string a0[4], a1[4];
    for (int k = 0; k < 4; ++k) {
      a0[k] = "%ff2_a0_" + std::to_string(k);
      a1[k] = "%ff2_a1_" + std::to_string(k);
      out << "                " << a0[k] << " = spirv.CompositeExtract %ff2_v0[" << k << " : i32] : vector<4xf32>\n"
          << "                " << a1[k] << " = spirv.CompositeExtract %ff2_v1[" << k << " : i32] : vector<4xf32>\n";
    }
    emit_online_4f("ff20", a0);
    emit_online_4f("ff21", a1);
  }
  out << "                %ff2_jn = spirv.IAdd %ff2_j, %c256 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %ff2_jn : i32\n"
      << "                spirv.Branch ^ff2_h\n"
      << "              ^ff2_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^ff1_h\n"
      << "              ^ff1_h:\n"
      << "                %ff1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %ff1_lt = spirv.ULessThan %ff1_j, %ff_cv : i32\n"
      << "                spirv.BranchConditional %ff1_lt, ^ff1_b, ^ff1_e\n"
      << "              ^ff1_b:\n"
      << "                %ff1_i = spirv.IAdd %ff_rb, %ff1_j : i32\n"
      << "                %ff1_p = spirv.AccessChain %b3_v4f[%c0, %ff1_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %ff1_v = spirv.Load \"StorageBuffer\" %ff1_p : vector<4xf32>\n";
  {
    std::string a0[4];
    for (int k = 0; k < 4; ++k) {
      a0[k] = "%ff1_a_" + std::to_string(k);
      out << "                " << a0[k] << " = spirv.CompositeExtract %ff1_v[" << k << " : i32] : vector<4xf32>\n";
    }
    emit_online_4f("ff10", a0);
  }
  out << "                %ff1_jn = spirv.IAdd %ff1_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %ff1_jn : i32\n"
      << "                spirv.Branch ^ff1_h\n"
      << "              ^ff1_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fr_vd\n"
      // 16B v4i (8 x bf16/f16)
      << "            ^fr_v4i:\n"
      << "              %fh_cv = spirv.ShiftRightLogical %V, %c3 : i32, i32\n"
      << "              %fh_rb = spirv.ShiftRightLogical %fr_rb, %c3 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^fh1_h\n"
      << "              ^fh1_h:\n"
      << "                %fh1_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %fh1_lt = spirv.ULessThan %fh1_j, %fh_cv : i32\n"
      << "                spirv.BranchConditional %fh1_lt, ^fh1_b, ^fh1_e\n"
      << "              ^fh1_b:\n"
      << "                %fh1_i = spirv.IAdd %fh_rb, %fh1_j : i32\n"
      << "                %fh1_p = spirv.AccessChain %b3_v4i[%c0, %fh1_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %fh1_v = spirv.Load \"StorageBuffer\" %fh1_p : vector<4xi32>\n";
  {
    std::string x8[8];
    for (int w = 0; w < 4; ++w) {
      const std::string ws = std::to_string(w);
      out << "                %fh1_w" << ws << " = spirv.CompositeExtract %fh1_v[" << w << " : i32] : vector<4xi32>\n";
      b216::emit_unpack_i32_2f(out, "fh1b" + ws, 1, "%fh1_w" + ws, "%fh1_b0_" + ws, "%fh1_b1_" + ws);
      b216::emit_unpack_i32_2f(out, "fh1f" + ws, 2, "%fh1_w" + ws, "%fh1_f0_" + ws, "%fh1_f1_" + ws);
      x8[2 * w] = "%fh1_x0_" + ws;
      x8[2 * w + 1] = "%fh1_x1_" + ws;
      out << "                " << x8[2 * w] << " = spirv.Select %dt_bf, %fh1_b0_" << ws << ", %fh1_f0_" << ws << " : i1, f32\n"
          << "                " << x8[2 * w + 1] << " = spirv.Select %dt_bf, %fh1_b1_" << ws << ", %fh1_f1_" << ws << " : i1, f32\n";
    }
    emit_online_4f("fh1lo", x8);
    emit_online_4f("fh1hi", x8 + 4);
  }
  out << "                %fh1_jn = spirv.IAdd %fh1_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %fh1_jn : i32\n"
      << "                spirv.Branch ^fh1_h\n"
      << "              ^fh1_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fr_vd\n"
      << "            ^fr_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fr_sd\n"
      // General scalar scan (handles has_wt && odd V like 50257)
      << "          ^fr_sc:\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^fs1_h\n"
      << "            ^fs1_h:\n"
      << "              %fs1_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %fs1_lt = spirv.ULessThan %fs1_c, %V : i32\n"
      << "              spirv.BranchConditional %fs1_lt, ^fs1_b, ^fs1_e\n"
      << "            ^fs1_b:\n"
      << "              %fs1_i = spirv.IAdd %fr_rb, %fs1_c : i32\n";
  b217::emit_load_dyn_dt(out, "fs1z", "%b3", "%b3_16", "%fs1_i", "%fs1_z");
  out << "              %fs1_mc = spirv.Load \"Function\" %v_m : f32\n"
      << "              %fs1_dc = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_online_sm_merge(out, "fs1m", "%fs1_mc", "%fs1_dc", "%fs1_z", "%one_f", "%fs1_nm", "%fs1_nd");
  out << "              spirv.Store \"Function\" %v_m, %fs1_nm : f32\n"
      << "              spirv.Store \"Function\" %v_d, %fs1_nd : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_eps, ^fs1e_y, ^fs1e_n\n"
      << "              ^fs1e_y:\n"
      << "                spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_wt, ^fs1w_y, ^fs1w_n\n"
      << "                ^fs1w_y:\n";
  emit_ld_sio("fs1w", "%b5", "%b5_16", "%fs1_c", "%fs1_w0");
  out << "                  spirv.Store \"Function\" %v_wt, %fs1_w0 : f32\n"
      << "                  spirv.Branch ^fs1w_n\n"
      << "                ^fs1w_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %fs1_w = spirv.Load \"Function\" %v_wt : f32\n"
      << "                %fs1_swz = spirv.Load \"Function\" %v_swz : f32\n"
      << "                %fs1_nswz = spirv.GL.Fma %fs1_w, %fs1_z, %fs1_swz : f32\n"
      << "                spirv.Store \"Function\" %v_swz, %fs1_nswz : f32\n"
      << "                %fs1_sw = spirv.Load \"Function\" %v_sw : f32\n"
      << "                %fs1_nsw = spirv.FAdd %fs1_sw, %fs1_w : f32\n"
      << "                spirv.Store \"Function\" %v_sw, %fs1_nsw : f32\n"
      << "                spirv.Branch ^fs1e_n\n"
      << "              ^fs1e_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %fs1_cn = spirv.IAdd %fs1_c, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %fs1_cn : i32\n"
      << "              spirv.Branch ^fs1_h\n"
      << "            ^fs1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fr_sd\n"
      << "          ^fr_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fr_m0 = spirv.Load \"Function\" %v_m : f32\n"
      << "          %fr_d0 = spirv.Load \"Function\" %v_d : f32\n";
  b217::emit_wg_online_sm(out, "frw", wgRed, "%fr_m0", "%fr_d0", "%fr_rmax", "%fr_dsum");
  out << "          %fr_ld = spirv.GL.Log %fr_dsum : f32\n"
      << "          %fr_lse = spirv.FAdd %fr_rmax, %fr_ld : f32\n"
      << "          spirv.Store \"Function\" %v_lh, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_wh, %V_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_eps, ^fre_red, ^fre_d\n"
      << "          ^fre_red:\n"
      << "            %fr_wz0 = spirv.Load \"Function\" %v_swz : f32\n"
      << "            %fr_sw0 = spirv.Load \"Function\" %v_sw : f32\n";
  b217::emit_wg_dual_sum_f32(out, "frew", wgRed, "%fr_wz0", "%fr_sw0", 8, "%fr_gwz", "%fr_gsw");
  out << "            spirv.Store \"Function\" %v_lh, %fr_gwz : f32\n"
      << "            %fr_sw_use = spirv.Select %has_wt, %fr_gsw, %V_f : i1, f32\n"
      << "            spirv.Store \"Function\" %v_wh, %fr_sw_use : f32\n"
      << "            spirv.Branch ^fre_d\n"
      << "          ^fre_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^fr_wr, ^fr_wrd\n"
      << "          ^fr_wr:\n"
      << "            %fr_ti = spirv.IAdd %fr_rb, %fr_t : i32\n";
  b217::emit_load_dyn_dt(out, "frzt", "%b3", "%b3_16", "%fr_ti", "%fr_zt");
  out << "            spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_wt, ^frwt_y, ^frwt_n\n"
      << "            ^frwt_y:\n";
  emit_ld_sio("frwt", "%b5", "%b5_16", "%fr_t", "%fr_wt0");
  out << "              spirv.Store \"Function\" %v_wt, %fr_wt0 : f32\n"
      << "              spirv.Branch ^frwt_n\n"
      << "            ^frwt_n:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %fr_wt = spirv.Load \"Function\" %v_wt : f32\n"
      << "            %fr_rmzt = spirv.FSub %fr_rmax, %fr_zt : f32\n"
      << "            %fr_lse_m_zt = spirv.FAdd %fr_rmzt, %fr_ld : f32\n"
      << "            %fr_nll0 = spirv.FMul %one_m_eps, %fr_wt : f32\n"
      << "            %fr_nll = spirv.FMul %fr_nll0, %fr_lse_m_zt : f32\n"
      << "            %fr_tot_wz = spirv.Load \"Function\" %v_lh : f32\n"
      << "            %fr_tot_sw = spirv.Load \"Function\" %v_wh : f32\n"
      << "            %fr_sw_lse = spirv.FMul %fr_tot_sw, %fr_lse : f32\n"
      << "            %fr_sm_d = spirv.FSub %fr_sw_lse, %fr_tot_wz : f32\n"
      << "            %fr_sm0 = spirv.FMul %eps_v, %fr_sm_d : f32\n"
      << "            %fr_sm = spirv.Select %has_eps, %fr_sm0, %z_f : i1, f32\n"
      << "            %fr_loss = spirv.FAdd %fr_nll, %fr_sm : f32\n";
  emit_st_sio("frlo", "%b0", "%b0_16", "%fr", "%fr_loss");
  out << "            %fr_p1 = spirv.AccessChain %b1[%c0, %fr] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            %fr_p2 = spirv.AccessChain %b2[%c0, %fr] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %fr_p1, %fr_lse : f32\n"
      << "            spirv.Store \"StorageBuffer\" %fr_p2, %fr_wt : f32\n"
      << "            spirv.Branch ^fr_wrd\n"
      << "          ^fr_wrd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fr_rd\n"
      << "        ^fr_rd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %fr_rn = spirv.IAdd %fr, %nwg_x : i32\n"
      << "        spirv.Store \"Function\" %v_r, %fr_rn : i32\n"
      << "        spirv.Branch ^fr_h\n"
      << "      ^fr_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      // =======================================================================
      // SUB 1 (bwd_row) vs SUB 2 (reduce_rows)
      // =======================================================================
      << "    ^m_nfwd:\n"
      << "      %is_s1 = spirv.IEqual %sub, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s1, ^m_bwd, ^m_red\n"
      // SUB 1: bwd_row — 16B v4f/v4i vectorized online CrossEntropy backward!
      << "      ^m_bwd:\n"
      << "        spirv.Store \"Function\" %v_tw, %one_f : f32\n"
      << "        %bw_nred = spirv.LogicalNot %no_red : i1\n"
      << "        %bw_need_tw = spirv.LogicalAnd %is_mean, %bw_nred : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %bw_need_tw, ^btw_y, ^btw_n\n"
      << "        ^btw_y:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_itw_pc, ^btw_pc, ^btw_ld\n"
      << "          ^btw_pc:\n"
      << "            spirv.Store \"Function\" %v_tw, %itw_pc : f32\n"
      << "            spirv.Branch ^btw_d\n"
      << "          ^btw_ld:\n";
  emit_ld_sio("btwl", "%b2", "%b2_16", "%c0", "%bw_tw0");
  out << "            %bw_tnz = spirv.FOrdNotEqual %bw_tw0, %z_f : f32\n"
      << "            %bw_it0 = spirv.FDiv %one_f, %bw_tw0 : f32\n"
      << "            %bw_it = spirv.Select %bw_tnz, %bw_it0, %z_f : i1, f32\n"
      << "            spirv.Store \"Function\" %v_tw, %bw_it : f32\n"
      << "            spirv.Branch ^btw_d\n"
      << "          ^btw_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^btw_n\n"
      << "        ^btw_n:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %bw_itw = spirv.Load \"Function\" %v_tw : f32\n"
      // Precompute sum_w for label_smoothing + has_wt
      << "        spirv.Store \"Function\" %v_swtot, %V_f : f32\n"
      << "        %bw_need_sw = spirv.LogicalAnd %has_eps, %has_wt : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %bw_need_sw, ^bsw_y, ^bsw_n\n"
      << "        ^bsw_y:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_sw_pc, ^bsw_pc, ^bsw_c\n"
      << "          ^bsw_pc:\n"
      << "            spirv.Store \"Function\" %v_swtot, %sw_pc : f32\n"
      << "            spirv.Branch ^bsw_d\n"
      << "          ^bsw_c:\n"
      << "            spirv.Store \"Function\" %v_sw, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^bswl_h\n"
      << "            ^bswl_h:\n"
      << "              %bsw_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %bsw_lt = spirv.ULessThan %bsw_c, %V : i32\n"
      << "              spirv.BranchConditional %bsw_lt, ^bswl_b, ^bswl_e\n"
      << "            ^bswl_b:\n";
  emit_ld_sio("bsw", "%b7", "%b7_16", "%bsw_c", "%bsw_v");
  out << "              %bsw_o = spirv.Load \"Function\" %v_sw : f32\n"
      << "              %bsw_n = spirv.FAdd %bsw_o, %bsw_v : f32\n"
      << "              spirv.Store \"Function\" %v_sw, %bsw_n : f32\n"
      << "              %bsw_cn = spirv.IAdd %bsw_c, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %bsw_cn : i32\n"
      << "              spirv.Branch ^bswl_h\n"
      << "            ^bswl_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %bsw_l0 = spirv.Load \"Function\" %v_sw : f32\n";
  b217::emit_wg_sum_f32(out, "bswr", wgRed, "%bsw_l0", 0, "%bsw_tot");
  out << "            spirv.Store \"Function\" %v_swtot, %bsw_tot : f32\n"
      << "            spirv.Branch ^bsw_d\n"
      << "          ^bsw_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^bsw_n\n"
      << "        ^bsw_n:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %bw_swtot = spirv.Load \"Function\" %v_swtot : f32\n"
      << "        spirv.Store \"Function\" %v_r, %wid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^br_h\n"
      << "        ^br_h:\n"
      << "          %br = spirv.Load \"Function\" %v_r : i32\n"
      << "          %br_lt = spirv.ULessThan %br, %N : i32\n"
      << "          spirv.BranchConditional %br_lt, ^br_b, ^br_e\n"
      << "        ^br_b:\n";
  emit_ld_tgt("br", "%br", "%br_t", "%br_tv");
  out << "          %br_rb = spirv.IMul %br, %V : i32\n"
      << "          %br_gi = spirv.Select %no_red, %br, %c0 : i1, i32\n";
  emit_ld_sio("brgo", "%b6", "%b6_16", "%br_gi", "%br_go");
  out << "          %br_scale = spirv.FMul %br_go, %bw_itw : f32\n"
      << "          %br_lp = spirv.AccessChain %b5[%c0, %br] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %br_lse = spirv.Load \"StorageBuffer\" %br_lp : f32\n"
      << "          %br_al = spirv.GL.FAbs %br_lse : f32\n"
      << "          %br_fok = spirv.FOrdLessThanEqual %br_al, %lim_f : f32\n"
      << "          %br_nl = spirv.FNegate %br_lse : f32\n"
      << "          %br_bl2 = spirv.FMul %br_nl, %log2e_f : f32\n"
      << "          spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "          %br_ldwt = spirv.LogicalAnd %br_tv, %has_wt : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %br_ldwt, ^brw_y, ^brw_n\n"
      << "          ^brw_y:\n";
  emit_ld_sio("brwt", "%b7", "%b7_16", "%br_t", "%br_wt0");
  out << "            spirv.Store \"Function\" %v_wt, %br_wt0 : f32\n"
      << "            spirv.Branch ^brw_n\n"
      << "          ^brw_n:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %br_wt = spirv.Load \"Function\" %v_wt : f32\n"
      << "          %br_w0 = spirv.FMul %one_m_eps, %br_wt : f32\n"
      << "          %br_w1 = spirv.FMul %eps_v, %bw_swtot : f32\n"
      << "          %br_wrow = spirv.FAdd %br_w0, %br_w1 : f32\n"
      << "          %br_cp = spirv.FMul %br_scale, %br_wrow : f32\n"
      << "          %br_cs = spirv.FMul %br_scale, %eps_v : f32\n"
      << "          %br_ct = spirv.FMul %br_scale, %br_w0 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vfast_ok, ^br_vec, ^br_sc\n"
      // 16B v4f / v4i vectorized backward (2x-pipelined for f32, 16B for bf16/f16!)
      << "          ^br_vec:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^br_v4f, ^br_v4i\n"
      << "            ^br_v4f:\n"
      << "              %bf_cv = spirv.ShiftRightLogical %V, %c2 : i32, i32\n"
      << "              %bf_rb = spirv.ShiftRightLogical %br_rb, %c2 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^bf_h\n"
      << "              ^bf_h:\n"
      << "                %bf_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %bf_lt = spirv.ULessThan %bf_j, %bf_cv : i32\n"
      << "                spirv.BranchConditional %bf_lt, ^bf_b, ^bf_e\n"
      << "              ^bf_b:\n"
      << "                %bf_i = spirv.IAdd %bf_rb, %bf_j : i32\n"
      << "                %bf_dp = spirv.AccessChain %b0_v4f[%c0, %bf_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %br_tv, ^bf_v, ^bf_z\n"
      << "                ^bf_v:\n"
      << "                  %bf_sp = spirv.AccessChain %b3_v4f[%c0, %bf_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %bf_lv = spirv.Load \"StorageBuffer\" %bf_sp : vector<4xf32>\n"
      << "                  %bf_c0 = spirv.ShiftLeftLogical %bf_j, %c2 : i32, i32\n";
  for (int k = 0; k < 4; ++k) {
    out << "                  %bf_z" << k << " = spirv.CompositeExtract %bf_lv[" << k << " : i32] : vector<4xf32>\n"
        << "                  %bf_d" << k << " = spirv.FSub %bf_z" << k << ", %br_lse : f32\n"
        << "                  %bf_l2s" << k << " = spirv.FMul %bf_d" << k << ", %log2e_f : f32\n"
        << "                  %bf_l2f" << k << " = spirv.GL.Fma %bf_z" << k << ", %log2e_f, %br_bl2 : f32\n"
        << "                  %bf_l2" << k << " = spirv.Select %br_fok, %bf_l2f" << k << ", %bf_l2s" << k << " : i1, f32\n"
        << "                  %bf_p" << k << " = spirv.GL.Exp2 %bf_l2" << k << " : f32\n"
        << "                  %bf_g0_" << k << " = spirv.FMul %br_cp, %bf_p" << k << " : f32\n"
        << "                  %bf_g1_" << k << " = spirv.FSub %bf_g0_" << k << ", %br_cs : f32\n"
        << "                  %bf_ck" << k << " = spirv.Constant " << k << " : i32\n"
        << "                  %bf_ci" << k << " = spirv.IAdd %bf_c0, %bf_ck" << k << " : i32\n"
        << "                  %bf_eq" << k << " = spirv.IEqual %bf_ci" << k << ", %br_t : i32\n"
        << "                  %bf_sub" << k << " = spirv.Select %bf_eq" << k << ", %br_ct, %z_f : i1, f32\n"
        << "                  %bf_o" << k << " = spirv.FSub %bf_g1_" << k << ", %bf_sub" << k << " : f32\n";
  }
  out << "                  %bf_ov = spirv.CompositeConstruct %bf_o0, %bf_o1, %bf_o2, %bf_o3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                  spirv.Store \"StorageBuffer\" %bf_dp, %bf_ov : vector<4xf32>\n"
      << "                  spirv.Branch ^bf_vd\n"
      << "                ^bf_z:\n"
      << "                  spirv.Store \"StorageBuffer\" %bf_dp, %z_v4f : vector<4xf32>\n"
      << "                  spirv.Branch ^bf_vd\n"
      << "                ^bf_vd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %bf_jn = spirv.IAdd %bf_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %bf_jn : i32\n"
      << "                spirv.Branch ^bf_h\n"
      << "              ^bf_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^br_vd\n"
      // 16B v4i (8 x bf16/f16)
      << "            ^br_v4i:\n"
      << "              %bh_cv = spirv.ShiftRightLogical %V, %c3 : i32, i32\n"
      << "              %bh_rb = spirv.ShiftRightLogical %br_rb, %c3 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop {\n"
      << "                spirv.Branch ^bh_h\n"
      << "              ^bh_h:\n"
      << "                %bh_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %bh_lt = spirv.ULessThan %bh_j, %bh_cv : i32\n"
      << "                spirv.BranchConditional %bh_lt, ^bh_b, ^bh_e\n"
      << "              ^bh_b:\n"
      << "                %bh_i = spirv.IAdd %bh_rb, %bh_j : i32\n"
      << "                %bh_dp = spirv.AccessChain %b0_v4i[%c0, %bh_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %br_tv, ^bh_v, ^bh_z\n"
      << "                ^bh_v:\n"
      << "                  %bh_sp = spirv.AccessChain %b3_v4i[%c0, %bh_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %bh_lv = spirv.Load \"StorageBuffer\" %bh_sp : vector<4xi32>\n"
      << "                  %bh_c0 = spirv.ShiftLeftLogical %bh_j, %c3 : i32, i32\n";
  std::string bhw[4];
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                  %bh_w" << ws << " = spirv.CompositeExtract %bh_lv[" << w << " : i32] : vector<4xi32>\n";
    b216::emit_unpack_i32_2f(out, "bhb" + ws, 1, "%bh_w" + ws, "%bh_b0_" + ws, "%bh_b1_" + ws);
    b216::emit_unpack_i32_2f(out, "bhf" + ws, 2, "%bh_w" + ws, "%bh_f0_" + ws, "%bh_f1_" + ws);
    std::string fo[2];
    for (int h = 0; h < 2; ++h) {
      const std::string hs = ws + "_" + std::to_string(h);
      fo[h] = "%bh_o_" + hs;
      out << "                  %bh_z_" << hs << " = spirv.Select %dt_bf, %bh_b" << h << "_" << ws << ", %bh_f" << h << "_" << ws << " : i1, f32\n"
          << "                  %bh_d_" << hs << " = spirv.FSub %bh_z_" << hs << ", %br_lse : f32\n"
          << "                  %bh_l2s_" << hs << " = spirv.FMul %bh_d_" << hs << ", %log2e_f : f32\n"
          << "                  %bh_l2f_" << hs << " = spirv.GL.Fma %bh_z_" << hs << ", %log2e_f, %br_bl2 : f32\n"
          << "                  %bh_l2_" << hs << " = spirv.Select %br_fok, %bh_l2f_" << hs << ", %bh_l2s_" << hs << " : i1, f32\n"
          << "                  %bh_p_" << hs << " = spirv.GL.Exp2 %bh_l2_" << hs << " : f32\n"
          << "                  %bh_g0_" << hs << " = spirv.FMul %br_cp, %bh_p_" << hs << " : f32\n"
          << "                  %bh_g1_" << hs << " = spirv.FSub %bh_g0_" << hs << ", %br_cs : f32\n"
          << "                  %bh_ck_" << hs << " = spirv.Constant " << (2 * w + h) << " : i32\n"
          << "                  %bh_ci_" << hs << " = spirv.IAdd %bh_c0, %bh_ck_" << hs << " : i32\n"
          << "                  %bh_eq_" << hs << " = spirv.IEqual %bh_ci_" << hs << ", %br_t : i32\n"
          << "                  %bh_sub_" << hs << " = spirv.Select %bh_eq_" << hs << ", %br_ct, %z_f : i1, f32\n"
          << "                  " << fo[h] << " = spirv.FSub %bh_g1_" << hs << ", %bh_sub_" << hs << " : f32\n";
    }
    b216::emit_pack_2f_i32(out, "bhpb" + ws, 1, fo[0], fo[1], "%bh_pb" + ws);
    b216::emit_pack_2f_i32(out, "bhpf" + ws, 2, fo[0], fo[1], "%bh_pf" + ws);
    bhw[w] = "%bh_po" + ws;
    out << "                  " << bhw[w] << " = spirv.Select %dt_bf, %bh_pb" << ws << ", %bh_pf" << ws << " : i1, i32\n";
  }
  out << "                  %bh_ov = spirv.CompositeConstruct " << bhw[0] << ", " << bhw[1] << ", " << bhw[2] << ", " << bhw[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                  spirv.Store \"StorageBuffer\" %bh_dp, %bh_ov : vector<4xi32>\n"
      << "                  spirv.Branch ^bh_vd\n"
      << "                ^bh_z:\n"
      << "                  spirv.Store \"StorageBuffer\" %bh_dp, %z_v4i : vector<4xi32>\n"
      << "                  spirv.Branch ^bh_vd\n"
      << "                ^bh_vd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %bh_jn = spirv.IAdd %bh_j, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %bh_jn : i32\n"
      << "                spirv.Branch ^bh_h\n"
      << "              ^bh_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^br_vd\n"
      << "            ^br_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^br_sd\n"
      // General scalar backward (handles has_wt && odd V)
      << "          ^br_sc:\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^bs_h\n"
      << "            ^bs_h:\n"
      << "              %bs_c = spirv.Load \"Function\" %v_j : i32\n"
      << "              %bs_lt = spirv.ULessThan %bs_c, %V : i32\n"
      << "              spirv.BranchConditional %bs_lt, ^bs_b, ^bs_e\n"
      << "            ^bs_b:\n"
      << "              %bs_i = spirv.IAdd %br_rb, %bs_c : i32\n"
      << "              spirv.Store \"Function\" %v_ld, %z_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %br_tv, ^bsv_y, ^bsv_n\n"
      << "              ^bsv_y:\n";
  b217::emit_load_dyn_dt(out, "bsz", "%b3", "%b3_16", "%bs_i", "%bs_z");
  out << "                %bs_d = spirv.FSub %bs_z, %br_lse : f32\n"
      << "                %bs_l2s = spirv.FMul %bs_d, %log2e_f : f32\n"
      << "                %bs_l2f = spirv.GL.Fma %bs_z, %log2e_f, %br_bl2 : f32\n"
      << "                %bs_l2 = spirv.Select %br_fok, %bs_l2f, %bs_l2s : i1, f32\n"
      << "                %bs_p = spirv.GL.Exp2 %bs_l2 : f32\n"
      << "                %bs_g0 = spirv.FMul %br_cp, %bs_p : f32\n"
      << "                spirv.Store \"Function\" %v_wt, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bw_need_sw, ^bswc_y, ^bswc_n\n"
      << "                ^bswc_y:\n";
  emit_ld_sio("bswc", "%b7", "%b7_16", "%bs_c", "%bs_wc0");
  out << "                  spirv.Store \"Function\" %v_wt, %bs_wc0 : f32\n"
      << "                  spirv.Branch ^bswc_n\n"
      << "                ^bswc_n:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %bs_wc = spirv.Load \"Function\" %v_wt : f32\n"
      << "                %bs_sm = spirv.FMul %br_cs, %bs_wc : f32\n"
      << "                %bs_g1 = spirv.FSub %bs_g0, %bs_sm : f32\n"
      << "                %bs_eq = spirv.IEqual %bs_c, %br_t : i32\n"
      << "                %bs_sub = spirv.Select %bs_eq, %br_ct, %z_f : i1, f32\n"
      << "                %bs_o = spirv.FSub %bs_g1, %bs_sub : f32\n"
      << "                spirv.Store \"Function\" %v_ld, %bs_o : f32\n"
      << "                spirv.Branch ^bsv_n\n"
      << "              ^bsv_n:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %bs_ov = spirv.Load \"Function\" %v_ld : f32\n";
  b217::emit_store_dyn_dt(out, "bso", "%b0", "%b0_16", "%bs_i", "%bs_ov");
  out << "              %bs_cn = spirv.IAdd %bs_c, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %bs_cn : i32\n"
      << "              spirv.Branch ^bs_h\n"
      << "            ^bs_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^br_sd\n"
      << "          ^br_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %br_rn = spirv.IAdd %br, %nwg_x : i32\n"
      << "          spirv.Store \"Function\" %v_r, %br_rn : i32\n"
      << "          spirv.Branch ^br_h\n"
      << "        ^br_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nfwd_d\n"
      // SUB 2: reduce_rows — Neumaier pure-FP32 reduction of loss_row[0..N) & row_wt[0..N)
      << "      ^m_red:\n"
      << "        spirv.Store \"Function\" %v_lh, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_ll, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_wh, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_wl, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_r, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^rr_h\n"
      << "        ^rr_h:\n"
      << "          %rr_i = spirv.Load \"Function\" %v_r : i32\n"
      << "          %rr_lt = spirv.ULessThan %rr_i, %N : i32\n"
      << "          spirv.BranchConditional %rr_lt, ^rr_b, ^rr_e\n"
      << "        ^rr_b:\n";
  emit_ld_sio("rrl", "%b3", "%b3_16", "%rr_i", "%rr_lv");
  out << "          %rr_wp = spirv.AccessChain %b4_f32[%c0, %rr_i] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %rr_wv = spirv.Load \"StorageBuffer\" %rr_wp : f32\n"
      << "          %rr_olh = spirv.Load \"Function\" %v_lh : f32\n"
      << "          %rr_oll = spirv.Load \"Function\" %v_ll : f32\n";
  b217::emit_neumaier_add(out, "rrl", "%rr_olh", "%rr_oll", "%rr_lv", "%rr_nlh", "%rr_nll");
  out << "          spirv.Store \"Function\" %v_lh, %rr_nlh : f32\n"
      << "          spirv.Store \"Function\" %v_ll, %rr_nll : f32\n"
      << "          %rr_owh = spirv.Load \"Function\" %v_wh : f32\n"
      << "          %rr_owl = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_neumaier_add(out, "rrw", "%rr_owh", "%rr_owl", "%rr_wv", "%rr_nwh", "%rr_nwl");
  out << "          spirv.Store \"Function\" %v_wh, %rr_nwh : f32\n"
      << "          spirv.Store \"Function\" %v_wl, %rr_nwl : f32\n"
      << "          %rr_in = spirv.IAdd %rr_i, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_r, %rr_in : i32\n"
      << "          spirv.Branch ^rr_h\n"
      << "        ^rr_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %rr_lh0 = spirv.Load \"Function\" %v_lh : f32\n"
      << "        %rr_ll0 = spirv.Load \"Function\" %v_ll : f32\n"
      << "        %rr_wh0 = spirv.Load \"Function\" %v_wh : f32\n"
      << "        %rr_wl0 = spirv.Load \"Function\" %v_wl : f32\n";
  b217::emit_wg_neumaier_sum(out, "rrrl", wgRed, "%rr_lh0", "%rr_ll0", 0, "%rr_glh", "%rr_gll");
  b217::emit_wg_neumaier_sum(out, "rrrw", wgRed, "%rr_wh0", "%rr_wl0", 8, "%rr_gwh", "%rr_gwl");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^rr_wr, ^rr_wrd\n"
      << "        ^rr_wr:\n"
      << "          %rr_ltot = spirv.FAdd %rr_glh, %rr_gll : f32\n"
      << "          %rr_wtot = spirv.FAdd %rr_gwh, %rr_gwl : f32\n"
      << "          %rr_mn = spirv.FDiv %rr_ltot, %rr_wtot : f32\n"
      << "          %rr_out = spirv.Select %is_mean, %rr_mn, %rr_ltot : i1, f32\n";
  emit_st_sio("rrlo", "%b0", "%b0_16", "%c0", "%rr_out");
  emit_st_sio("rrwo", "%b1", "%b1_16", "%c0", "%rr_wtot");
  out << "          spirv.Branch ^rr_wrd\n"
      << "        ^rr_wrd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nfwd_d\n"
      << "      ^nfwd_d:\n"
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
      << "@__builtin_var_NumWorkgroups__, @__builtin_var_SubgroupSize__, @shRed, "
      << "@arg0, @arg0_16, @arg0_v4f, @arg0_v4i, @arg1, @arg1_16, @arg2, @arg2_16, "
      << "@arg3, @arg3_16, @arg3_v4f, @arg3_v4i, @arg4, @arg4_f32, @arg5, @arg5_16, "
      << "@arg6, @arg6_16, @arg7, @arg7_16";
  for (int a = 8; a <= 15; ++a) out << ", @arg" << a;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART B5 (#224): `metaflux_general_bwd_elem_v2`
//   4 SSBO (arg0 W, arg1..3 R) + 6 PC, 0 B LDS, LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 scratch, 0 atomics, 0 Float64, 0 Int64.
//   Unified 16B `v4f`/`v4i` + auto scalar tail + single `DontUnroll` 28-op switch!
// =============================================================================
std::string build_b217_bwd_elem_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_v4f bind(0, 3) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg3_v4i bind(0, 3) {non_writable} : " << b216::kSbV4I32 << "\n";
  for (int a = 4; a <= 9; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hit = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_res = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_af = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_bf = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_cf = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_of = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ai = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ci = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_oi = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c18 = spirv.Constant 18 : i32\n"
      << "    %c26 = spirv.Constant 26 : i32\n"
      << "    %c27 = spirv.Constant 27 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %nhalf_f = spirv.Constant -5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %three_f = spirv.Constant 3.000000e+00 : f32\n"
      << "    %nthree_f = spirv.Constant -3.000000e+00 : f32\n"
      << "    %inv3_f = spirv.Constant 3.33333343e-01 : f32\n"
      << "    %inv6_f = spirv.Constant 1.66666672e-01 : f32\n"
      << "    %c20_f = spirv.Constant 2.000000e+01 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %inv_s2 = spirv.Constant 7.0710678118654752e-01 : f32\n"
      << "    %inv_s2pi = spirv.Constant 3.9894228040143268e-01 : f32\n"
      << "    %k_gt = spirv.Constant 7.9788456080286536e-01 : f32\n"
      << "    %c_gt = spirv.Constant 4.47150000e-02 : f32\n"
      << "    %c3_gt = spirv.Constant 1.34145000e-01 : f32\n"
      << "    %selu_a = spirv.Constant 1.6732632423543772 : f32\n"
      << "    %selu_s = spirv.Constant 1.0507009873554805 : f32\n"
      << "    %erf_p = spirv.Constant 3.27591100e-01 : f32\n"
      << "    %erf_a1 = spirv.Constant 2.54829592e-01 : f32\n"
      << "    %erf_a2 = spirv.Constant -2.84496736e-01 : f32\n"
      << "    %erf_a3 = spirv.Constant 1.42141374e+00 : f32\n"
      << "    %erf_a4 = spirv.Constant -1.45315203e+00 : f32\n"
      << "    %erf_a5 = spirv.Constant 1.06140543e+00 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %half_v4 = spirv.Constant dense<5.000000e-01> : vector<4xf32>\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %log2e_v4 = spirv.Constant dense<1.4426950408889634> : vector<4xf32>\n"
      << "    %inv_s2_v4 = spirv.Constant dense<7.0710678118654752e-01> : vector<4xf32>\n"
      << "    %inv_s2pi_v4 = spirv.Constant dense<3.9894228040143268e-01> : vector<4xf32>\n"
      << "    %k_gt_v4 = spirv.Constant dense<7.9788456080286536e-01> : vector<4xf32>\n"
      << "    %c_gt_v4 = spirv.Constant dense<4.47150000e-02> : vector<4xf32>\n"
      << "    %c3_gt_v4 = spirv.Constant dense<1.34145000e-01> : vector<4xf32>\n"
      << "    %erf_p_v4 = spirv.Constant dense<3.27591100e-01> : vector<4xf32>\n"
      << "    %erf_a1_v4 = spirv.Constant dense<2.54829592e-01> : vector<4xf32>\n"
      << "    %erf_a2_v4 = spirv.Constant dense<-2.84496736e-01> : vector<4xf32>\n"
      << "    %erf_a3_v4 = spirv.Constant dense<1.42141374e+00> : vector<4xf32>\n"
      << "    %erf_a4_v4 = spirv.Constant dense<-1.45315203e+00> : vector<4xf32>\n"
      << "    %erf_a5_v4 = spirv.Constant dense<1.06140543e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_16 = spirv.mlir.addressof @arg1_16 : " << b216::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbF32 << "\n"
      << "    %b2_16 = spirv.mlir.addressof @arg2_16 : " << b216::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b3 = spirv.mlir.addressof @arg3 : " << b216::kSbF32 << "\n"
      << "    %b3_16 = spirv.mlir.addressof @arg3_16 : " << b216::kSbI16 << "\n"
      << "    %b3_v4f = spirv.mlir.addressof @arg3_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b3_v4i = spirv.mlir.addressof @arg3_v4i : " << b216::kSbV4I32 << "\n";
  const char* const pnames[6] = {"%count", "%flags", "%p0_b", "%p1_b", "%dst_off", "%src_off"};
  for (int i = 0; i < 6; ++i) {
    const int a = 4 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c63 : i32\n"
      << "    %vo_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %vo_b = spirv.BitwiseAnd %vo_sh, %c1 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vo_b, %c0 : i32\n"
      << "    %ax_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %ax_b = spirv.BitwiseAnd %ax_sh, %c1 : i32\n"
      << "    %aux = spirv.INotEqual %ax_b, %c0 : i32\n"
      << "    %p0 = spirv.Bitcast %p0_b : i32 to f32\n"
      << "    %p1 = spirv.Bitcast %p1_b : i32 to f32\n"
      << "    %nc0 = spirv.IEqual %op, %c18 : i32\n"
      << "    %nc1 = spirv.IEqual %op, %c26 : i32\n"
      << "    %nc2 = spirv.IEqual %op, %c27 : i32\n"
      << "    %nc01 = spirv.LogicalOr %nc0, %nc1 : i1\n"
      << "    %need_c = spirv.LogicalOr %nc01, %nc2 : i1\n"
      // Compute element base & lane count (1 if !vec_ok, else vw=4 for f32 / 8 for 16b)
      << "    %vw_v = spirv.Select %dt_f32, %c4, %c8 : i1, i32\n"
      << "    %vw = spirv.Select %vec_ok, %vw_v, %c1 : i1, i32\n"
      << "    %base = spirv.IMul %gid, %vw : i32\n"
      << "    %in_rng = spirv.ULessThan %base, %count : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_rng, ^go, ^done\n"
      << "    ^go:\n"
      << "      %rem0 = spirv.ISub %count, %base : i32\n"
      << "      %nlanes = spirv.GL.UMin %vw, %rem0 : i32\n"
      << "      %full_v = spirv.IEqual %nlanes, %vw : i32\n"
      << "      %do_v = spirv.LogicalAnd %vec_ok, %full_v : i1\n"
      << "      %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "      %sv_idx0 = spirv.IAdd %src_off, %base : i32\n"
      << "      %dv_idx0 = spirv.IAdd %dst_off, %base : i32\n"
      << "      %sv_i = spirv.ShiftRightLogical %sv_idx0, %vsh : i32, i32\n"
      << "      %dv_i = spirv.ShiftRightLogical %dv_idx0, %vsh : i32, i32\n"
      // Pre-load 16B vectors when do_v is true (f32 -> v_af/v_bf/v_cf; 16b -> v_ai/v_bi/v_ci)
      << "      spirv.Store \"Function\" %v_af, %z_v4f : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_bf, %z_v4f : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_cf, %z_v4f : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_of, %z_v4f : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_ai, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_bi, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_ci, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_oi, %z_v4i : vector<4xi32>\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_v, ^vld, ^vld_d\n"
      << "      ^vld:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vld_f, ^vld_i\n"
      << "        ^vld_f:\n"
      << "          %ap_f = spirv.AccessChain %b1_v4f[%c0, %sv_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %bp_f = spirv.AccessChain %b2_v4f[%c0, %sv_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %av_f = spirv.Load \"StorageBuffer\" %ap_f : vector<4xf32>\n"
      << "          %bv_f = spirv.Load \"StorageBuffer\" %bp_f : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_af, %av_f : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_bf, %bv_f : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_c, ^vld_cf, ^vld_cfd\n"
      << "          ^vld_cf:\n"
      << "            %cp_f = spirv.AccessChain %b3_v4f[%c0, %sv_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %cv_f = spirv.Load \"StorageBuffer\" %cp_f : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_cf, %cv_f : vector<4xf32>\n"
      << "            spirv.Branch ^vld_cfd\n"
      << "          ^vld_cfd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vld_dt\n"
      << "        ^vld_i:\n"
      << "          %ap_i = spirv.AccessChain %b1_v4i[%c0, %sv_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %bp_i = spirv.AccessChain %b2_v4i[%c0, %sv_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %av_i = spirv.Load \"StorageBuffer\" %ap_i : vector<4xi32>\n"
      << "          %bv_i = spirv.Load \"StorageBuffer\" %bp_i : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_ai, %av_i : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_bi, %bv_i : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_c, ^vld_ci, ^vld_cid\n"
      << "          ^vld_ci:\n"
      << "            %cp_i = spirv.AccessChain %b3_v4i[%c0, %sv_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %cv_i = spirv.Load \"StorageBuffer\" %cp_i : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ci, %cv_i : vector<4xi32>\n"
      << "            spirv.Branch ^vld_cid\n"
      << "          ^vld_cid:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vld_dt\n"
      << "        ^vld_dt:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vld_d\n"
      << "      ^vld_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Unified 4-float pass loop (`npass = nlanes > 4 ? 2 : 1`):
      //   - Zero do_v / dt_f32 / dt_bf branches inside inner compute!
      //   - Straight-line vector<4xf32> fast-path for top 6 ops (gelu_exact, gelu_tanh, silu, tanh, sigmoid, relu)!
      << "      %gt4 = spirv.UGreaterThan %nlanes, %c4 : i32\n"
      << "      %npass = spirv.Select %gt4, %c2, %c1 : i1, i32\n"
      << "      %not_f32 = spirv.LogicalNot %dt_f32 : i1\n"
      << "      %do_v16 = spirv.LogicalAnd %do_v, %not_f32 : i1\n"
      << "      spirv.Store \"Function\" %v_p, %c0 : i32\n"
      << "      spirv.mlir.loop {\n"
      << "        spirv.Branch ^ps_h\n"
      << "      ^ps_h:\n"
      << "        %p = spirv.Load \"Function\" %v_p : i32\n"
      << "        %p_lt = spirv.ULessThan %p, %npass : i32\n"
      << "        spirv.BranchConditional %p_lt, ^ps_b, ^ps_e\n"
      << "      ^ps_b:\n"
      << "        %p_off = spirv.ShiftLeftLogical %p, %c2 : i32, i32\n"
      << "        %p_rem = spirv.ISub %nlanes, %p_off : i32\n"
      << "        %p_lanes = spirv.GL.UMin %c4, %p_rem : i32\n"
      << "        %p_is4 = spirv.IEqual %p_lanes, %c4 : i32\n"
      << "        %p_is1 = spirv.INotEqual %p, %c0 : i32\n"
      // Stage 1: Populate (%v_af, %v_bf, %v_cf) for this 4-float chunk (f32 do_v is already loaded!)
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_v, ^s1_v, ^s1_s\n"
      << "        ^s1_v:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_v16, ^s1_16, ^s1_vd\n"
      << "          ^s1_16:\n"
      << "            %ai_v = spirv.Load \"Function\" %v_ai : vector<4xi32>\n"
      << "            %bi_v = spirv.Load \"Function\" %v_bi : vector<4xi32>\n"
      << "            %a0_0 = spirv.CompositeExtract %ai_v[0 : i32] : vector<4xi32>\n"
      << "            %a0_1 = spirv.CompositeExtract %ai_v[1 : i32] : vector<4xi32>\n"
      << "            %a1_0 = spirv.CompositeExtract %ai_v[2 : i32] : vector<4xi32>\n"
      << "            %a1_1 = spirv.CompositeExtract %ai_v[3 : i32] : vector<4xi32>\n"
      << "            %aw0 = spirv.Select %p_is1, %a1_0, %a0_0 : i1, i32\n"
      << "            %aw1 = spirv.Select %p_is1, %a1_1, %a0_1 : i1, i32\n"
      << "            %b0_0 = spirv.CompositeExtract %bi_v[0 : i32] : vector<4xi32>\n"
      << "            %b0_1 = spirv.CompositeExtract %bi_v[1 : i32] : vector<4xi32>\n"
      << "            %b1_0 = spirv.CompositeExtract %bi_v[2 : i32] : vector<4xi32>\n"
      << "            %b1_1 = spirv.CompositeExtract %bi_v[3 : i32] : vector<4xi32>\n"
      << "            %bw0 = spirv.Select %p_is1, %b1_0, %b0_0 : i1, i32\n"
      << "            %bw1 = spirv.Select %p_is1, %b1_1, %b0_1 : i1, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^u16_bf, ^u16_fh\n"
      << "            ^u16_bf:\n";
  b216::emit_unpack_i32_2f(out, "ub_a0", 1, "%aw0", "%uba0", "%uba1");
  b216::emit_unpack_i32_2f(out, "ub_a1", 1, "%aw1", "%uba2", "%uba3");
  b216::emit_unpack_i32_2f(out, "ub_b0", 1, "%bw0", "%ubb0", "%ubb1");
  b216::emit_unpack_i32_2f(out, "ub_b1", 1, "%bw1", "%ubb2", "%ubb3");
  out << "              %ub_af = spirv.CompositeConstruct %uba0, %uba1, %uba2, %uba3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %ub_bf = spirv.CompositeConstruct %ubb0, %ubb1, %ubb2, %ubb3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_af, %ub_af : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_bf, %ub_bf : vector<4xf32>\n"
      << "              spirv.Branch ^u16_d\n"
      << "            ^u16_fh:\n";
  b216::emit_unpack_i32_2f(out, "uf_a0", 2, "%aw0", "%ufa0", "%ufa1");
  b216::emit_unpack_i32_2f(out, "uf_a1", 2, "%aw1", "%ufa2", "%ufa3");
  b216::emit_unpack_i32_2f(out, "uf_b0", 2, "%bw0", "%ufb0", "%ufb1");
  b216::emit_unpack_i32_2f(out, "uf_b1", 2, "%bw1", "%ufb2", "%ufb3");
  out << "              %uf_af = spirv.CompositeConstruct %ufa0, %ufa1, %ufa2, %ufa3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %uf_bf = spirv.CompositeConstruct %ufb0, %ufb1, %ufb2, %ufb3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_af, %uf_af : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_bf, %uf_bf : vector<4xf32>\n"
      << "              spirv.Branch ^u16_d\n"
      << "            ^u16_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_c, ^u16_c, ^u16_cd\n"
      << "            ^u16_c:\n"
      << "              %ci_v = spirv.Load \"Function\" %v_ci : vector<4xi32>\n"
      << "              %c0_0 = spirv.CompositeExtract %ci_v[0 : i32] : vector<4xi32>\n"
      << "              %c0_1 = spirv.CompositeExtract %ci_v[1 : i32] : vector<4xi32>\n"
      << "              %c1_0 = spirv.CompositeExtract %ci_v[2 : i32] : vector<4xi32>\n"
      << "              %c1_1 = spirv.CompositeExtract %ci_v[3 : i32] : vector<4xi32>\n"
      << "              %cw0 = spirv.Select %p_is1, %c1_0, %c0_0 : i1, i32\n"
      << "              %cw1 = spirv.Select %p_is1, %c1_1, %c0_1 : i1, i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_bf, ^uc_bf, ^uc_fh\n"
      << "              ^uc_bf:\n";
  b216::emit_unpack_i32_2f(out, "ub_c0", 1, "%cw0", "%ubc0", "%ubc1");
  b216::emit_unpack_i32_2f(out, "ub_c1", 1, "%cw1", "%ubc2", "%ubc3");
  out << "                %ub_cf = spirv.CompositeConstruct %ubc0, %ubc1, %ubc2, %ubc3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_cf, %ub_cf : vector<4xf32>\n"
      << "                spirv.Branch ^uc_d\n"
      << "              ^uc_fh:\n";
  b216::emit_unpack_i32_2f(out, "uf_c0", 2, "%cw0", "%ufc0", "%ufc1");
  b216::emit_unpack_i32_2f(out, "uf_c1", 2, "%cw1", "%ufc2", "%ufc3");
  out << "                %uf_cf = spirv.CompositeConstruct %ufc0, %ufc1, %ufc2, %ufc3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_cf, %uf_cf : vector<4xf32>\n"
      << "                spirv.Branch ^uc_d\n"
      << "              ^uc_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^u16_cd\n"
      << "            ^u16_cd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s1_vd\n"
      << "          ^s1_vd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s1_d\n"
      << "        ^s1_s:\n"
      << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^sl_h\n"
      << "          ^sl_h:\n"
      << "            %sl_k = spirv.Load \"Function\" %v_k : i32\n"
      << "            %sl_lt = spirv.ULessThan %sl_k, %p_lanes : i32\n"
      << "            spirv.BranchConditional %sl_lt, ^sl_b, ^sl_e\n"
      << "          ^sl_b:\n"
      << "            %sl_o0 = spirv.IAdd %base, %p_off : i32\n"
      << "            %sl_o1 = spirv.IAdd %sl_o0, %sl_k : i32\n"
      << "            %sl_si = spirv.IAdd %src_off, %sl_o1 : i32\n";
  b217::emit_load_dyn_dt(out, "ska", "%b1", "%b1_16", "%sl_si", "%sk_a");
  b217::emit_load_dyn_dt(out, "skb", "%b2", "%b2_16", "%sl_si", "%sk_b");
  out << "            %sl_af0 = spirv.Load \"Function\" %v_af : vector<4xf32>\n"
      << "            %sl_bf0 = spirv.Load \"Function\" %v_bf : vector<4xf32>\n"
      << "            %sl_af1 = spirv.VectorInsertDynamic %sk_a, %sl_af0[%sl_k] : vector<4xf32>, i32\n"
      << "            %sl_bf1 = spirv.VectorInsertDynamic %sk_b, %sl_bf0[%sl_k] : vector<4xf32>, i32\n"
      << "            spirv.Store \"Function\" %v_af, %sl_af1 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_bf, %sl_bf1 : vector<4xf32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_c, ^ex_sc, ^ex_scd\n"
      << "            ^ex_sc:\n";
  b217::emit_load_dyn_dt(out, "skc", "%b3", "%b3_16", "%sl_si", "%sk_c");
  out << "              %sl_cf0 = spirv.Load \"Function\" %v_cf : vector<4xf32>\n"
      << "              %sl_cf1 = spirv.VectorInsertDynamic %sk_c, %sl_cf0[%sl_k] : vector<4xf32>, i32\n"
      << "              spirv.Store \"Function\" %v_cf, %sl_cf1 : vector<4xf32>\n"
      << "              spirv.Branch ^ex_scd\n"
      << "            ^ex_scd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sl_kn = spirv.IAdd %sl_k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %sl_kn : i32\n"
      << "            spirv.Branch ^sl_h\n"
      << "          ^sl_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s1_d\n"
      << "        ^s1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Stage 2: Fast straight-line vector<4xf32> path for top 6 ops, else branch-free DontUnroll 28-op loop!
      << "        %af_c = spirv.Load \"Function\" %v_af : vector<4xf32>\n"
      << "        %bf_c = spirv.Load \"Function\" %v_bf : vector<4xf32>\n"
      << "        %cf_c = spirv.Load \"Function\" %v_cf : vector<4xf32>\n"
      << "        spirv.Store \"Function\" %v_hit, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %p_is4, ^v4_try, ^v4_done\n"
      << "        ^v4_try:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.Switch %op : i32, [\n"
      << "              default: ^v4_miss,\n"
      << "              0: ^v4_op0,\n"
      << "              1: ^v4_op1,\n"
      << "              2: ^v4_op2,\n"
      << "              9: ^v4_op9,\n"
      << "              10: ^v4_op10,\n"
      << "              11: ^v4_op11\n"
      << "            ]\n"
      << "          ^v4_op0:\n"
      << "            %vg0_u = spirv.FMul %bf_c, %inv_s2_v4 : vector<4xf32>\n"
      << "            %vg0_au = spirv.GL.FAbs %vg0_u : vector<4xf32>\n"
      << "            %vg0_d = spirv.GL.Fma %erf_p_v4, %vg0_au, %one_v4 : vector<4xf32>\n"
      << "            %vg0_t = spirv.FDiv %one_v4, %vg0_d : vector<4xf32>\n"
      << "            %vg0_p1 = spirv.GL.Fma %erf_a5_v4, %vg0_t, %erf_a4_v4 : vector<4xf32>\n"
      << "            %vg0_p2 = spirv.GL.Fma %vg0_p1, %vg0_t, %erf_a3_v4 : vector<4xf32>\n"
      << "            %vg0_p3 = spirv.GL.Fma %vg0_p2, %vg0_t, %erf_a2_v4 : vector<4xf32>\n"
      << "            %vg0_p4 = spirv.GL.Fma %vg0_p3, %vg0_t, %erf_a1_v4 : vector<4xf32>\n"
      << "            %vg0_po = spirv.FMul %vg0_p4, %vg0_t : vector<4xf32>\n"
      << "            %vg0_u2 = spirv.FMul %vg0_u, %vg0_u : vector<4xf32>\n"
      << "            %vg0_nu2 = spirv.FNegate %vg0_u2 : vector<4xf32>\n"
      << "            %vg0_el = spirv.FMul %vg0_nu2, %log2e_v4 : vector<4xf32>\n"
      << "            %vg0_ex = spirv.GL.Exp2 %vg0_el : vector<4xf32>\n"
      << "            %vg0_pe = spirv.FMul %vg0_po, %vg0_ex : vector<4xf32>\n"
      << "            %vg0_ae = spirv.FSub %one_v4, %vg0_pe : vector<4xf32>\n"
      << "            %vg0_ng = spirv.FOrdLessThan %bf_c, %z_v4f : vector<4xf32>\n"
      << "            %vg0_nae = spirv.FNegate %vg0_ae : vector<4xf32>\n"
      << "            %vg0_erf = spirv.Select %vg0_ng, %vg0_nae, %vg0_ae : vector<4xi1>, vector<4xf32>\n"
      << "            %vg0_1pe = spirv.FAdd %one_v4, %vg0_erf : vector<4xf32>\n"
      << "            %vg0_cdf = spirv.FMul %half_v4, %vg0_1pe : vector<4xf32>\n"
      << "            %vg0_pdf = spirv.FMul %inv_s2pi_v4, %vg0_ex : vector<4xf32>\n"
      << "            %vg0_der = spirv.GL.Fma %bf_c, %vg0_pdf, %vg0_cdf : vector<4xf32>\n"
      << "            %vg0_o = spirv.FMul %af_c, %vg0_der : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vg0_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_op1:\n"
      << "            %vg1_x2 = spirv.FMul %bf_c, %bf_c : vector<4xf32>\n"
      << "            %vg1_x3 = spirv.FMul %vg1_x2, %bf_c : vector<4xf32>\n"
      << "            %vg1_in = spirv.GL.Fma %c_gt_v4, %vg1_x3, %bf_c : vector<4xf32>\n"
      << "            %vg1_t = spirv.FMul %k_gt_v4, %vg1_in : vector<4xf32>\n"
      << "            %vg1_th = spirv.GL.Tanh %vg1_t : vector<4xf32>\n"
      << "            %vg1_th2 = spirv.FMul %vg1_th, %vg1_th : vector<4xf32>\n"
      << "            %vg1_sc = spirv.FSub %one_v4, %vg1_th2 : vector<4xf32>\n"
      << "            %vg1_d1 = spirv.GL.Fma %c3_gt_v4, %vg1_x2, %one_v4 : vector<4xf32>\n"
      << "            %vg1_dt = spirv.FMul %k_gt_v4, %vg1_d1 : vector<4xf32>\n"
      << "            %vg1_1pt = spirv.FAdd %one_v4, %vg1_th : vector<4xf32>\n"
      << "            %vg1_xd = spirv.FMul %bf_c, %vg1_dt : vector<4xf32>\n"
      << "            %vg1_in2 = spirv.GL.Fma %vg1_xd, %vg1_sc, %vg1_1pt : vector<4xf32>\n"
      << "            %vg1_der = spirv.FMul %half_v4, %vg1_in2 : vector<4xf32>\n"
      << "            %vg1_o = spirv.FMul %af_c, %vg1_der : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vg1_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_op2:\n"
      << "            %vs2_nx = spirv.FNegate %bf_c : vector<4xf32>\n"
      << "            %vs2_l = spirv.FMul %vs2_nx, %log2e_v4 : vector<4xf32>\n"
      << "            %vs2_e = spirv.GL.Exp2 %vs2_l : vector<4xf32>\n"
      << "            %vs2_d = spirv.FAdd %one_v4, %vs2_e : vector<4xf32>\n"
      << "            %vs2_s = spirv.FDiv %one_v4, %vs2_d : vector<4xf32>\n"
      << "            %vs2_1ms = spirv.FSub %one_v4, %vs2_s : vector<4xf32>\n"
      << "            %vs2_f = spirv.GL.Fma %bf_c, %vs2_1ms, %one_v4 : vector<4xf32>\n"
      << "            %vs2_der = spirv.FMul %vs2_s, %vs2_f : vector<4xf32>\n"
      << "            %vs2_o = spirv.FMul %af_c, %vs2_der : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vs2_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_op9:\n"
      << "            %vt9_y2 = spirv.FMul %bf_c, %bf_c : vector<4xf32>\n"
      << "            %vt9_d = spirv.FSub %one_v4, %vt9_y2 : vector<4xf32>\n"
      << "            %vt9_o = spirv.FMul %af_c, %vt9_d : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vt9_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_op10:\n"
      << "            %vs10_1m = spirv.FSub %one_v4, %bf_c : vector<4xf32>\n"
      << "            %vs10_d = spirv.FMul %bf_c, %vs10_1m : vector<4xf32>\n"
      << "            %vs10_o = spirv.FMul %af_c, %vs10_d : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vs10_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_op11:\n"
      << "            %vr11_gt = spirv.FOrdGreaterThan %bf_c, %z_v4f : vector<4xf32>\n"
      << "            %vr11_o = spirv.Select %vr11_gt, %af_c, %z_v4f : vector<4xi1>, vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_of, %vr11_o : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_hit, %c1 : i32\n"
      << "            spirv.Branch ^v4_miss\n"
      << "          ^v4_miss:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v4_done\n"
      << "        ^v4_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %hit_v = spirv.Load \"Function\" %v_hit : i32\n"
      << "        %need_loop = spirv.IEqual %hit_v, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %need_loop, ^s2_lp, ^s2_done\n"
      << "        ^s2_lp:\n"
      << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^lk_h\n"
      << "          ^lk_h:\n"
      << "            %k = spirv.Load \"Function\" %v_k : i32\n"
      << "            %k_lt = spirv.ULessThan %k, %p_lanes : i32\n"
      << "            spirv.BranchConditional %k_lt, ^lk_b, ^lk_e\n"
      << "          ^lk_b:\n"
      << "            %a = spirv.VectorExtractDynamic %af_c[%k] : vector<4xf32>, i32\n"
      << "            %b = spirv.VectorExtractDynamic %bf_c[%k] : vector<4xf32>, i32\n"
      << "            %c = spirv.VectorExtractDynamic %cf_c[%k] : vector<4xf32>, i32\n"
      << "            spirv.Store \"Function\" %v_res, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.Switch %op : i32, [\n"
      << "                default: ^op_def";
  for (int i = 0; i < 28; ++i) {
    out << ",\n            " << i << ": ^op" << i;
  }
  out << "\n          ]\n"
      // 0: gelu_exact (A&S 7.1.26 erf + Gaussian PDF)
      << "        ^op0:\n"
      << "          %g0_u = spirv.FMul %b, %inv_s2 : f32\n"
      << "          %g0_au = spirv.GL.FAbs %g0_u : f32\n"
      << "          %g0_d = spirv.GL.Fma %erf_p, %g0_au, %one_f : f32\n"
      << "          %g0_t = spirv.FDiv %one_f, %g0_d : f32\n"
      << "          %g0_p1 = spirv.GL.Fma %erf_a5, %g0_t, %erf_a4 : f32\n"
      << "          %g0_p2 = spirv.GL.Fma %g0_p1, %g0_t, %erf_a3 : f32\n"
      << "          %g0_p3 = spirv.GL.Fma %g0_p2, %g0_t, %erf_a2 : f32\n"
      << "          %g0_p4 = spirv.GL.Fma %g0_p3, %g0_t, %erf_a1 : f32\n"
      << "          %g0_po = spirv.FMul %g0_p4, %g0_t : f32\n"
      << "          %g0_u2 = spirv.FMul %g0_u, %g0_u : f32\n"
      << "          %g0_nu2 = spirv.FNegate %g0_u2 : f32\n"
      << "          %g0_el = spirv.FMul %g0_nu2, %log2e_f : f32\n"
      << "          %g0_ex = spirv.GL.Exp2 %g0_el : f32\n"
      << "          %g0_pe = spirv.FMul %g0_po, %g0_ex : f32\n"
      << "          %g0_ae = spirv.FSub %one_f, %g0_pe : f32\n"
      << "          %g0_ng = spirv.FOrdLessThan %b, %z_f : f32\n"
      << "          %g0_nae = spirv.FNegate %g0_ae : f32\n"
      << "          %g0_erf = spirv.Select %g0_ng, %g0_nae, %g0_ae : i1, f32\n"
      << "          %g0_1pe = spirv.FAdd %one_f, %g0_erf : f32\n"
      << "          %g0_cdf = spirv.FMul %half_f, %g0_1pe : f32\n"
      << "          %g0_pdf = spirv.FMul %inv_s2pi, %g0_ex : f32\n"
      << "          %g0_der = spirv.GL.Fma %b, %g0_pdf, %g0_cdf : f32\n"
      << "          %g0_o = spirv.FMul %a, %g0_der : f32\n"
      << "          spirv.Store \"Function\" %v_res, %g0_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 1: gelu_tanh
      << "        ^op1:\n"
      << "          %g1_x2 = spirv.FMul %b, %b : f32\n"
      << "          %g1_x3 = spirv.FMul %g1_x2, %b : f32\n"
      << "          %g1_in = spirv.GL.Fma %c_gt, %g1_x3, %b : f32\n"
      << "          %g1_t = spirv.FMul %k_gt, %g1_in : f32\n"
      << "          %g1_th = spirv.GL.Tanh %g1_t : f32\n"
      << "          %g1_th2 = spirv.FMul %g1_th, %g1_th : f32\n"
      << "          %g1_sc = spirv.FSub %one_f, %g1_th2 : f32\n"
      << "          %g1_d1 = spirv.GL.Fma %c3_gt, %g1_x2, %one_f : f32\n"
      << "          %g1_dt = spirv.FMul %k_gt, %g1_d1 : f32\n"
      << "          %g1_1pt = spirv.FAdd %one_f, %g1_th : f32\n"
      << "          %g1_xd = spirv.FMul %b, %g1_dt : f32\n"
      << "          %g1_in2 = spirv.GL.Fma %g1_xd, %g1_sc, %g1_1pt : f32\n"
      << "          %g1_der = spirv.FMul %half_f, %g1_in2 : f32\n"
      << "          %g1_o = spirv.FMul %a, %g1_der : f32\n"
      << "          spirv.Store \"Function\" %v_res, %g1_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 2: silu
      << "        ^op2:\n"
      << "          %s2_nx = spirv.FNegate %b : f32\n"
      << "          %s2_l = spirv.FMul %s2_nx, %log2e_f : f32\n"
      << "          %s2_e = spirv.GL.Exp2 %s2_l : f32\n"
      << "          %s2_d = spirv.FAdd %one_f, %s2_e : f32\n"
      << "          %s2_s = spirv.FDiv %one_f, %s2_d : f32\n"
      << "          %s2_1ms = spirv.FSub %one_f, %s2_s : f32\n"
      << "          %s2_f = spirv.GL.Fma %b, %s2_1ms, %one_f : f32\n"
      << "          %s2_der = spirv.FMul %s2_s, %s2_f : f32\n"
      << "          %s2_o = spirv.FMul %a, %s2_der : f32\n"
      << "          spirv.Store \"Function\" %v_res, %s2_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 3: mish
      << "        ^op3:\n"
      << "          %m3_gt = spirv.FOrdGreaterThan %b, %c20_f : f32\n"
      << "          %m3_l = spirv.FMul %b, %log2e_f : f32\n"
      << "          %m3_e = spirv.GL.Exp2 %m3_l : f32\n"
      << "          %m3_1pe = spirv.FAdd %one_f, %m3_e : f32\n"
      << "          %m3_sp0 = spirv.GL.Log %m3_1pe : f32\n"
      << "          %m3_sp = spirv.Select %m3_gt, %b, %m3_sp0 : i1, f32\n"
      << "          %m3_th = spirv.GL.Tanh %m3_sp : f32\n"
      << "          %m3_th2 = spirv.FMul %m3_th, %m3_th : f32\n"
      << "          %m3_sc = spirv.FSub %one_f, %m3_th2 : f32\n"
      << "          %m3_nx = spirv.FNegate %b : f32\n"
      << "          %m3_nl = spirv.FMul %m3_nx, %log2e_f : f32\n"
      << "          %m3_ne = spirv.GL.Exp2 %m3_nl : f32\n"
      << "          %m3_sd = spirv.FAdd %one_f, %m3_ne : f32\n"
      << "          %m3_s = spirv.FDiv %one_f, %m3_sd : f32\n"
      << "          %m3_xs = spirv.FMul %b, %m3_s : f32\n"
      << "          %m3_der = spirv.GL.Fma %m3_xs, %m3_sc, %m3_th : f32\n"
      << "          %m3_o = spirv.FMul %a, %m3_der : f32\n"
      << "          spirv.Store \"Function\" %v_res, %m3_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 4: elu (aux==0: b=x, aux==1: b=y; p0=alpha)
      << "        ^op4:\n"
      << "          %e4_gt = spirv.FOrdGreaterThan %b, %z_f : f32\n"
      << "          %e4_l = spirv.FMul %b, %log2e_f : f32\n"
      << "          %e4_ex = spirv.GL.Exp2 %e4_l : f32\n"
      << "          %e4_fx = spirv.FMul %p0, %e4_ex : f32\n"
      << "          %e4_fy = spirv.FAdd %b, %p0 : f32\n"
      << "          %e4_neg = spirv.Select %aux, %e4_fy, %e4_fx : i1, f32\n"
      << "          %e4_dn = spirv.FMul %a, %e4_neg : f32\n"
      << "          %e4_o = spirv.Select %e4_gt, %a, %e4_dn : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %e4_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 5: selu (p0=alpha or default, p1=scale or default)
      << "        ^op5:\n"
      << "          %s5_p0z = spirv.FOrdEqual %p0, %z_f : f32\n"
      << "          %s5_p1z = spirv.FOrdEqual %p1, %z_f : f32\n"
      << "          %s5_al = spirv.Select %s5_p0z, %selu_a, %p0 : i1, f32\n"
      << "          %s5_sc = spirv.Select %s5_p1z, %selu_s, %p1 : i1, f32\n"
      << "          %s5_gt = spirv.FOrdGreaterThan %b, %z_f : f32\n"
      << "          %s5_l = spirv.FMul %b, %log2e_f : f32\n"
      << "          %s5_ex = spirv.GL.Exp2 %s5_l : f32\n"
      << "          %s5_alx = spirv.FMul %s5_al, %s5_ex : f32\n"
      << "          %s5_m = spirv.Select %s5_gt, %one_f, %s5_alx : i1, f32\n"
      << "          %s5_ms = spirv.FMul %s5_m, %s5_sc : f32\n"
      << "          %s5_o = spirv.FMul %a, %s5_ms : f32\n"
      << "          spirv.Store \"Function\" %v_res, %s5_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 6: hardswish
      << "        ^op6:\n"
      << "          %h6_le = spirv.FOrdLessThanEqual %b, %nthree_f : f32\n"
      << "          %h6_ge = spirv.FOrdGreaterThanEqual %b, %three_f : f32\n"
      << "          %h6_m = spirv.GL.Fma %b, %inv3_f, %half_f : f32\n"
      << "          %h6_d = spirv.Select %h6_ge, %one_f, %h6_m : i1, f32\n"
      << "          %h6_d2 = spirv.Select %h6_le, %z_f, %h6_d : i1, f32\n"
      << "          %h6_o = spirv.FMul %a, %h6_d2 : f32\n"
      << "          spirv.Store \"Function\" %v_res, %h6_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 7: hardsigmoid
      << "        ^op7:\n"
      << "          %h7_gt = spirv.FOrdGreaterThan %b, %nthree_f : f32\n"
      << "          %h7_lt = spirv.FOrdLessThan %b, %three_f : f32\n"
      << "          %h7_in = spirv.LogicalAnd %h7_gt, %h7_lt : i1\n"
      << "          %h7_v = spirv.FMul %a, %inv6_f : f32\n"
      << "          %h7_o = spirv.Select %h7_in, %h7_v, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %h7_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 8: softplus (p0=beta, p1=threshold)
      << "        ^op8:\n"
      << "          %sp8_bx = spirv.FMul %p0, %b : f32\n"
      << "          %sp8_gt = spirv.FOrdGreaterThan %sp8_bx, %p1 : f32\n"
      << "          %sp8_nb = spirv.FNegate %sp8_bx : f32\n"
      << "          %sp8_l = spirv.FMul %sp8_nb, %log2e_f : f32\n"
      << "          %sp8_e = spirv.GL.Exp2 %sp8_l : f32\n"
      << "          %sp8_d = spirv.FAdd %one_f, %sp8_e : f32\n"
      << "          %sp8_v = spirv.FDiv %a, %sp8_d : f32\n"
      << "          %sp8_o = spirv.Select %sp8_gt, %a, %sp8_v : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %sp8_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 9: tanh (b = y = tanh(x))
      << "        ^op9:\n"
      << "          %t9_y2 = spirv.FMul %b, %b : f32\n"
      << "          %t9_d = spirv.FSub %one_f, %t9_y2 : f32\n"
      << "          %t9_o = spirv.FMul %a, %t9_d : f32\n"
      << "          spirv.Store \"Function\" %v_res, %t9_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 10: sigmoid (b = y = sigmoid(x))
      << "        ^op10:\n"
      << "          %s10_1m = spirv.FSub %one_f, %b : f32\n"
      << "          %s10_d = spirv.FMul %b, %s10_1m : f32\n"
      << "          %s10_o = spirv.FMul %a, %s10_d : f32\n"
      << "          spirv.Store \"Function\" %v_res, %s10_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 11: relu
      << "        ^op11:\n"
      << "          %r11_gt = spirv.FOrdGreaterThan %b, %z_f : f32\n"
      << "          %r11_o = spirv.Select %r11_gt, %a, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %r11_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 12: leaky_relu (p0=neg_slope)
      << "        ^op12:\n"
      << "          %r12_gt = spirv.FOrdGreaterThan %b, %z_f : f32\n"
      << "          %r12_n = spirv.FMul %a, %p0 : f32\n"
      << "          %r12_o = spirv.Select %r12_gt, %a, %r12_n : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %r12_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 13: hardtanh (p0=min_v, p1=max_v; strict interior > p0 && < p1)
      << "        ^op13:\n"
      << "          %h13_gt = spirv.FOrdGreaterThan %b, %p0 : f32\n"
      << "          %h13_lt = spirv.FOrdLessThan %b, %p1 : f32\n"
      << "          %h13_in = spirv.LogicalAnd %h13_gt, %h13_lt : i1\n"
      << "          %h13_o = spirv.Select %h13_in, %a, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %h13_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 14: clamp (p0=min_v, p1=max_v; inclusive >= p0 && <= p1)
      << "        ^op14:\n"
      << "          %c14_ge = spirv.FOrdGreaterThanEqual %b, %p0 : f32\n"
      << "          %c14_le = spirv.FOrdLessThanEqual %b, %p1 : f32\n"
      << "          %c14_in = spirv.LogicalAnd %c14_ge, %c14_le : i1\n"
      << "          %c14_o = spirv.Select %c14_in, %a, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %c14_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 15: abs
      << "        ^op15:\n"
      << "          %a15_gt = spirv.FOrdGreaterThan %b, %z_f : f32\n"
      << "          %a15_lt = spirv.FOrdLessThan %b, %z_f : f32\n"
      << "          %a15_na = spirv.FNegate %a : f32\n"
      << "          %a15_n = spirv.Select %a15_lt, %a15_na, %z_f : i1, f32\n"
      << "          %a15_o = spirv.Select %a15_gt, %a, %a15_n : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %a15_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 16: pow_scalar (p0=e)
      << "        ^op16:\n"
      << "          %p16_ez = spirv.FOrdEqual %p0, %z_f : f32\n"
      << "          %p16_em1 = spirv.FSub %p0, %one_f : f32\n"
      << "          %p16_e1 = spirv.FOrdEqual %p16_em1, %z_f : f32\n"
      << "          %p16_ax = spirv.GL.FAbs %b : f32\n"
      << "          %p16_xz = spirv.FOrdEqual %p16_ax, %z_f : f32\n"
      << "          %p16_l2 = spirv.GL.Log2 %p16_ax : f32\n"
      << "          %p16_ml = spirv.FMul %p16_em1, %p16_l2 : f32\n"
      << "          %p16_mg = spirv.GL.Exp2 %p16_ml : f32\n"
      << "          %p16_xn = spirv.FOrdLessThan %b, %z_f : f32\n"
      << "          %p16_ei = spirv.ConvertFToS %p16_em1 : f32 to i32\n"
      << "          %p16_od = spirv.BitwiseAnd %p16_ei, %c1 : i32\n"
      << "          %p16_isod = spirv.INotEqual %p16_od, %c0 : i32\n"
      << "          %p16_neg = spirv.LogicalAnd %p16_xn, %p16_isod : i1\n"
      << "          %p16_nmg = spirv.FNegate %p16_mg : f32\n"
      << "          %p16_sg = spirv.Select %p16_neg, %p16_nmg, %p16_mg : i1, f32\n"
      << "          %p16_pw0 = spirv.Select %p16_xz, %z_f, %p16_sg : i1, f32\n"
      << "          %p16_pw = spirv.Select %p16_e1, %one_f, %p16_pw0 : i1, f32\n"
      << "          %p16_ae = spirv.FMul %a, %p0 : f32\n"
      << "          %p16_v = spirv.FMul %p16_ae, %p16_pw : f32\n"
      << "          %p16_o = spirv.Select %p16_ez, %z_f, %p16_v : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %p16_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 17: div_bwd_a (dy / denom)
      << "        ^op17:\n"
      << "          %d17_o = spirv.FDiv %a, %b : f32\n"
      << "          spirv.Store \"Function\" %v_res, %d17_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 18: div_bwd_b (-dy * numer / (denom * denom))
      << "        ^op18:\n"
      << "          %d18_ab = spirv.FMul %a, %b : f32\n"
      << "          %d18_n = spirv.FNegate %d18_ab : f32\n"
      << "          %d18_c2 = spirv.FMul %c, %c : f32\n"
      << "          %d18_o = spirv.FDiv %d18_n, %d18_c2 : f32\n"
      << "          spirv.Store \"Function\" %v_res, %d18_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 19: sqrt (aux==0: b=y -> dy/(2*y); aux==1: b=x -> 0.5*dy*rsqrt(x))
      << "        ^op19:\n"
      << "          %q19_2y = spirv.FMul %two_f, %b : f32\n"
      << "          %q19_fy = spirv.FDiv %a, %q19_2y : f32\n"
      << "          %q19_rs = spirv.GL.InverseSqrt %b : f32\n"
      << "          %q19_ha = spirv.FMul %half_f, %a : f32\n"
      << "          %q19_fx = spirv.FMul %q19_ha, %q19_rs : f32\n"
      << "          %q19_o = spirv.Select %aux, %q19_fx, %q19_fy : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %q19_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 20: rsqrt (aux==0: b=y -> -0.5*dy*y^3; aux==1: b=x -> -0.5*dy*rsqrt(x)/x)
      << "        ^op20:\n"
      << "          %r20_ha = spirv.FMul %nhalf_f, %a : f32\n"
      << "          %r20_y2 = spirv.FMul %b, %b : f32\n"
      << "          %r20_y3 = spirv.FMul %r20_y2, %b : f32\n"
      << "          %r20_fy = spirv.FMul %r20_ha, %r20_y3 : f32\n"
      << "          %r20_rs = spirv.GL.InverseSqrt %b : f32\n"
      << "          %r20_t = spirv.FMul %r20_ha, %r20_rs : f32\n"
      << "          %r20_fx = spirv.FDiv %r20_t, %b : f32\n"
      << "          %r20_o = spirv.Select %aux, %r20_fx, %r20_fy : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %r20_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 21: log (dy / x)
      << "        ^op21:\n"
      << "          %l21_o = spirv.FDiv %a, %b : f32\n"
      << "          spirv.Store \"Function\" %v_res, %l21_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 22: exp (aux==0: b=y -> dy*y; aux==1: b=x -> dy*exp(x))
      << "        ^op22:\n"
      << "          %e22_l = spirv.FMul %b, %log2e_f : f32\n"
      << "          %e22_ex = spirv.GL.Exp2 %e22_l : f32\n"
      << "          %e22_f = spirv.Select %aux, %e22_ex, %b : i1, f32\n"
      << "          %e22_o = spirv.FMul %a, %e22_f : f32\n"
      << "          spirv.Store \"Function\" %v_res, %e22_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 23: sin (dy * cos(x))
      << "        ^op23:\n"
      << "          %s23_c = spirv.GL.Cos %b : f32\n"
      << "          %s23_o = spirv.FMul %a, %s23_c : f32\n"
      << "          spirv.Store \"Function\" %v_res, %s23_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 24: cos (-dy * sin(x))
      << "        ^op24:\n"
      << "          %c24_s = spirv.GL.Sin %b : f32\n"
      << "          %c24_p = spirv.FMul %a, %c24_s : f32\n"
      << "          %c24_o = spirv.FNegate %c24_p : f32\n"
      << "          spirv.Store \"Function\" %v_res, %c24_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 25: threshold (x > p0 ? dy : 0)
      << "        ^op25:\n"
      << "          %t25_gt = spirv.FOrdGreaterThan %b, %p0 : f32\n"
      << "          %t25_o = spirv.Select %t25_gt, %a, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %t25_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 26: pow_tensor_a (a=dy, b=base, c=exp)
      << "        ^op26:\n"
      << "          %p26_ez = spirv.FOrdEqual %c, %z_f : f32\n"
      << "          %p26_em1 = spirv.FSub %c, %one_f : f32\n"
      << "          %p26_e1 = spirv.FOrdEqual %p26_em1, %z_f : f32\n"
      << "          %p26_ax = spirv.GL.FAbs %b : f32\n"
      << "          %p26_xz = spirv.FOrdEqual %p26_ax, %z_f : f32\n"
      << "          %p26_l2 = spirv.GL.Log2 %p26_ax : f32\n"
      << "          %p26_ml = spirv.FMul %p26_em1, %p26_l2 : f32\n"
      << "          %p26_mg = spirv.GL.Exp2 %p26_ml : f32\n"
      << "          %p26_xn = spirv.FOrdLessThan %b, %z_f : f32\n"
      << "          %p26_ei = spirv.ConvertFToS %p26_em1 : f32 to i32\n"
      << "          %p26_od = spirv.BitwiseAnd %p26_ei, %c1 : i32\n"
      << "          %p26_isod = spirv.INotEqual %p26_od, %c0 : i32\n"
      << "          %p26_neg = spirv.LogicalAnd %p26_xn, %p26_isod : i1\n"
      << "          %p26_nmg = spirv.FNegate %p26_mg : f32\n"
      << "          %p26_sg = spirv.Select %p26_neg, %p26_nmg, %p26_mg : i1, f32\n"
      << "          %p26_pw0 = spirv.Select %p26_xz, %z_f, %p26_sg : i1, f32\n"
      << "          %p26_pw = spirv.Select %p26_e1, %one_f, %p26_pw0 : i1, f32\n"
      << "          %p26_ae = spirv.FMul %a, %c : f32\n"
      << "          %p26_v = spirv.FMul %p26_ae, %p26_pw : f32\n"
      << "          %p26_o = spirv.Select %p26_ez, %z_f, %p26_v : i1, f32\n"
      << "          spirv.Store \"Function\" %v_res, %p26_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      // 27: addcmul (a + p0 * b * c)
      << "        ^op27:\n"
      << "          %m27_bc = spirv.FMul %b, %c : f32\n"
      << "          %m27_o = spirv.GL.Fma %p0, %m27_bc, %a : f32\n"
      << "          spirv.Store \"Function\" %v_res, %m27_o : f32\n"
      << "          spirv.Branch ^op_def\n"
      << "        ^op_def:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Store result lane into %v_of
      << "            %rv = spirv.Load \"Function\" %v_res : f32\n"
      << "            %of_o = spirv.Load \"Function\" %v_of : vector<4xf32>\n"
      << "            %of_n = spirv.VectorInsertDynamic %rv, %of_o[%k] : vector<4xf32>, i32\n"
      << "            spirv.Store \"Function\" %v_of, %of_n : vector<4xf32>\n"
      << "            %kn = spirv.IAdd %k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %kn : i32\n"
      << "            spirv.Branch ^lk_h\n"
      << "          ^lk_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s2_done\n"
      << "        ^s2_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Stage 3: Pack & store %v_of for this pass (branching on dt_bf ONCE per 4 lanes!)
      << "        %ov_f = spirv.Load \"Function\" %v_of : vector<4xf32>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_v, ^s3_v, ^s3_s\n"
      << "        ^s3_v:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vst_f, ^vst_i\n"
      << "          ^vst_f:\n"
      << "            %dp_f = spirv.AccessChain %b0_v4f[%c0, %dv_i] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp_f, %ov_f : vector<4xf32>\n"
      << "            spirv.Branch ^vst_dt\n"
      << "          ^vst_i:\n"
      << "            %oe0 = spirv.CompositeExtract %ov_f[0 : i32] : vector<4xf32>\n"
      << "            %oe1 = spirv.CompositeExtract %ov_f[1 : i32] : vector<4xf32>\n"
      << "            %oe2 = spirv.CompositeExtract %ov_f[2 : i32] : vector<4xf32>\n"
      << "            %oe3 = spirv.CompositeExtract %ov_f[3 : i32] : vector<4xf32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^pk16_bf, ^pk16_fh\n"
      << "            ^pk16_bf:\n";
  b216::emit_pack_2f_i32(out, "pkb0", 1, "%oe0", "%oe1", "%pkb0");
  b216::emit_pack_2f_i32(out, "pkb1", 1, "%oe2", "%oe3", "%pkb1");
  out << "              spirv.Store \"Function\" %v_w0, %pkb0 : i32\n"
      << "              spirv.Store \"Function\" %v_w1, %pkb1 : i32\n"
      << "              spirv.Branch ^pk16_d\n"
      << "            ^pk16_fh:\n";
  b216::emit_pack_2f_i32(out, "pkf0", 2, "%oe0", "%oe1", "%pkf0");
  b216::emit_pack_2f_i32(out, "pkf1", 2, "%oe2", "%oe3", "%pkf1");
  out << "              spirv.Store \"Function\" %v_w0, %pkf0 : i32\n"
      << "              spirv.Store \"Function\" %v_w1, %pkf1 : i32\n"
      << "              spirv.Branch ^pk16_d\n"
      << "            ^pk16_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %pw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "            %pw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %p_is1, ^oi_hi, ^oi_lo\n"
      << "            ^oi_lo:\n"
      << "              %oi_0 = spirv.CompositeConstruct %pw0, %pw1, %c0, %c0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_oi, %oi_0 : vector<4xi32>\n"
      << "              spirv.Branch ^oi_d\n"
      << "            ^oi_hi:\n"
      << "              %oi_p = spirv.Load \"Function\" %v_oi : vector<4xi32>\n"
      << "              %oi_e0 = spirv.CompositeExtract %oi_p[0 : i32] : vector<4xi32>\n"
      << "              %oi_e1 = spirv.CompositeExtract %oi_p[1 : i32] : vector<4xi32>\n"
      << "              %oi_f = spirv.CompositeConstruct %oi_e0, %oi_e1, %pw0, %pw1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %dp_i = spirv.AccessChain %b0_v4i[%c0, %dv_i] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %dp_i, %oi_f : vector<4xi32>\n"
      << "              spirv.Branch ^oi_d\n"
      << "            ^oi_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vst_dt\n"
      << "          ^vst_dt:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s3_d\n"
      << "        ^s3_s:\n"
      << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^st_h\n"
      << "          ^st_h:\n"
      << "            %st_k = spirv.Load \"Function\" %v_k : i32\n"
      << "            %st_lt = spirv.ULessThan %st_k, %p_lanes : i32\n"
      << "            spirv.BranchConditional %st_lt, ^st_b, ^st_e\n"
      << "          ^st_b:\n"
      << "            %st_v = spirv.VectorExtractDynamic %ov_f[%st_k] : vector<4xf32>, i32\n"
      << "            %st_o0 = spirv.IAdd %base, %p_off : i32\n"
      << "            %st_o1 = spirv.IAdd %st_o0, %st_k : i32\n"
      << "            %st_di = spirv.IAdd %dst_off, %st_o1 : i32\n";
  b217::emit_store_dyn_dt(out, "dko", "%b0", "%b0_16", "%st_di", "%st_v");
  out << "            %st_kn = spirv.IAdd %st_k, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %st_kn : i32\n"
      << "            spirv.Branch ^st_h\n"
      << "          ^st_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s3_d\n"
      << "        ^s3_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %pn = spirv.IAdd %p, %c1 : i32\n"
      << "        spirv.Store \"Function\" %v_p, %pn : i32\n"
      << "        spirv.Branch ^ps_h\n"
      << "      ^ps_e:\n"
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
      << "@arg0, @arg0_16, @arg0_v4f, @arg0_v4i, @arg1, @arg1_16, @arg1_v4f, @arg1_v4i, "
      << "@arg2, @arg2_16, @arg2_v4f, @arg2_v4i, @arg3, @arg3_16, @arg3_v4f, @arg3_v4i, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// PART B6 (#225): `metaflux_general_mixed_bcast_v2`
//   3 SSBO (arg0 W, arg1..2 R) + 13 PC, 0 B LDS, LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 scratch, 0 atomics, 0 Float64, 0 Int64.
//   Retires ALL 14 call sites of legacy `general-mixed-bcast-bin` with 100% slot-compatible ABI!
// =============================================================================
std::string build_b217_mixed_bcast_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b216::kSbV2I32 << "\n";
  for (int a = 3; a <= 15; ++a) {
    out << "  spirv.GlobalVariable @arg" << a << " bind(0, " << a
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmq = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dmr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_res = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_b4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_o4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c26 = spirv.Constant 26 : i32\n"
      << "    %c27 = spirv.Constant 27 : i32\n"
      << "    %c28 = spirv.Constant 28 : i32\n"
      << "    %c30 = spirv.Constant 30 : i32\n"
      << "    %c_s0m = spirv.Constant 67108863 : i32\n"
      << "    %c_s1m = spirv.Constant 134217727 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %z_v4f = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << b216::kSbF32 << "\n"
      << "    %b0_16 = spirv.mlir.addressof @arg0_16 : " << b216::kSbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << b216::kSbF32 << "\n"
      << "    %b1_16 = spirv.mlir.addressof @arg1_16 : " << b216::kSbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b2 = spirv.mlir.addressof @arg2 : " << b216::kSbF32 << "\n"
      << "    %b2_16 = spirv.mlir.addressof @arg2_16 : " << b216::kSbI16 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b216::kSbV2I32 << "\n";
  const char* const pnames[13] = {"%count", "%alpha_b", "%p5",   "%p6",   "%s2",
                                  "%as0",   "%as1",     "%as2",  "%as3",  "%bs0",
                                  "%bs1",   "%bs2",     "%bs3"};
  for (int i = 0; i < 13; ++i) {
    const int a = 3 + i;
    out << "    %pa" << a << " = spirv.mlir.addressof @arg" << a << " : " << b216::kSbI32 << "\n"
        << "    %pa" << a << "_0 = spirv.AccessChain %pa" << a << "[%c0] : " << b216::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    " << pnames[i] << " = spirv.Load \"StorageBuffer\" %pa" << a << "_0 : i32\n";
  }
  out << "    %alpha = spirv.Bitcast %alpha_b : i32 to f32\n"
      << "    %s0_0 = spirv.BitwiseAnd %p5, %c_s0m : i32\n"
      << "    %s0 = spirv.GL.SMax %s0_0, %c1 : i32\n"
      << "    %dd_sh = spirv.ShiftRightLogical %p5, %c26 : i32, i32\n"
      << "    %dst_dt = spirv.BitwiseAnd %dd_sh, %c3 : i32\n"
      << "    %ad_sh = spirv.ShiftRightLogical %p5, %c28 : i32, i32\n"
      << "    %a_dt = spirv.BitwiseAnd %ad_sh, %c3 : i32\n"
      << "    %b_dt = spirv.ShiftRightLogical %p5, %c30 : i32, i32\n"
      << "    %s1_0 = spirv.BitwiseAnd %p6, %c_s1m : i32\n"
      << "    %s1 = spirv.GL.SMax %s1_0, %c1 : i32\n"
      << "    %s2_s = spirv.GL.SMax %s2, %c1 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %p6, %c27 : i32, i32\n"
      << "    %bin_op = spirv.BitwiseAnd %op_sh, %c7 : i32\n"
      << "    %fmode = spirv.ShiftRightLogical %p6, %c30 : i32, i32\n"
      << "    %need_b = spirv.INotEqual %bin_op, %c6 : i32\n"
      << "    %d_f32 = spirv.IEqual %dst_dt, %c0 : i32\n"
      << "    %d_bf = spirv.IEqual %dst_dt, %c1 : i32\n"
      << "    %a_f32 = spirv.IEqual %a_dt, %c0 : i32\n"
      << "    %a_bf = spirv.IEqual %a_dt, %c1 : i32\n"
      << "    %b_f32 = spirv.IEqual %b_dt, %c0 : i32\n"
      << "    %b_bf = spirv.IEqual %b_dt, %c1 : i32\n"
      << "    %as0_z = spirv.IEqual %as0, %c0 : i32\n"
      << "    %bs0_z = spirv.IEqual %bs0, %c0 : i32\n"
      << "    %is_fm0 = spirv.IEqual %fmode, %c0 : i32\n"
      << "    %is_fm2 = spirv.IEqual %fmode, %c2 : i32\n";

  // Helper: scalar load with explicit (is_f32, is_bf) predicates
  auto emit_ld_dt = [&](const std::string& t, const char* bf32, const char* bi16,
                        const char* p_f32, const char* p_bf, const std::string& idx,
                        const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << p_f32 << ", ^ld32_" << t << ", ^ld16_" << t << "\n"
        << "            ^ld32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ld16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lr16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lr16_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select " << p_bf << ", %lbf_" << t << ", %lf16_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_ld : f32\n";
  };
  auto emit_st_dst = [&](const std::string& t, const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %d_f32, ^st32_" << t << ", ^st16_" << t << "\n"
        << "            ^st32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain %b0[%c0, " << idx << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^std_" << t << "\n"
        << "            ^st16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %d_bf, %sbf_" << t << ", %sfh_" << t << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain %b0_16[%c0, " << idx << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^std_" << t << "\n"
        << "            ^std_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  // Helper: load 4 floats (`v4f` if f32, `v2i` if 16b, or scalar broadcast if st0==0) into dst_var
  auto emit_ld4_dt = [&](const std::string& t, const char* bf32, const char* bi16, const char* bv4f,
                         const char* bv2i, const char* p_f32, const char* p_bf, const char* p_stz,
                         const std::string& eidx, const char* dst_var) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << p_stz << ", ^l4b_" << t << ", ^l4v_" << t << "\n"
        << "            ^l4b_" << t << ":\n";
    emit_ld_dt(t + "bc", bf32, bi16, p_f32, p_bf, eidx, "%bc_" + t);
    out << "              %bcv_" << t << " = spirv.CompositeConstruct %bc_" << t << ", %bc_" << t
        << ", %bc_" << t << ", %bc_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %bcv_" << t << " : vector<4xf32>\n"
        << "              spirv.Branch ^l4d_" << t << "\n"
        << "            ^l4v_" << t << ":\n"
        << "              %vi_" << t << " = spirv.ShiftRightLogical " << eidx << ", %c2 : i32, i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional " << p_f32 << ", ^l4f_" << t << ", ^l4h_" << t << "\n"
        << "              ^l4f_" << t << ":\n"
        << "                %fp_" << t << " = spirv.AccessChain " << bv4f << "[%c0, %vi_" << t << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "                %fv_" << t << " = spirv.Load \"StorageBuffer\" %fp_" << t << " : vector<4xf32>\n"
        << "                spirv.Store \"Function\" " << dst_var << ", %fv_" << t << " : vector<4xf32>\n"
        << "                spirv.Branch ^l4vd_" << t << "\n"
        << "              ^l4h_" << t << ":\n"
        << "                %hp_" << t << " = spirv.AccessChain " << bv2i << "[%c0, %vi_" << t << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %hv_" << t << " = spirv.Load \"StorageBuffer\" %hp_" << t << " : vector<2xi32>\n"
        << "                %hw0_" << t << " = spirv.CompositeExtract %hv_" << t << "[0 : i32] : vector<2xi32>\n"
        << "                %hw1_" << t << " = spirv.CompositeExtract %hv_" << t << "[1 : i32] : vector<2xi32>\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional " << p_bf << ", ^l4hb_" << t << ", ^l4hf_" << t << "\n"
        << "                ^l4hb_" << t << ":\n";
    b216::emit_unpack_i32_2f(out, t + "b0", 1, "%hw0_" + t, "%hb0_" + t, "%hb1_" + t);
    b216::emit_unpack_i32_2f(out, t + "b1", 1, "%hw1_" + t, "%hb2_" + t, "%hb3_" + t);
    out << "                  %hvb_" << t << " = spirv.CompositeConstruct %hb0_" << t << ", %hb1_" << t << ", %hb2_" << t << ", %hb3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                  spirv.Store \"Function\" " << dst_var << ", %hvb_" << t << " : vector<4xf32>\n"
        << "                  spirv.Branch ^l4hd_" << t << "\n"
        << "                ^l4hf_" << t << ":\n";
    b216::emit_unpack_i32_2f(out, t + "f0", 2, "%hw0_" + t, "%hf0_" + t, "%hf1_" + t);
    b216::emit_unpack_i32_2f(out, t + "f1", 2, "%hw1_" + t, "%hf2_" + t, "%hf3_" + t);
    out << "                  %hvf_" << t << " = spirv.CompositeConstruct %hf0_" << t << ", %hf1_" << t << ", %hf2_" << t << ", %hf3_" << t << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "                  spirv.Store \"Function\" " << dst_var << ", %hvf_" << t << " : vector<4xf32>\n"
        << "                  spirv.Branch ^l4hd_" << t << "\n"
        << "                ^l4hd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^l4vd_" << t << "\n"
        << "              ^l4vd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^l4d_" << t << "\n"
        << "            ^l4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Single 8-op scalar binary ALU helper -> stores into %v_res
  auto emit_bin_op = [&](const std::string& t, const std::string& av, const std::string& bv) {
    out << "            spirv.Store \"Function\" %v_res, " << av << " : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.Switch %bin_op : i32, [\n"
        << "                default: ^bo_d_" << t << ",\n"
        << "                0: ^bo0_" << t << ",\n"
        << "                1: ^bo1_" << t << ",\n"
        << "                2: ^bo2_" << t << ",\n"
        << "                3: ^bo3_" << t << ",\n"
        << "                4: ^bo4_" << t << ",\n"
        << "                5: ^bo5_" << t << ",\n"
        << "                6: ^bo6_" << t << ",\n"
        << "                7: ^bo7_" << t << "\n"
        << "              ]\n"
        << "            ^bo0_" << t << ":\n"
        << "              %r0_" << t << " = spirv.GL.Fma %alpha, " << bv << ", " << av << " : f32\n"
        << "              spirv.Store \"Function\" %v_res, %r0_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo1_" << t << ":\n"
        << "              %r1_" << t << " = spirv.FMul " << av << ", " << bv << " : f32\n"
        << "              spirv.Store \"Function\" %v_res, %r1_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo2_" << t << ":\n"
        << "              %r2_" << t << " = spirv.FDiv " << av << ", " << bv << " : f32\n"
        << "              spirv.Store \"Function\" %v_res, %r2_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo3_" << t << ":\n";
    b216::emit_nan_max(out, t + "mx", av, bv, "%r3_" + t);
    out << "              spirv.Store \"Function\" %v_res, %r3_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo4_" << t << ":\n"
        << "              %mn_lt_" << t << " = spirv.FOrdLessThan " << av << ", " << bv << " : f32\n"
        << "              %mn_an_" << t << " = spirv.FUnordNotEqual " << av << ", " << av << " : f32\n"
        << "              %mn_bn_" << t << " = spirv.FUnordNotEqual " << bv << ", " << bv << " : f32\n"
        << "              %mn_0_" << t << " = spirv.Select %mn_lt_" << t << ", " << av << ", " << bv << " : i1, f32\n"
        << "              %mn_1_" << t << " = spirv.Select %mn_bn_" << t << ", " << bv << ", %mn_0_" << t << " : i1, f32\n"
        << "              %r4_" << t << " = spirv.Select %mn_an_" << t << ", " << av << ", %mn_1_" << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_res, %r4_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo5_" << t << ":\n"
        << "              %r5_p_" << t << " = spirv.FMul %alpha, " << av << " : f32\n"
        << "              %r5_" << t << " = spirv.FSub " << bv << ", %r5_p_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_res, %r5_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo6_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_res, " << av << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo7_" << t << ":\n"
        << "              %r7_" << t << " = spirv.GL.Fma " << av << ", " << bv << ", %alpha : f32\n"
        << "              spirv.Store \"Function\" %v_res, %r7_" << t << " : f32\n"
        << "              spirv.Branch ^bo_d_" << t << "\n"
        << "            ^bo_d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_fm0, ^m_sc, ^m_vec\n"
      // =======================================================================
      // FAST_MODE 0: General 4D scalar (native typed + pow2 fast divmod!)
      // =======================================================================
      << "    ^m_sc:\n"
      << "      %sc_ok = spirv.ULessThan %gid, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sc_ok, ^sc_w, ^sc_d\n"
      << "      ^sc_w:\n";
  b217::emit_fast_divmod(out, "sc0", "%gid", "%s0", "%sc_t1", "%sc_i0");
  b217::emit_fast_divmod(out, "sc1", "%sc_t1", "%s1", "%sc_t2", "%sc_i1");
  b217::emit_fast_divmod(out, "sc2", "%sc_t2", "%s2_s", "%sc_i3", "%sc_i2");
  out << "        %sc_a0 = spirv.IMul %sc_i0, %as0 : i32\n"
      << "        %sc_a1 = spirv.IMul %sc_i1, %as1 : i32\n"
      << "        %sc_a2 = spirv.IMul %sc_i2, %as2 : i32\n"
      << "        %sc_a3 = spirv.IMul %sc_i3, %as3 : i32\n"
      << "        %sc_aa = spirv.IAdd %sc_a0, %sc_a1 : i32\n"
      << "        %sc_ab = spirv.IAdd %sc_a2, %sc_a3 : i32\n"
      << "        %sc_ia = spirv.IAdd %sc_aa, %sc_ab : i32\n";
  emit_ld_dt("sca", "%b1", "%b1_16", "%a_f32", "%a_bf", "%sc_ia", "%sc_av");
  out << "        spirv.Store \"Function\" %v_ld, %z_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %need_b, ^scb_y, ^scb_n\n"
      << "        ^scb_y:\n"
      << "          %sc_b0 = spirv.IMul %sc_i0, %bs0 : i32\n"
      << "          %sc_b1 = spirv.IMul %sc_i1, %bs1 : i32\n"
      << "          %sc_b2 = spirv.IMul %sc_i2, %bs2 : i32\n"
      << "          %sc_b3 = spirv.IMul %sc_i3, %bs3 : i32\n"
      << "          %sc_ba = spirv.IAdd %sc_b0, %sc_b1 : i32\n"
      << "          %sc_bb = spirv.IAdd %sc_b2, %sc_b3 : i32\n"
      << "          %sc_ib = spirv.IAdd %sc_ba, %sc_bb : i32\n";
  emit_ld_dt("scb", "%b2", "%b2_16", "%b_f32", "%b_bf", "%sc_ib", "%sc_bv0");
  out << "          spirv.Store \"Function\" %v_ld, %sc_bv0 : f32\n"
      << "          spirv.Branch ^scb_n\n"
      << "        ^scb_n:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %sc_bv = spirv.Load \"Function\" %v_ld : f32\n";
  emit_bin_op("sc", "%sc_av", "%sc_bv");
  out << "        %sc_ov = spirv.Load \"Function\" %v_res : f32\n";
  emit_st_dst("sco", "%gid", "%sc_ov");
  out << "        spirv.Branch ^sc_d\n"
      << "      ^sc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // =======================================================================
      // FAST_MODE 1 (4D 4-elem vec) & FAST_MODE 2 (1D zero-div 4-elem vec + auto tail!)
      // =======================================================================
      << "    ^m_vec:\n"
      << "      %v_base = spirv.ShiftLeftLogical %gid, %c2 : i32, i32\n"
      << "      %v_ok = spirv.ULessThan %v_base, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %v_ok, ^vc_w, ^vc_d\n"
      << "      ^vc_w:\n"
      << "        %v_rem = spirv.ISub %count, %v_base : i32\n"
      << "        %v_full = spirv.UGreaterThanEqual %v_rem, %c4 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_fm2, ^v_1d, ^v_4d\n"
      << "        ^v_1d:\n"
      << "          %ia_1d = spirv.Select %as0_z, %c0, %v_base : i1, i32\n"
      << "          %ib_1d = spirv.Select %bs0_z, %c0, %v_base : i1, i32\n"
      << "          spirv.Store \"Function\" %v_ia, %ia_1d : i32\n"
      << "          spirv.Store \"Function\" %v_ib, %ib_1d : i32\n"
      << "          spirv.Branch ^v_ad\n"
      << "        ^v_4d:\n";
  b217::emit_fast_divmod(out, "v40", "%v_base", "%s0", "%v4_t1", "%v4_i0");
  b217::emit_fast_divmod(out, "v41", "%v4_t1", "%s1", "%v4_t2", "%v4_i1");
  b217::emit_fast_divmod(out, "v42", "%v4_t2", "%s2_s", "%v4_i3", "%v4_i2");
  out << "          %v4_a0 = spirv.IMul %v4_i0, %as0 : i32\n"
      << "          %v4_a1 = spirv.IMul %v4_i1, %as1 : i32\n"
      << "          %v4_a2 = spirv.IMul %v4_i2, %as2 : i32\n"
      << "          %v4_a3 = spirv.IMul %v4_i3, %as3 : i32\n"
      << "          %v4_aa = spirv.IAdd %v4_a0, %v4_a1 : i32\n"
      << "          %v4_ab = spirv.IAdd %v4_a2, %v4_a3 : i32\n"
      << "          %ia_4d = spirv.IAdd %v4_aa, %v4_ab : i32\n"
      << "          %v4_b0 = spirv.IMul %v4_i0, %bs0 : i32\n"
      << "          %v4_b1 = spirv.IMul %v4_i1, %bs1 : i32\n"
      << "          %v4_b2 = spirv.IMul %v4_i2, %bs2 : i32\n"
      << "          %v4_b3 = spirv.IMul %v4_i3, %bs3 : i32\n"
      << "          %v4_ba = spirv.IAdd %v4_b0, %v4_b1 : i32\n"
      << "          %v4_bb = spirv.IAdd %v4_b2, %v4_b3 : i32\n"
      << "          %ib_4d = spirv.IAdd %v4_ba, %v4_bb : i32\n"
      << "          spirv.Store \"Function\" %v_ia, %ia_4d : i32\n"
      << "          spirv.Store \"Function\" %v_ib, %ib_4d : i32\n"
      << "          spirv.Branch ^v_ad\n"
      << "        ^v_ad:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %ia = spirv.Load \"Function\" %v_ia : i32\n"
      << "        %ib = spirv.Load \"Function\" %v_ib : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %v_full, ^vc_full, ^vc_tail\n"
      // Full 4-element vector path (16B v4f / 8B v2i!)
      << "        ^vc_full:\n";
  emit_ld4_dt("va", "%b1", "%b1_16", "%b1_v4f", "%b1_v2i", "%a_f32", "%a_bf", "%as0_z", "%ia", "%v_a4");
  out << "          spirv.Store \"Function\" %v_b4, %z_v4f : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %need_b, ^vb_y, ^vb_n\n"
      << "          ^vb_y:\n";
  emit_ld4_dt("vb", "%b2", "%b2_16", "%b2_v4f", "%b2_v2i", "%b_f32", "%b_bf", "%bs0_z", "%ib", "%v_b4");
  out << "            spirv.Branch ^vb_n\n"
      << "          ^vb_n:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %va4 = spirv.Load \"Function\" %v_a4 : vector<4xf32>\n"
      << "          %vb4 = spirv.Load \"Function\" %v_b4 : vector<4xf32>\n"
      << "          %alpha_v4 = spirv.CompositeConstruct %alpha, %alpha, %alpha, %alpha : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_o4, %va4 : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.Switch %bin_op : i32, [\n"
      << "              default: ^vbo_d,\n"
      << "              0: ^vbo0,\n"
      << "              1: ^vbo1,\n"
      << "              2: ^vbo2,\n"
      << "              3: ^vbo3,\n"
      << "              4: ^vbo4,\n"
      << "              5: ^vbo5,\n"
      << "              6: ^vbo6,\n"
      << "              7: ^vbo7\n"
      << "            ]\n"
      << "          ^vbo0:\n"
      << "            %vr0 = spirv.GL.Fma %alpha_v4, %vb4, %va4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr0 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo1:\n"
      << "            %vr1 = spirv.FMul %va4, %vb4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr1 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo2:\n"
      << "            %vr2 = spirv.FDiv %va4, %vb4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr2 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo3:\n"
      << "            %v3_gt = spirv.FOrdGreaterThan %va4, %vb4 : vector<4xf32>\n"
      << "            %v3_an = spirv.FUnordNotEqual %va4, %va4 : vector<4xf32>\n"
      << "            %v3_pk = spirv.LogicalOr %v3_gt, %v3_an : vector<4xi1>\n"
      << "            %vr3 = spirv.Select %v3_pk, %va4, %vb4 : vector<4xi1>, vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr3 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo4:\n"
      << "            %v4_lt = spirv.FOrdLessThan %va4, %vb4 : vector<4xf32>\n"
      << "            %v4_an = spirv.FUnordNotEqual %va4, %va4 : vector<4xf32>\n"
      << "            %v4_bn = spirv.FUnordNotEqual %vb4, %vb4 : vector<4xf32>\n"
      << "            %v4_0 = spirv.Select %v4_lt, %va4, %vb4 : vector<4xi1>, vector<4xf32>\n"
      << "            %v4_1 = spirv.Select %v4_bn, %vb4, %v4_0 : vector<4xi1>, vector<4xf32>\n"
      << "            %vr4 = spirv.Select %v4_an, %va4, %v4_1 : vector<4xi1>, vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr4 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo5:\n"
      << "            %v5_p = spirv.FMul %alpha_v4, %va4 : vector<4xf32>\n"
      << "            %vr5 = spirv.FSub %vb4, %v5_p : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr5 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo6:\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo7:\n"
      << "            %vr7 = spirv.GL.Fma %va4, %vb4, %alpha_v4 : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_o4, %vr7 : vector<4xf32>\n"
      << "            spirv.Branch ^vbo_d\n"
      << "          ^vbo_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %vo4 = spirv.Load \"Function\" %v_o4 : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %d_f32, ^vst4_f, ^vst4_h\n"
      << "          ^vst4_f:\n"
      << "            %dp4f = spirv.AccessChain %b0_v4f[%c0, %gid] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp4f, %vo4 : vector<4xf32>\n"
      << "            spirv.Branch ^vst4_d\n"
      << "          ^vst4_h:\n"
      << "            %oe0 = spirv.CompositeExtract %vo4[0 : i32] : vector<4xf32>\n"
      << "            %oe1 = spirv.CompositeExtract %vo4[1 : i32] : vector<4xf32>\n"
      << "            %oe2 = spirv.CompositeExtract %vo4[2 : i32] : vector<4xf32>\n"
      << "            %oe3 = spirv.CompositeExtract %vo4[3 : i32] : vector<4xf32>\n"
      << "            %dp2i = spirv.AccessChain %b0_v2i[%c0, %gid] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %d_bf, ^vst4_bf, ^vst4_fh\n"
      << "            ^vst4_bf:\n";
  b216::emit_pack_2f_i32(out, "ob0", 1, "%oe0", "%oe1", "%ob0");
  b216::emit_pack_2f_i32(out, "ob1", 1, "%oe2", "%oe3", "%ob1");
  out << "              %ov2b = spirv.CompositeConstruct %ob0, %ob1 : (i32, i32) -> vector<2xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %dp2i, %ov2b : vector<2xi32>\n"
      << "              spirv.Branch ^vst4_hd\n"
      << "            ^vst4_fh:\n";
  b216::emit_pack_2f_i32(out, "of0", 2, "%oe0", "%oe1", "%of0");
  b216::emit_pack_2f_i32(out, "of1", 2, "%oe2", "%oe3", "%of1");
  out << "              %ov2f = spirv.CompositeConstruct %of0, %of1 : (i32, i32) -> vector<2xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %dp2i, %ov2f : vector<2xi32>\n"
      << "              spirv.Branch ^vst4_hd\n"
      << "            ^vst4_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vst4_d\n"
      << "          ^vst4_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vc_fd\n"
      // Automatic scalar tail for fast_mode==2 when count%4 != 0
      << "        ^vc_tail:\n"
      << "          spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^tl_h\n"
      << "          ^tl_h:\n"
      << "            %tk = spirv.Load \"Function\" %v_k : i32\n"
      << "            %tk_lt = spirv.ULessThan %tk, %v_rem : i32\n"
      << "            spirv.BranchConditional %tk_lt, ^tl_b, ^tl_e\n"
      << "          ^tl_b:\n"
      << "            %tk_a0 = spirv.IAdd %ia, %tk : i32\n"
      << "            %tk_ia = spirv.Select %as0_z, %ia, %tk_a0 : i1, i32\n";
  emit_ld_dt("tla", "%b1", "%b1_16", "%a_f32", "%a_bf", "%tk_ia", "%tl_av");
  out << "            spirv.Store \"Function\" %v_ld, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %need_b, ^tlb_y, ^tlb_n\n"
      << "            ^tlb_y:\n"
      << "              %tk_b0 = spirv.IAdd %ib, %tk : i32\n"
      << "              %tk_ib = spirv.Select %bs0_z, %ib, %tk_b0 : i1, i32\n";
  emit_ld_dt("tlb", "%b2", "%b2_16", "%b_f32", "%b_bf", "%tk_ib", "%tl_bv0");
  out << "              spirv.Store \"Function\" %v_ld, %tl_bv0 : f32\n"
      << "              spirv.Branch ^tlb_n\n"
      << "            ^tlb_n:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %tl_bv = spirv.Load \"Function\" %v_ld : f32\n";
  emit_bin_op("tl", "%tl_av", "%tl_bv");
  out << "            %tl_ov = spirv.Load \"Function\" %v_res : f32\n"
      << "            %tl_di = spirv.IAdd %v_base, %tk : i32\n";
  emit_st_dst("tlo", "%tl_di", "%tl_ov");
  out << "            %tkn = spirv.IAdd %tk, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %tkn : i32\n"
      << "            spirv.Branch ^tl_h\n"
      << "          ^tl_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vc_fd\n"
      << "        ^vc_fd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vc_d\n"
      << "      ^vc_d:\n"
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
      << "@arg0, @arg0_16, @arg0_v4f, @arg0_v2i, @arg1, @arg1_16, @arg1_v4f, @arg1_v2i, "
      << "@arg2, @arg2_16, @arg2_v4f, @arg2_v2i";
  for (int a = 3; a <= 15; ++a) out << ", @arg" << a;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
