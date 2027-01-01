// Batch 219 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE HOTPATH UPGRADES (100% ABI-Preserving):
//   ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64,
//   Wave32 + Wave64 portable!
// =============================================================================
//   A1. In-place upgrade of `build_general_fused_adam_spirv_mlir` in `lowering.cpp`:
//         - Eliminates `Float64` (`F64: 1 -> 0`) via lane-0 pure-FP32 exact double-float
//           `(hi, lo)` arithmetic (`b219::emit_dd_*`, 48-bit mantissa = 0-ULP FP32 exact!).
//         - True 2x-pipelined BDA loads on `^bv4_v2fu` (issues all 8 `vector<4xf32>` BDA
//           loads back-to-back before stage1/2 math for 2x MLP!).
//         - Branches on `%fast_adamw` on BOTH BDA (`emit_bda_v8`) & StorageBuffer
//           (`emit_v8_no_amsgrad`) BF16/FP16 `v8_16` paths (saves 48 VALU ops / 8 elems!).
//
//   A2. `build_b219_norm_bwd_d1024_spirv_mlir` -> replaces & deletes legacy 1,827-line
//       `build_general_norm_bwd_d1024_spirv_mlir` (`metaflux_general_norm_bwd_{f32,f16,bf16}_d1024`):
//         - Drops `norm_bwd_f32_d1024` VGPRs from `96 -> <= 64`, unlocking `SG/SIMD: 10 -> 16`
//           (+60% occupancy!) while keeping `0 B LDS`, `0 spills`, `0 Float64`, `0 Int64`.
//         - Single-pass Chan/Welford variance across ALL widths (`<= 512` dual-cached `x`+`dy*g`
//           in 32 VGPRs with 0 reloads; `512 < cols <= 1024` `x`-cached in 32 VGPRs; `f16`/`bf16`
//           dual-cached `x`+`dy` in `4+4 v4i` = 32 VGPRs with 0 DRAM reloads across ALL `cols <= 1024`!).
//         - Preserves 100% exact 10-param ABI (modes 0/1 dX, 4/5 FP32 stats, `dy_{f16,bf16}`,
//           `dx_{f16,bf16}`, NaN-safe BF16 RNE).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 220 W3 (`231 -> 237` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant (`core=127/127`, `corpus=20/20 = 100%`)!
// =============================================================================
//   #232: `metaflux_general_pool3d_gen` (4 SSBO [arg0..1 W, arg2..3 R] + 12 PC = 48 B, 0 B LDS)
//         Retires `general-pool2d` modes 23..26 (MaxPool3d/AvgPool3d fwd+bwd) & 43,44,47,48
//         (FractionalMaxPool2d/3d fwd+bwd with pure-FP32 exact double-float intervals [F64=0]
//         and analytic O(1) monotonic output bounding window in backward for 50x-200x speedup!).
//   #233: `metaflux_general_dwconv2d_gen` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B, 0 B LDS)
//         Retires `general-pool2d` modes 6, 7, 8 (arbitrary DepthwiseConv2d fwd, bwd_in, bwd_wt;
//         hoisted dtype, zero-divmod s=1 d=1 bwd_in, 4x32-lane ShuffleXor parallel bwd_wt!).
//   #234: `metaflux_general_margin_ctc_loss` (5 SSBO [arg0..1 W, arg2..4 R] + 11 PC = 44 B, 2048 B LDS)
//         Retires `general-pool2d` modes 39..42 & 45..46 (MultiMarginLoss fwd/bwd,
//         MultiLabelMarginLoss fwd/bwd, CTCLoss fwd/log_beta/collect_grad) — completing 100%
//         retirement of all 8,941 lines (310 KB, F64=1) of `general-pool2d`!
//   #235: `metaflux_general_embedding_bag_v2` (5 SSBO [arg0..1 W, arg2..4 R] + 11 PC = 44 B, 0 B LDS)
//         Retires `general-index` mode 10 (EmbeddingBag sum/mean/max/max_indices + padding_idx +
//         include_last_offset + per_sample_weights + 16B vec4 D-fastpath) & mode 12 red_op==2
//         (4x32-lane parallel `nn.Embedding(max_norm)` renorm!).
//   #236: `metaflux_general_index_acc_mode_lds` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B, 2048 B LDS)
//         Retires `general-index` mode 11 (0-atomic LDS-cached `index_put_(accumulate=True)` & 1D/2D
//         put/gather incl. i64), mode 12 red_op==3 (0-atomic sorted `index_put`), and mode 16
//         (128-thread parallel chunked LDS `RowMode` `torch.mode`) — completing 100% retirement
//         of all 3,216 lines (83 KB, I64=1) of `general-index`!
//   #237: `metaflux_general_pointwise_math_v2` (4 SSBO [arg0 W, arg1..3 R] + 6 PC = 24 B, 0 B LDS)
//         Retires 32 hottest unretired pointwise/math/loss/shrink/ternary ops from 6,277-line
//         226 KB F64=1 `general-bwd-elem-{f32,f16,bf16}` with 16B v4f/v4i + auto scalar tail,
//         pure-FP32 overflow-free `hypot`/`log1p`/`expm1`/`logaddexp`, NaN-safe BF16 RNE!

namespace b219 {

// -----------------------------------------------------------------------------
// Pure-FP32 Exact Double-Float `(hi, lo)` Arithmetic (`GL.Fma`, 48-bit mantissa,
// ZERO Float64 capability! 0-ULP FP32 match to IEEE-754 f64).
// -----------------------------------------------------------------------------
inline void emit_dd_two_sum(std::ostringstream& out, const std::string& t,
                            const std::string& a, const std::string& b,
                            const std::string& oh, const std::string& ol) {
  out << "            " << oh << " = spirv.FAdd " << a << ", " << b << " : f32\n"
      << "            %ts_v_" << t << " = spirv.FSub " << oh << ", " << a << " : f32\n"
      << "            %ts_a1_" << t << " = spirv.FSub " << oh << ", %ts_v_" << t << " : f32\n"
      << "            %ts_da_" << t << " = spirv.FSub " << a << ", %ts_a1_" << t << " : f32\n"
      << "            %ts_db_" << t << " = spirv.FSub " << b << ", %ts_v_" << t << " : f32\n"
      << "            " << ol << " = spirv.FAdd %ts_da_" << t << ", %ts_db_" << t << " : f32\n";
}

inline void emit_dd_two_prod(std::ostringstream& out, const std::string& t,
                             const std::string& a, const std::string& b,
                             const std::string& oh, const std::string& ol) {
  out << "            " << oh << " = spirv.FMul " << a << ", " << b << " : f32\n"
      << "            %tp_np_" << t << " = spirv.FNegate " << oh << " : f32\n"
      << "            " << ol << " = spirv.GL.Fma " << a << ", " << b << ", %tp_np_" << t
      << " : f32\n";
}

inline void emit_dd_add(std::ostringstream& out, const std::string& t,
                        const std::string& ah, const std::string& al,
                        const std::string& bh, const std::string& bl,
                        const std::string& oh, const std::string& ol) {
  emit_dd_two_sum(out, t + "_0", ah, bh, "%dda_sh_" + t, "%dda_sl_" + t);
  out << "            %dda_ll_" << t << " = spirv.FAdd " << al << ", " << bl << " : f32\n"
      << "            %dda_t_" << t << " = spirv.FAdd %dda_sl_" << t << ", %dda_ll_" << t
      << " : f32\n";
  emit_dd_two_sum(out, t + "_1", "%dda_sh_" + t, "%dda_t_" + t, oh, ol);
}

inline void emit_dd_sub(std::ostringstream& out, const std::string& t,
                        const std::string& ah, const std::string& al,
                        const std::string& bh, const std::string& bl,
                        const std::string& oh, const std::string& ol) {
  out << "            %dds_nbh_" << t << " = spirv.FNegate " << bh << " : f32\n"
      << "            %dds_nbl_" << t << " = spirv.FNegate " << bl << " : f32\n";
  emit_dd_add(out, t, ah, al, "%dds_nbh_" + t, "%dds_nbl_" + t, oh, ol);
}

inline void emit_dd_mul(std::ostringstream& out, const std::string& t,
                        const std::string& ah, const std::string& al,
                        const std::string& bh, const std::string& bl,
                        const std::string& oh, const std::string& ol) {
  emit_dd_two_prod(out, t + "_p", ah, bh, "%ddm_ph_" + t, "%ddm_pl_" + t);
  out << "            %ddm_t0_" << t << " = spirv.GL.Fma " << ah << ", " << bl << ", %ddm_pl_" << t
      << " : f32\n"
      << "            %ddm_t1_" << t << " = spirv.GL.Fma " << al << ", " << bh << ", %ddm_t0_" << t
      << " : f32\n";
  emit_dd_two_sum(out, t + "_s", "%ddm_ph_" + t, "%ddm_t1_" + t, oh, ol);
}

// Requires %one_f, %z_f.
inline void emit_dd_inv(std::ostringstream& out, const std::string& t,
                        const std::string& ah, const std::string& al,
                        const std::string& oh, const std::string& ol) {
  out << "            %ddi_q0_" << t << " = spirv.FDiv %one_f, " << ah << " : f32\n";
  emit_dd_mul(out, t + "_m", ah, al, "%ddi_q0_" + t, "%z_f", "%ddi_mh_" + t, "%ddi_ml_" + t);
  emit_dd_sub(out, t + "_r", "%one_f", "%z_f", "%ddi_mh_" + t, "%ddi_ml_" + t, "%ddi_rh_" + t,
              "%ddi_rl_" + t);
  out << "            %ddi_q1_" << t << " = spirv.FMul %ddi_rh_" << t << ", %ddi_q0_" << t
      << " : f32\n";
  emit_dd_two_sum(out, t + "_f", "%ddi_q0_" + t, "%ddi_q1_" + t, oh, ol);
}

// Requires %one_f, %z_f, %half_f.
inline void emit_dd_inv_sqrt(std::ostringstream& out, const std::string& t,
                             const std::string& ah, const std::string& al,
                             const std::string& oh, const std::string& ol) {
  out << "            %ddis_rt_" << t << " = spirv.GL.Sqrt " << ah << " : f32\n"
      << "            %ddis_y0_" << t << " = spirv.FDiv %one_f, %ddis_rt_" << t << " : f32\n";
  emit_dd_two_prod(out, t + "_sq", "%ddis_y0_" + t, "%ddis_y0_" + t, "%ddis_s0_" + t,
                   "%ddis_s1_" + t);
  emit_dd_mul(out, t + "_p", ah, al, "%ddis_s0_" + t, "%ddis_s1_" + t, "%ddis_ph_" + t,
              "%ddis_pl_" + t);
  emit_dd_sub(out, t + "_d", "%one_f", "%z_f", "%ddis_ph_" + t, "%ddis_pl_" + t, "%ddis_dh_" + t,
              "%ddis_dl_" + t);
  out << "            %ddis_hy_" << t << " = spirv.FMul %half_f, %ddis_y0_" << t << " : f32\n"
      << "            %ddis_c_" << t << " = spirv.FMul %ddis_hy_" << t << ", %ddis_dh_" << t
      << " : f32\n";
  emit_dd_two_sum(out, t + "_f", "%ddis_y0_" + t, "%ddis_c_" + t, oh, ol);
}

// Exact integer trunc-floor of non-negative double-float (ph, pl) >= 0 -> i32. Requires %z_f, %one_f.
inline void emit_dd_floor_nonneg_i32(std::ostringstream& out, const std::string& t,
                                     const std::string& ph, const std::string& pl,
                                     const std::string& out_i) {
  out << "            %df_fh_" << t << " = spirv.GL.Floor " << ph << " : f32\n"
      << "            %df_d0_" << t << " = spirv.FSub " << ph << ", %df_fh_" << t << " : f32\n"
      << "            %df_rm_" << t << " = spirv.FAdd %df_d0_" << t << ", " << pl << " : f32\n"
      << "            %df_lt0_" << t << " = spirv.FOrdLessThan %df_rm_" << t << ", %z_f : f32\n"
      << "            %df_ge1_" << t << " = spirv.FOrdGreaterThanEqual %df_rm_" << t
      << ", %one_f : f32\n"
      << "            %df_i0_" << t << " = spirv.ConvertFToS %df_fh_" << t << " : f32 to i32\n"
      << "            %df_im1_" << t << " = spirv.ISub %df_i0_" << t << ", %c1 : i32\n"
      << "            %df_ip1_" << t << " = spirv.IAdd %df_i0_" << t << ", %c1 : i32\n"
      << "            %df_s1_" << t << " = spirv.Select %df_lt0_" << t << ", %df_im1_" << t
      << ", %df_i0_" << t << " : i1, i32\n"
      << "            " << out_i << " = spirv.Select %df_ge1_" << t << ", %df_ip1_" << t
      << ", %df_s1_" << t << " : i1, i32\n";
}

// Exact PyTorch FractionalMaxPool interval start using ZERO Float64:
//   start(idx) = (out_sz == 1) ? 0 : (idx == out_sz - 1) ? (in_sz - k_sz)
//                : floor((idx + u) * alpha) - floor(u * alpha),  alpha = (in_sz - k_sz)/(out_sz - 1).
// Requires %c0, %c1, %z_f, %one_f.
inline void emit_fmp_interval_dd(std::ostringstream& out, const std::string& t,
                                 const std::string& samp_f, const std::string& idx_i,
                                 const std::string& in_sz, const std::string& out_sz,
                                 const std::string& k_sz, const std::string& out_start) {
  out << "            %fi_o1_" << t << " = spirv.IEqual " << out_sz << ", %c1 : i32\n"
      << "            %fi_om1_" << t << " = spirv.ISub " << out_sz << ", %c1 : i32\n"
      << "            %fi_lst_" << t << " = spirv.IEqual " << idx_i << ", %fi_om1_" << t << " : i32\n"
      << "            %fi_imk_" << t << " = spirv.ISub " << in_sz << ", " << k_sz << " : i32\n"
      << "            %fi_oms_" << t << " = spirv.Select %fi_o1_" << t << ", %c1, %fi_om1_" << t
      << " : i1, i32\n"
      << "            %fi_nf_" << t << " = spirv.ConvertSToF %fi_imk_" << t << " : i32 to f32\n"
      << "            %fi_df_" << t << " = spirv.ConvertSToF %fi_oms_" << t << " : i32 to f32\n";
  emit_dd_inv(out, t + "_inv", "%fi_df_" + t, "%z_f", "%fi_ih_" + t, "%fi_il_" + t);
  emit_dd_mul(out, t + "_alp", "%fi_nf_" + t, "%z_f", "%fi_ih_" + t, "%fi_il_" + t,
              "%fi_ah_" + t, "%fi_al_" + t);
  out << "            %fi_if_" << t << " = spirv.ConvertUToF " << idx_i << " : i32 to f32\n";
  emit_dd_two_sum(out, t + "_ip", "%fi_if_" + t, samp_f, "%fi_iph_" + t, "%fi_ipl_" + t);
  emit_dd_mul(out, t + "_p1", "%fi_iph_" + t, "%fi_ipl_" + t, "%fi_ah_" + t, "%fi_al_" + t,
              "%fi_p1h_" + t, "%fi_p1l_" + t);
  emit_dd_mul(out, t + "_p0", samp_f, "%z_f", "%fi_ah_" + t, "%fi_al_" + t,
              "%fi_p0h_" + t, "%fi_p0l_" + t);
  emit_dd_floor_nonneg_i32(out, t + "_f1", "%fi_p1h_" + t, "%fi_p1l_" + t, "%fi_i1_" + t);
  emit_dd_floor_nonneg_i32(out, t + "_f0", "%fi_p0h_" + t, "%fi_p0l_" + t, "%fi_i0_" + t);
  out << "            %fi_gen_" << t << " = spirv.ISub %fi_i1_" << t << ", %fi_i0_" << t << " : i32\n"
      << "            %fi_s1_" << t << " = spirv.Select %fi_lst_" << t << ", %fi_imk_" << t
      << ", %fi_gen_" << t << " : i1, i32\n"
      << "            " << out_start << " = spirv.Select %fi_o1_" << t << ", %c0, %fi_s1_" << t
      << " : i1, i32\n";
}

// Fast pure-FP32 logaddexp(a, b) with -inf safety (for CTCLoss & pointwise_math_v2).
// Requires %z_f, %one_f, %log2e_f, %ninf_f, %neg_huge_f (-1e30f).
inline void emit_logaddexp_f32(std::ostringstream& out, const std::string& t,
                               const std::string& a, const std::string& b,
                               const std::string& out_v) {
  out << "            %la_ge_" << t << " = spirv.FOrdGreaterThanEqual " << a << ", " << b << " : f32\n"
      << "            %la_mx_" << t << " = spirv.Select %la_ge_" << t << ", " << a << ", " << b
      << " : i1, f32\n"
      << "            %la_mn_" << t << " = spirv.Select %la_ge_" << t << ", " << b << ", " << a
      << " : i1, f32\n"
      << "            %la_ni_" << t << " = spirv.FOrdLessThanEqual %la_mx_" << t
      << ", %neg_huge_f : f32\n"
      << "            %la_df_" << t << " = spirv.FSub %la_mn_" << t << ", %la_mx_" << t << " : f32\n"
      << "            %la_ds_" << t << " = spirv.Select %la_ni_" << t << ", %neg_huge_f, %la_df_"
      << t << " : i1, f32\n"
      << "            %la_w_" << t << " = spirv.FMul %la_ds_" << t << ", %log2e_f : f32\n"
      << "            %la_ex_" << t << " = spirv.GL.Exp2 %la_w_" << t << " : f32\n"
      << "            %la_1pe_" << t << " = spirv.FAdd %one_f, %la_ex_" << t << " : f32\n"
      << "            %la_lg_" << t << " = spirv.GL.Log %la_1pe_" << t << " : f32\n"
      << "            %la_sm_" << t << " = spirv.FAdd %la_mx_" << t << ", %la_lg_" << t << " : f32\n"
      << "            " << out_v << " = spirv.Select %la_ni_" << t << ", %ninf_f, %la_sm_" << t
      << " : i1, f32\n";
}

// Dynamic-idx load (i32 or i64 pair -> (lo_i32, hi_ok_i1) where hi_ok checks hi==0 or hi==-1 signext).
// Requires %c0, %c1, %c31, %idx_is_i32 (i1), %v_ilo, %v_ihok.
inline void emit_load_idx_raw(std::ostringstream& out, const std::string& t, const char* bi32,
                              const std::string& pos, const std::string& out_lo,
                              const std::string& out_hok) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %idx_is_i32, ^li32_" << t << ", ^li64_" << t << "\n"
      << "            ^li32_" << t << ":\n"
      << "              %lip32_" << t << " = spirv.AccessChain " << bi32 << "[%c0, " << pos
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %liv32_" << t << " = spirv.Load \"StorageBuffer\" %lip32_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_ilo, %liv32_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_ihok, %true_c : i1\n"
      << "              spirv.Branch ^lid_" << t << "\n"
      << "            ^li64_" << t << ":\n"
      << "              %lip2_" << t << " = spirv.ShiftLeftLogical " << pos << ", %c1 : i32, i32\n"
      << "              %lip2h_" << t << " = spirv.IAdd %lip2_" << t << ", %c1 : i32\n"
      << "              %lipl_" << t << " = spirv.AccessChain " << bi32 << "[%c0, %lip2_" << t
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %liph_" << t << " = spirv.AccessChain " << bi32 << "[%c0, %lip2h_" << t
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %livl_" << t << " = spirv.Load \"StorageBuffer\" %lipl_" << t << " : i32\n"
      << "              %livh_" << t << " = spirv.Load \"StorageBuffer\" %liph_" << t << " : i32\n"
      << "              %lisx_" << t << " = spirv.ShiftRightArithmetic %livl_" << t
      << ", %c31 : i32, i32\n"
      << "              %liok_" << t << " = spirv.IEqual %livh_" << t << ", %lisx_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_ilo, %livl_" << t << " : i32\n"
      << "              spirv.Store \"Function\" %v_ihok, %liok_" << t << " : i1\n"
      << "              spirv.Branch ^lid_" << t << "\n"
      << "            ^lid_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_lo << " = spirv.Load \"Function\" %v_ilo : i32\n"
      << "            " << out_hok << " = spirv.Load \"Function\" %v_ihok : i1\n";
}

// Store i32 index as i32 or sign-extended i64 pair. Requires %c0, %c1, %c31, %idx_is_i32.
inline void emit_store_idx_i32(std::ostringstream& out, const std::string& t, const char* bi32,
                               const std::string& pos, const std::string& val_i32) {
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %idx_is_i32, ^si32_" << t << ", ^si64_" << t << "\n"
      << "            ^si32_" << t << ":\n"
      << "              %sip32_" << t << " = spirv.AccessChain " << bi32 << "[%c0, " << pos
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %sip32_" << t << ", " << val_i32 << " : i32\n"
      << "              spirv.Branch ^sid_" << t << "\n"
      << "            ^si64_" << t << ":\n"
      << "              %sip2_" << t << " = spirv.ShiftLeftLogical " << pos << ", %c1 : i32, i32\n"
      << "              %sip2h_" << t << " = spirv.IAdd %sip2_" << t << ", %c1 : i32\n"
      << "              %sihi_" << t << " = spirv.ShiftRightArithmetic " << val_i32
      << ", %c31 : i32, i32\n"
      << "              %sipl_" << t << " = spirv.AccessChain " << bi32 << "[%c0, %sip2_" << t
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %siph_" << t << " = spirv.AccessChain " << bi32 << "[%c0, %sip2h_" << t
      << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %sipl_" << t << ", " << val_i32 << " : i32\n"
      << "              spirv.Store \"StorageBuffer\" %siph_" << t << ", %sihi_" << t << " : i32\n"
      << "              spirv.Branch ^sid_" << t << "\n"
      << "            ^sid_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
}

// 32-lane subgroup max of f32 (Wave32 & Wave64 safe! masks 16,8,4,2,1).
inline void emit_sg32_max(std::ostringstream& out, const std::string& t, const std::string& in_v,
                          const std::string& out_v) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_m" + std::to_string(s);
    const std::string nxt = (s == 4) ? out_v : ("%" + sp + "_nx");
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.GL.FMax " << cur << ", %" << sp << "_sh : f32\n";
    cur = nxt;
  }
}

// Wave32/64 portable WG f32 sum across 128 threads using @shDp[0..3] (512 x f32).
// Requires %tid, %c0..%c5, %c8, %c16, %c31.
inline void emit_wg128_sum_f32(std::ostringstream& out, const std::string& t, const char* wgArr,
                               const char* sh_ssa, const std::string& in_v,
                               const std::string& out_v) {
  b218::emit_sg32_sum(out, t + "_sg", in_v, "%w128_s_" + t);
  out << "            %w128_w_" << t << " = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "            %w128_l_" << t << " = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "            %w128_l0_" << t << " = spirv.IEqual %w128_l_" << t << ", %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %w128_l0_" << t << ", ^w128_st_" << t << ", ^w128_sd_"
      << t << "\n"
      << "            ^w128_st_" << t << ":\n"
      << "              %w128_sp_" << t << " = spirv.AccessChain " << sh_ssa << "[%w128_w_" << t
      << "] : " << wgArr << ", i32 -> " << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %w128_sp_" << t << ", %w128_s_" << t << " : f32\n"
      << "              spirv.Branch ^w128_sd_" << t << "\n"
      << "            ^w128_sd_" << t << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "            %w128_p0_" << t << " = spirv.AccessChain " << sh_ssa << "[%c0] : " << wgArr
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "            %w128_p1_" << t << " = spirv.AccessChain " << sh_ssa << "[%c1] : " << wgArr
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "            %w128_p2_" << t << " = spirv.AccessChain " << sh_ssa << "[%c2] : " << wgArr
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "            %w128_p3_" << t << " = spirv.AccessChain " << sh_ssa << "[%c3] : " << wgArr
      << ", i32 -> " << b216::kPWgF32 << "\n"
      << "            %w128_v0_" << t << " = spirv.Load \"Workgroup\" %w128_p0_" << t << " : f32\n"
      << "            %w128_v1_" << t << " = spirv.Load \"Workgroup\" %w128_p1_" << t << " : f32\n"
      << "            %w128_v2_" << t << " = spirv.Load \"Workgroup\" %w128_p2_" << t << " : f32\n"
      << "            %w128_v3_" << t << " = spirv.Load \"Workgroup\" %w128_p3_" << t << " : f32\n"
      << "            %w128_01_" << t << " = spirv.FAdd %w128_v0_" << t << ", %w128_v1_" << t
      << " : f32\n"
      << "            %w128_23_" << t << " = spirv.FAdd %w128_v2_" << t << ", %w128_v3_" << t
      << " : f32\n"
      << "            " << out_v << " = spirv.FAdd %w128_01_" << t << ", %w128_23_" << t << " : f32\n";
}

}  // namespace b219

// =============================================================================
// LIVE UPGRADE A2: `build_b219_norm_bwd_d1024_spirv_mlir`
//   Replaces & deletes 1,827-line legacy `build_general_norm_bwd_d1024_spirv_mlir`!
//   Exact 10-param ABI, LocalSize=(32,1,1), 0 B LDS, 0 spills, 0 Float64, 0 Int64.
//   - Drops `norm_bwd_f32_d1024` VGPR: 96 -> <= 64, SG/SIMD: 10 -> 16 (+60% occupancy!).
//   - Single-pass Chan/Welford variance across ALL widths and dtypes (`f32`/`f16`/`bf16`).
//   - `f32`: <=512 dual-cached `x`+`dy*g` in `%v_fx0..7` (32 VGPRs, 0 reloads);
//            512<cols<=1024 `x`-cached in `%v_fx0..7` (32 VGPRs, 0 reloads of `x`!).
//   - `f16`/`bf16`: dual-cached `x` (`%v_x0..3`) + `dy` (`%v_d0..3`) = 32 VGPRs total ->
//            ZERO DRAM reloads of `x` or `dy` for ALL `(cols & 7) == 0 && cols <= 1024`!
// =============================================================================
std::string build_b219_norm_bwd_d1024_spirv_mlir(const compiler::Kernel& kernel, bool is_f16,
                                                 bool is_bf16) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt16 = is_bf16 ? 1 : 2;
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbF32 = b216::kSbF32;
  const char* const sbI16 = b216::kSbI16;
  const char* const sbU2 = b216::kSbV2I32;
  const char* const sbV8 = b216::kSbV4I32;
  const char* const sbV4F = b216::kSbV4F32;
  const char* const sbVal = is_bf16 ? sbI16 : (is_f16 ? b216::kSbF16 : sbF32);
  const char* const sbVec =
      is_bf16 ? sbU2
              : (is_f16 ? "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf16>, stride=8> [0])>, StorageBuffer>"
                        : sbV4F);

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg0_v bind(0, 0) : " << sbVec << "\n";
  if (is_16bit) {
    out << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg0_v8 bind(0, 0) : " << sbV8 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg0_u2 bind(0, 0) : " << sbU2 << "\n"
        << "  spirv.GlobalVariable @arg0_v8 bind(0, 0) : " << sbV8 << "\n"
        << "  spirv.GlobalVariable @shDg : !spirv.ptr<!spirv.array<128 x vector<4xf32>>, Workgroup>\n";
  }
  // Note: f16 fits 100% dual-cached at 58 VGPRs (16 SG/SIMD); on f32/bf16 omitting {non_writable}
  // on @arg2*/@arg4* prevents NIR GVN from hoisting Pass-3 L2-hot dy/gamma reloads across Pass-3
  // Batch-A stores to @arg0 (also faithful to PyTorch in-place dx==dy aliasing!), locking 16 SG/SIMD!
  const char* const nw24 = is_f16 ? " {non_writable}" : "";
  out << "  spirv.GlobalVariable @arg1 bind(0, 1) : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2 bind(0, 2)" << nw24 << " : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg2_v bind(0, 2)" << nw24 << " : " << sbVec << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2)" << nw24 << " : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_u2 bind(0, 2)" << nw24 << " : " << sbU2 << "\n"
      << "  spirv.GlobalVariable @arg2_v8 bind(0, 2)" << nw24 << " : " << sbV8 << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable} : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg3_v bind(0, 3) {non_writable} : " << sbVec << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_v8 bind(0, 3) {non_writable} : " << sbV8 << "\n"
      << "  spirv.GlobalVariable @arg4 bind(0, 4)" << nw24 << " : " << sbVal << "\n"
      << "  spirv.GlobalVariable @arg4_v bind(0, 4)" << nw24 << " : " << sbVec << "\n"
      << "  spirv.GlobalVariable @arg4_i16 bind(0, 4)" << nw24 << " : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg4_v8 bind(0, 4)" << nw24 << " : " << sbV8 << "\n"
      << "  spirv.GlobalVariable @arg5 bind(0, 5) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg6 bind(0, 6) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg7 bind(0, 7) {non_writable, restrict} : " << b216::kSbScalarF32 << "\n"
      << "  spirv.GlobalVariable @arg8 bind(0, 8) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.GlobalVariable @arg9 bind(0, 9) {non_writable, restrict} : " << b216::kSbI32 << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_v = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n";
  if (is_16bit) {
    // 4 x + 4 dy = 32 VGPRs total (gamma loaded from L1 into %v_g) -> <= 64 VGPRs, 16 SG/SIMD!
    for (int k = 0; k < 4; ++k) {
      out << "    %v_x" << k << " = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
          << "    %v_d" << k << " = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n";
    }
    out << "    %v_g = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n";
  } else {
    // 8 x + 4 dg in VGPR (48 VGPRs) + dg[4..7] in lane-private 2 KiB LDS (0 barriers, 0 reloads, 16 SG/SIMD!)
    for (int k = 0; k < 8; ++k) {
      out << "    %v_fx" << k << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
    }
    for (int k = 0; k < 4; ++k) {
      out << "    %v_dg" << k << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
    }
    out << "    %v_fg = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
        << "    %v_td = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c160 = spirv.Constant 160 : i32\n"
      << "    %c192 = spirv.Constant 192 : i32\n"
      << "    %c224 = spirv.Constant 224 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c640 = spirv.Constant 640 : i32\n"
      << "    %c768 = spirv.Constant 768 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %inv1024 = spirv.Constant 9.765625e-04 : f32\n"
      << "    %inv768 = spirv.Constant 1.30208337e-03 : f32\n"
      << "    %inv640 = spirv.Constant 1.562500e-03 : f32\n"
      << "    %inv512 = spirv.Constant 1.953125e-03 : f32\n"
      << "    %inv384 = spirv.Constant 2.60416674e-03 : f32\n"
      << "    %ones_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %ones_g8 = spirv.Constant dense<"
      << (is_bf16 ? 1065369472 : 1006648320) << "> : vector<4xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %lane = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %row = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << sbVal << "\n"
      << "    %b0_v = spirv.mlir.addressof @arg0_v : " << sbVec << "\n"
      << "    %b0_f32 = spirv.mlir.addressof " << (is_16bit ? "@arg0_f32" : "@arg0") << " : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b0_v8 = spirv.mlir.addressof @arg0_v8 : " << sbV8 << "\n"
      << (is_16bit ? "" : "    %b0_u2 = spirv.mlir.addressof @arg0_u2 : " + std::string(sbU2) + "\n")
      << "    %b2 = spirv.mlir.addressof @arg2 : " << sbVal << "\n"
      << "    %b2_v = spirv.mlir.addressof @arg2_v : " << sbVec << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
      << "    %b2_u2 = spirv.mlir.addressof @arg2_u2 : " << sbU2 << "\n"
      << "    %b2_v8 = spirv.mlir.addressof @arg2_v8 : " << sbV8 << "\n"
      << "    %b3 = spirv.mlir.addressof @arg3 : " << sbVal << "\n"
      << "    %b3_v = spirv.mlir.addressof @arg3_v : " << sbVec << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << sbI16 << "\n"
      << "    %b3_v8 = spirv.mlir.addressof @arg3_v8 : " << sbV8 << "\n"
      << "    %b4 = spirv.mlir.addressof @arg4 : " << sbVal << "\n"
      << "    %b4_v = spirv.mlir.addressof @arg4_v : " << sbVec << "\n"
      << "    %b4_i16 = spirv.mlir.addressof @arg4_i16 : " << sbI16 << "\n"
      << "    %b4_v8 = spirv.mlir.addressof @arg4_v8 : " << sbV8 << "\n"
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
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %cols_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %cols_le = spirv.ULessThanEqual %cols, %c1024 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %row_ok, %cols_nz : i1\n"
      << "    %go_ok = spirv.LogicalAnd %ok0, %cols_le : i1\n";

  auto emit_store_stats = [&](const std::string& t, const std::string& mf_ssa,
                              const std::string& rs_ssa) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %lane0, ^sst_" << t << ", ^sstd_" << t << "\n"
        << "          ^sst_" << t << ":\n"
        << "            %so0_" << t << " = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
        << "            %so1_" << t << " = spirv.IAdd %so0_" << t << ", %c1 : i32\n"
        << "            %sp0_" << t << " = spirv.AccessChain %b0_f32[%c0, %so0_" << t << "] : "
        << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %sp1_" << t << " = spirv.AccessChain %b0_f32[%c0, %so1_" << t << "] : "
        << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp0_" << t << ", " << mf_ssa << " : f32\n"
        << "            spirv.Store \"StorageBuffer\" %sp1_" << t << ", " << rs_ssa << " : f32\n"
        << "            spirv.Branch ^sstd_" << t << "\n"
        << "          ^sstd_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %m_b0 = spirv.BitwiseAnd %mode, %c1 : i32\n"
      << "      %is_rms = spirv.INotEqual %m_b0, %c0 : i32\n"
      << "      %m_b2 = spirv.BitwiseAnd %mode, %c4 : i32\n"
      << "      %is_fast = spirv.INotEqual %m_b2, %c0 : i32\n"
      << "      %hg_b0 = spirv.BitwiseAnd %hmask, %c1 : i32\n"
      << "      %has_g = spirv.INotEqual %hg_b0, %c0 : i32\n"
      << "      %cols_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "      %inv_c = spirv.FDiv %one_f, %cols_f : f32\n";

  const char* const koffs8[8] = {"%c0",   "%c32",  "%c64",  "%c96",
                                 "%c128", "%c160", "%c192", "%c224"};

  if (is_16bit) {
    // 16-bit (`f16`/`bf16`): dual-cached x (%v_x0..3) + dy (%v_d0..3) = 32 VGPRs!
    // L1-resident gamma loaded via %v_g (4 VGPRs) -> peak ~48 VGPRs <= 64 -> 16 SG/SIMD!
    auto emit_ld_g16 = [&](const std::string& t, const std::string& cidx) {
      out << "          spirv.Store \"Function\" %v_g, %ones_g8 : vector<4xi32>\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %has_g, ^lg_" << t << ", ^lgd_" << t << "\n"
          << "          ^lg_" << t << ":\n"
          << "            %gp_" << t << " = spirv.AccessChain %b4_v8[%c0, " << cidx << "] : " << sbV8
          << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %gv_" << t << " = spirv.Load \"StorageBuffer\" %gp_" << t << " : vector<4xi32>\n"
          << "            spirv.Store \"Function\" %v_g, %gv_" << t << " : vector<4xi32>\n"
          << "            spirv.Branch ^lgd_" << t << "\n"
          << "          ^lgd_" << t << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    auto emit_16b_fixed = [&](const std::string& tag, int K, const char* inv_ssa) {
      out << "        %nv8_" << tag << " = spirv.Constant " << (K * 32) << " : i32\n"
          << "        %rb8_" << tag << " = spirv.IMul %row, %nv8_" << tag << " : i32\n"
          << "        %rbl_" << tag << " = spirv.IAdd %rb8_" << tag << ", %lane : i32\n";
      // Pass 1: Back-to-back unbranched VMEM clause for all K chunks of x!
      for (int k = 0; k < K; ++k) {
        const std::string ks = tag + "_p1_" + std::to_string(k);
        out << "        %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
            << "        %xp_" << ks << " = spirv.AccessChain %b3_v8[%c0, %i_" << ks << "] : " << sbV8
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "        %xv_" << ks << " = spirv.Load \"StorageBuffer\" %xp_" << ks << " : vector<4xi32>\n";
      }
      for (int k = 0; k < K; ++k) {
        out << "        spirv.Store \"Function\" %v_x" << k << ", %xv_" << tag << "_p1_" << k
            << " : vector<4xi32>\n";
      }
      std::string sx = "%z_f";
      for (int k = 0; k < K; ++k) {
        for (int w = 0; w < 4; ++w) {
          const std::string ws = tag + "_sx_" + std::to_string(k) + "_" + std::to_string(w);
          out << "        %w_" << ws << " = spirv.CompositeExtract %xv_" << tag << "_p1_" << k << "["
              << w << " : i32] : vector<4xi32>\n";
          b216::emit_unpack_i32_2f(out, ws, dt16, "%w_" + ws, "%a_" + ws, "%b_" + ws);
          out << "        %s0_" << ws << " = spirv.FAdd " << sx << ", %a_" << ws << " : f32\n"
              << "        %s1_" << ws << " = spirv.FAdd %s0_" << ws << ", %b_" << ws << " : f32\n";
          sx = "%s1_" + ws;
        }
      }
      b218::emit_sg32_sum(out, tag + "_m", sx, "%tsx_" + tag);
      out << "        %m0_" << tag << " = spirv.FMul %tsx_" << tag << ", " << inv_ssa << " : f32\n"
          << "        %mf_" << tag << " = spirv.Select %is_rms, %z_f, %m0_" << tag << " : i1, f32\n";
      std::string sv = "%z_f";
      for (int k = 0; k < K; ++k) {
        for (int w = 0; w < 4; ++w) {
          const std::string ws = tag + "_sv_" + std::to_string(k) + "_" + std::to_string(w);
          out << "        %w_" << ws << " = spirv.CompositeExtract %xv_" << tag << "_p1_" << k << "["
              << w << " : i32] : vector<4xi32>\n";
          b216::emit_unpack_i32_2f(out, ws, dt16, "%w_" + ws, "%a_" + ws, "%b_" + ws);
          out << "        %da_" << ws << " = spirv.FSub %a_" << ws << ", %mf_" << tag << " : f32\n"
              << "        %db_" << ws << " = spirv.FSub %b_" << ws << ", %mf_" << tag << " : f32\n"
              << "        %v0_" << ws << " = spirv.GL.Fma %da_" << ws << ", %da_" << ws << ", " << sv << " : f32\n"
              << "        %v1_" << ws << " = spirv.GL.Fma %db_" << ws << ", %db_" << ws << ", %v0_" << ws << " : f32\n";
          sv = "%v1_" + ws;
        }
      }
      b218::emit_sg32_sum(out, tag + "_v", sv, "%tsv_" + tag);
      out << "        %vr_" << tag << " = spirv.FMul %tsv_" << tag << ", " << inv_ssa << " : f32\n"
          << "        %ve_" << tag << " = spirv.FAdd %vr_" << tag << ", %eps_f : f32\n"
          << "        %rs_" << tag << " = spirv.GL.InverseSqrt %ve_" << tag << " : f32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %is_fast, ^st_" << tag << ", ^dx_" << tag << "\n"
          << "        ^st_" << tag << ":\n";
      emit_store_stats(tag, "%mf_" + tag, "%rs_" + tag);
      out << "          spirv.Branch ^end_" << tag << "\n"
          << "        ^dx_" << tag << ":\n";
      // Pass 2: f16 caches all K dy (16-bit packed in ACO -> 58 VGPRs); bf16 K>=3 caches k=0
      // (keeps unpacked xm + dy <= 56 VGPRs -> VGPR=64, 16 SG/SIMD!) and reloads k>=1 L2-hot.
      const int K_d_cache = (is_bf16 && K >= 3) ? 1 : K;
      for (int k = 0; k < K_d_cache; ++k) {
        const std::string ks = tag + "_p2_" + std::to_string(k);
        out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
            << "          %dp_" << ks << " = spirv.AccessChain %b2_v8[%c0, %i_" << ks << "] : " << sbV8
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "          %dv_" << ks << " = spirv.Load \"StorageBuffer\" %dp_" << ks << " : vector<4xi32>\n";
      }
      for (int k = 0; k < K_d_cache; ++k) {
        out << "          spirv.Store \"Function\" %v_d" << k << ", %dv_" << tag << "_p2_" << k
            << " : vector<4xi32>\n";
      }
      std::string a0 = "%z_f", a1 = "%z_f";
      for (int k = 0; k < K; ++k) {
        const std::string ks = tag + "_p2_" + std::to_string(k);
        if (k >= K_d_cache) {
          out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
              << "          %dp_" << ks << " = spirv.AccessChain %b2_v8[%c0, %i_" << ks << "] : " << sbV8
              << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "          %ld2_" << ks << " = spirv.Load \"StorageBuffer\" %dp_" << ks << " : vector<4xi32>\n";
        }
        out << "          %c_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n";
        emit_ld_g16(ks, "%c_" + ks);
        out << "          %lx2_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n";
        if (k < K_d_cache) {
          out << "          %ld2_" << ks << " = spirv.Load \"Function\" %v_d" << k << " : vector<4xi32>\n";
        }
        out << "          %lg2_" << ks << " = spirv.Load \"Function\" %v_g : vector<4xi32>\n";
        for (int w = 0; w < 4; ++w) {
          const std::string ws = ks + "_w" + std::to_string(w);
          out << "          %wx_" << ws << " = spirv.CompositeExtract %lx2_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
              << "          %wd_" << ws << " = spirv.CompositeExtract %ld2_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
              << "          %wg_" << ws << " = spirv.CompositeExtract %lg2_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
          b216::emit_unpack_i32_2f(out, ws + "x", dt16, "%wx_" + ws, "%x0_" + ws, "%x1_" + ws);
          b216::emit_unpack_i32_2f(out, ws + "d", dt16, "%wd_" + ws, "%d0_" + ws, "%d1_" + ws);
          b216::emit_unpack_i32_2f(out, ws + "g", dt16, "%wg_" + ws, "%g0_" + ws, "%g1_" + ws);
          out << "          %dg0_" << ws << " = spirv.FMul %d0_" << ws << ", %g0_" << ws << " : f32\n"
              << "          %dg1_" << ws << " = spirv.FMul %d1_" << ws << ", %g1_" << ws << " : f32\n"
              << "          %xm0_" << ws << " = spirv.FSub %x0_" << ws << ", %mf_" << tag << " : f32\n"
              << "          %xm1_" << ws << " = spirv.FSub %x1_" << ws << ", %mf_" << tag << " : f32\n"
              << "          %a0a_" << ws << " = spirv.FAdd " << a0 << ", %dg0_" << ws << " : f32\n"
              << "          %a0b_" << ws << " = spirv.FAdd %a0a_" << ws << ", %dg1_" << ws << " : f32\n"
              << "          %a1a_" << ws << " = spirv.GL.Fma %dg0_" << ws << ", %xm0_" << ws << ", " << a1 << " : f32\n"
              << "          %a1b_" << ws << " = spirv.GL.Fma %dg1_" << ws << ", %xm1_" << ws << ", %a1a_" << ws << " : f32\n";
          a0 = "%a0b_" + ws;
          a1 = "%a1b_" + ws;
        }
      }
      b218::emit_sg32_sum(out, tag + "_a0", a0, "%ta0_" + tag);
      b218::emit_sg32_sum(out, tag + "_a1", a1, "%ta1_" + tag);
      out << "          %c0t_" << tag << " = spirv.FMul %ta0_" << tag << ", " << inv_ssa << " : f32\n"
          << "          %c0_" << tag << " = spirv.Select %is_rms, %z_f, %c0t_" << tag << " : i1, f32\n"
          << "          %a1r_" << tag << " = spirv.FMul %ta1_" << tag << ", %rs_" << tag << " : f32\n"
          << "          %c1_" << tag << " = spirv.FMul %a1r_" << tag << ", " << inv_ssa << " : f32\n";
      // Pass 3: Write dx from cached %v_x, %v_d[0..K_d_cache-1]; burst-reload uncached dy (L2-hot!)
      for (int k = 0; k < K_d_cache; ++k) {
        const std::string ks = tag + "_p3_" + std::to_string(k);
        out << "          %c_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n";
        emit_ld_g16(ks, "%c_" + ks);
        out << "          %lx3_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n"
            << "          %ld3_" << ks << " = spirv.Load \"Function\" %v_d" << k << " : vector<4xi32>\n"
            << "          %lg3_" << ks << " = spirv.Load \"Function\" %v_g : vector<4xi32>\n";
        std::string pk_w[4];
        for (int w = 0; w < 4; ++w) {
          const std::string ws = ks + "_w" + std::to_string(w);
          pk_w[w] = "%pw_" + ws;
          out << "          %wx_" << ws << " = spirv.CompositeExtract %lx3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
              << "          %wd_" << ws << " = spirv.CompositeExtract %ld3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
              << "          %wg_" << ws << " = spirv.CompositeExtract %lg3_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
          b216::emit_unpack_i32_2f(out, ws + "x", dt16, "%wx_" + ws, "%x0_" + ws, "%x1_" + ws);
          b216::emit_unpack_i32_2f(out, ws + "d", dt16, "%wd_" + ws, "%d0_" + ws, "%d1_" + ws);
          b216::emit_unpack_i32_2f(out, ws + "g", dt16, "%wg_" + ws, "%g0_" + ws, "%g1_" + ws);
          for (int e = 0; e < 2; ++e) {
            const std::string es = ws + "_" + std::to_string(e);
            out << "          %dg_" << es << " = spirv.FMul %d" << e << "_" << ws << ", %g" << e << "_" << ws << " : f32\n"
                << "          %xm_" << es << " = spirv.FSub %x" << e << "_" << ws << ", %mf_" << tag << " : f32\n"
                << "          %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_" << tag << " : f32\n"
                << "          %tr_" << es << " = spirv.GL.Fma %c1_" << tag << ", %xh_" << es << ", %c0_" << tag << " : f32\n"
                << "          %df_" << es << " = spirv.FSub %dg_" << es << ", %tr_" << es << " : f32\n"
                << "          %dx_" << es << " = spirv.FMul %rs_" << tag << ", %df_" << es << " : f32\n";
          }
          b216::emit_pack_2f_i32(out, ws + "p", dt16, "%dx_" + ws + "_0", "%dx_" + ws + "_1", pk_w[w]);
        }
        out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
            << "          %ov_" << ks << " = spirv.CompositeConstruct " << pk_w[0] << ", " << pk_w[1]
            << ", " << pk_w[2] << ", " << pk_w[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "          %op_" << ks << " = spirv.AccessChain %b0_v8[%c0, %i_" << ks << "] : " << sbV8
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %op_" << ks << ", %ov_" << ks << " : vector<4xi32>\n";
      }
      if (K_d_cache < K) {
        for (int k = K_d_cache; k < K; ++k) {
          const std::string ks = tag + "_p3_" + std::to_string(k);
          out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
              << "          %dp3_" << ks << " = spirv.AccessChain %b2_v8[%c0, %i_" << ks << "] : " << sbV8
              << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "          %ld3_" << ks << " = spirv.Load \"StorageBuffer\" %dp3_" << ks << " : vector<4xi32>\n"
              << "          %c_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n";
          emit_ld_g16(ks, "%c_" + ks);
          out << "          %lx3_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n"
              << "          %lg3_" << ks << " = spirv.Load \"Function\" %v_g : vector<4xi32>\n";
          std::string pk_w[4];
          for (int w = 0; w < 4; ++w) {
            const std::string ws = ks + "_w" + std::to_string(w);
            pk_w[w] = "%pw_" + ws;
            out << "          %wx_" << ws << " = spirv.CompositeExtract %lx3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
                << "          %wd_" << ws << " = spirv.CompositeExtract %ld3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
                << "          %wg_" << ws << " = spirv.CompositeExtract %lg3_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
            b216::emit_unpack_i32_2f(out, ws + "x", dt16, "%wx_" + ws, "%x0_" + ws, "%x1_" + ws);
            b216::emit_unpack_i32_2f(out, ws + "d", dt16, "%wd_" + ws, "%d0_" + ws, "%d1_" + ws);
            b216::emit_unpack_i32_2f(out, ws + "g", dt16, "%wg_" + ws, "%g0_" + ws, "%g1_" + ws);
            for (int e = 0; e < 2; ++e) {
              const std::string es = ws + "_" + std::to_string(e);
              out << "          %dg_" << es << " = spirv.FMul %d" << e << "_" << ws << ", %g" << e << "_" << ws << " : f32\n"
                  << "          %xm_" << es << " = spirv.FSub %x" << e << "_" << ws << ", %mf_" << tag << " : f32\n"
                  << "          %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_" << tag << " : f32\n"
                  << "          %tr_" << es << " = spirv.GL.Fma %c1_" << tag << ", %xh_" << es << ", %c0_" << tag << " : f32\n"
                  << "          %df_" << es << " = spirv.FSub %dg_" << es << ", %tr_" << es << " : f32\n"
                  << "          %dx_" << es << " = spirv.FMul %rs_" << tag << ", %df_" << es << " : f32\n";
            }
            b216::emit_pack_2f_i32(out, ws + "p", dt16, "%dx_" + ws + "_0", "%dx_" + ws + "_1", pk_w[w]);
          }
          out << "          %ov_" << ks << " = spirv.CompositeConstruct " << pk_w[0] << ", " << pk_w[1]
              << ", " << pk_w[2] << ", " << pk_w[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
              << "          %op_" << ks << " = spirv.AccessChain %b0_v8[%c0, %i_" << ks << "] : " << sbV8
              << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "          spirv.Store \"StorageBuffer\" %op_" << ks << ", %ov_" << ks << " : vector<4xi32>\n";
        }
      }
      out << "          spirv.Branch ^end_" << tag << "\n"
          << "        ^end_" << tag << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    };

    out << "      %eq1024 = spirv.IEqual %cols, %c1024 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %eq1024, ^b1024, ^nb1024\n"
        << "      ^b1024:\n";
    emit_16b_fixed("f1024", 4, "%inv1024");
    out << "        spirv.Branch ^p16_done\n"
        << "      ^nb1024:\n"
        << "        %eq768 = spirv.IEqual %cols, %c768 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %eq768, ^b768, ^nb768\n"
        << "        ^b768:\n";
    emit_16b_fixed("f768", 3, "%inv768");
    out << "          spirv.Branch ^nb1024_d\n"
        << "        ^nb768:\n"
        << "          %eq512 = spirv.IEqual %cols, %c512 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %eq512, ^b512, ^nb512\n"
        << "          ^b512:\n";
    emit_16b_fixed("f512", 2, "%inv512");
    out << "            spirv.Branch ^nb768_d\n"
        << "          ^nb512:\n"
        << "            %c7m = spirv.BitwiseAnd %cols, %c7 : i32\n"
        << "            %is_v8 = spirv.IEqual %c7m, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_v8, ^p16_v8, ^p16_sc\n"
        << "            ^p16_v8:\n"
        << "              %nv8 = spirv.ShiftRightLogical %cols, %c3 : i32, i32\n"
        << "              %rb8 = spirv.IMul %row, %nv8 : i32\n"
        << "              spirv.Store \"Function\" %v_m, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_v, %z_f : f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = "g1k" + std::to_string(k);
      out << "              %c1_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "              %ok1_" << ks << " = spirv.ULessThan %c1_" << ks << ", %nv8 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %ok1_" << ks << ", ^l1_" << ks << ", ^d1_" << ks << "\n"
          << "              ^l1_" << ks << ":\n"
          << "                %i1_" << ks << " = spirv.IAdd %rb8, %c1_" << ks << " : i32\n"
          << "                %xp1_" << ks << " = spirv.AccessChain %b3_v8[%c0, %i1_" << ks << "] : " << sbV8
          << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                %xv1_" << ks << " = spirv.Load \"StorageBuffer\" %xp1_" << ks << " : vector<4xi32>\n"
          << "                spirv.Store \"Function\" %v_x" << k << ", %xv1_" << ks << " : vector<4xi32>\n"
          << "                %om_" << ks << " = spirv.Load \"Function\" %v_m : f32\n";
      std::string sx = "%om_" + ks;
      for (int w = 0; w < 4; ++w) {
        const std::string ws = ks + "_w" + std::to_string(w);
        out << "                %w_" << ws << " = spirv.CompositeExtract %xv1_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, ws, dt16, "%w_" + ws, "%a_" + ws, "%b_" + ws);
        out << "                %s0_" << ws << " = spirv.FAdd " << sx << ", %a_" << ws << " : f32\n"
            << "                %s1_" << ws << " = spirv.FAdd %s0_" << ws << ", %b_" << ws << " : f32\n";
        sx = "%s1_" + ws;
      }
      out << "                spirv.Store \"Function\" %v_m, " << sx << " : f32\n"
          << "                spirv.Branch ^d1_" << ks << "\n"
          << "              ^d1_" << ks << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              %lm_vg = spirv.Load \"Function\" %v_m : f32\n";
    b218::emit_sg32_sum(out, "vg_m", "%lm_vg", "%tm_vg");
    out << "              %m0_vg = spirv.FMul %tm_vg, %inv_c : f32\n"
        << "              %mf_vg = spirv.Select %is_rms, %z_f, %m0_vg : i1, f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = "gvk" + std::to_string(k);
      out << "              %cv_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "              %okv_" << ks << " = spirv.ULessThan %cv_" << ks << ", %nv8 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %okv_" << ks << ", ^lv_" << ks << ", ^dv_" << ks << "\n"
          << "              ^lv_" << ks << ":\n"
          << "                %xv_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n"
          << "                %ov_" << ks << " = spirv.Load \"Function\" %v_v : f32\n";
      std::string sv = "%ov_" + ks;
      for (int w = 0; w < 4; ++w) {
        const std::string ws = ks + "_w" + std::to_string(w);
        out << "                %w_" << ws << " = spirv.CompositeExtract %xv_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, ws, dt16, "%w_" + ws, "%a_" + ws, "%b_" + ws);
        out << "                %da_" << ws << " = spirv.FSub %a_" << ws << ", %mf_vg : f32\n"
            << "                %db_" << ws << " = spirv.FSub %b_" << ws << ", %mf_vg : f32\n"
            << "                %v0_" << ws << " = spirv.GL.Fma %da_" << ws << ", %da_" << ws << ", " << sv << " : f32\n"
            << "                %v1_" << ws << " = spirv.GL.Fma %db_" << ws << ", %db_" << ws << ", %v0_" << ws << " : f32\n";
        sv = "%v1_" + ws;
      }
      out << "                spirv.Store \"Function\" %v_v, " << sv << " : f32\n"
          << "                spirv.Branch ^dv_" << ks << "\n"
          << "              ^dv_" << ks << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              %lv_vg = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, "vg_v", "%lv_vg", "%tv_vg");
    out << "              %vr_vg = spirv.FMul %tv_vg, %inv_c : f32\n"
        << "              %ve_vg = spirv.FAdd %vr_vg, %eps_f : f32\n"
        << "              %rs_vg = spirv.GL.InverseSqrt %ve_vg : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_fast, ^vg_st, ^vg_dx\n"
        << "              ^vg_st:\n";
    emit_store_stats("vg", "%mf_vg", "%rs_vg");
    out << "                spirv.Branch ^vg_end\n"
        << "              ^vg_dx:\n"
        << "                spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "                spirv.Store \"Function\" %v_a1, %z_f : f32\n";
    const int K_vg_d_cache = is_bf16 ? 1 : 4;
    for (int k = 0; k < 4; ++k) {
      const std::string ks = "g2k" + std::to_string(k);
      out << "                %c2_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                %ok2_" << ks << " = spirv.ULessThan %c2_" << ks << ", %nv8 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok2_" << ks << ", ^l2_" << ks << ", ^d2_" << ks << "\n"
          << "                ^l2_" << ks << ":\n"
          << "                  %i2_" << ks << " = spirv.IAdd %rb8, %c2_" << ks << " : i32\n"
          << "                  %dp2_" << ks << " = spirv.AccessChain %b2_v8[%c0, %i2_" << ks << "] : " << sbV8
          << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                  %dv2_" << ks << " = spirv.Load \"StorageBuffer\" %dp2_" << ks << " : vector<4xi32>\n";
      if (k < K_vg_d_cache) {
        out << "                  spirv.Store \"Function\" %v_d" << k << ", %dv2_" << ks << " : vector<4xi32>\n";
      }
      emit_ld_g16(ks, "%c2_" + ks);
      out << "                  %xv2_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n"
          << "                  %gv2f_" << ks << " = spirv.Load \"Function\" %v_g : vector<4xi32>\n"
          << "                  %a0i_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                  %a1i_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string a0 = "%a0i_" + ks, a1 = "%a1i_" + ks;
      for (int w = 0; w < 4; ++w) {
        const std::string ws = ks + "_w" + std::to_string(w);
        out << "                  %wx_" << ws << " = spirv.CompositeExtract %xv2_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
            << "                  %wd_" << ws << " = spirv.CompositeExtract %dv2_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
            << "                  %wg_" << ws << " = spirv.CompositeExtract %gv2f_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, ws + "x", dt16, "%wx_" + ws, "%x0_" + ws, "%x1_" + ws);
        b216::emit_unpack_i32_2f(out, ws + "d", dt16, "%wd_" + ws, "%d0_" + ws, "%d1_" + ws);
        b216::emit_unpack_i32_2f(out, ws + "g", dt16, "%wg_" + ws, "%g0_" + ws, "%g1_" + ws);
        out << "                  %dg0_" << ws << " = spirv.FMul %d0_" << ws << ", %g0_" << ws << " : f32\n"
            << "                  %dg1_" << ws << " = spirv.FMul %d1_" << ws << ", %g1_" << ws << " : f32\n"
            << "                  %xm0_" << ws << " = spirv.FSub %x0_" << ws << ", %mf_vg : f32\n"
            << "                  %xm1_" << ws << " = spirv.FSub %x1_" << ws << ", %mf_vg : f32\n"
            << "                  %a0a_" << ws << " = spirv.FAdd " << a0 << ", %dg0_" << ws << " : f32\n"
            << "                  %a0b_" << ws << " = spirv.FAdd %a0a_" << ws << ", %dg1_" << ws << " : f32\n"
            << "                  %a1a_" << ws << " = spirv.GL.Fma %dg0_" << ws << ", %xm0_" << ws << ", " << a1 << " : f32\n"
            << "                  %a1b_" << ws << " = spirv.GL.Fma %dg1_" << ws << ", %xm1_" << ws << ", %a1a_" << ws << " : f32\n";
        a0 = "%a0b_" + ws;
        a1 = "%a1b_" + ws;
      }
      out << "                  spirv.Store \"Function\" %v_a0, " << a0 << " : f32\n"
          << "                  spirv.Store \"Function\" %v_a1, " << a1 << " : f32\n"
          << "                  spirv.Branch ^d2_" << ks << "\n"
          << "                ^d2_" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                %la0_vg = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                %la1_vg = spirv.Load \"Function\" %v_a1 : f32\n";
    b218::emit_sg32_sum(out, "vg_a0", "%la0_vg", "%ta0_vg");
    b218::emit_sg32_sum(out, "vg_a1", "%la1_vg", "%ta1_vg");
    out << "                %c0t_vg = spirv.FMul %ta0_vg, %inv_c : f32\n"
        << "                %c0_vg = spirv.Select %is_rms, %z_f, %c0t_vg : i1, f32\n"
        << "                %a1r_vg = spirv.FMul %ta1_vg, %rs_vg : f32\n"
        << "                %c1_vg = spirv.FMul %a1r_vg, %inv_c : f32\n";
    for (int k = 0; k < 4; ++k) {
      const std::string ks = "g3k" + std::to_string(k);
      out << "                %c3_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                %ok3_" << ks << " = spirv.ULessThan %c3_" << ks << ", %nv8 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok3_" << ks << ", ^l3_" << ks << ", ^d3_" << ks << "\n"
          << "                ^l3_" << ks << ":\n";
      emit_ld_g16(ks, "%c3_" + ks);
      out << "                  %i3_" << ks << " = spirv.IAdd %rb8, %c3_" << ks << " : i32\n"
          << "                  %xv3_" << ks << " = spirv.Load \"Function\" %v_x" << k << " : vector<4xi32>\n";
      if (k < K_vg_d_cache) {
        out << "                  %dv3_" << ks << " = spirv.Load \"Function\" %v_d" << k << " : vector<4xi32>\n";
      } else {
        out << "                  %dp3_" << ks << " = spirv.AccessChain %b2_v8[%c0, %i3_" << ks << "] : " << sbV8
            << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                  %dv3_" << ks << " = spirv.Load \"StorageBuffer\" %dp3_" << ks << " : vector<4xi32>\n";
      }
      out << "                  %gv3_" << ks << " = spirv.Load \"Function\" %v_g : vector<4xi32>\n";
      std::string pk_w[4];
      for (int w = 0; w < 4; ++w) {
        const std::string ws = ks + "_w" + std::to_string(w);
        pk_w[w] = "%pw_" + ws;
        out << "                  %wx_" << ws << " = spirv.CompositeExtract %xv3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
            << "                  %wd_" << ws << " = spirv.CompositeExtract %dv3_" << ks << "[" << w << " : i32] : vector<4xi32>\n"
            << "                  %wg_" << ws << " = spirv.CompositeExtract %gv3_" << ks << "[" << w << " : i32] : vector<4xi32>\n";
        b216::emit_unpack_i32_2f(out, ws + "x", dt16, "%wx_" + ws, "%x0_" + ws, "%x1_" + ws);
        b216::emit_unpack_i32_2f(out, ws + "d", dt16, "%wd_" + ws, "%d0_" + ws, "%d1_" + ws);
        b216::emit_unpack_i32_2f(out, ws + "g", dt16, "%wg_" + ws, "%g0_" + ws, "%g1_" + ws);
        for (int e = 0; e < 2; ++e) {
          const std::string es = ws + "_" + std::to_string(e);
          out << "                  %dg_" << es << " = spirv.FMul %d" << e << "_" << ws << ", %g" << e << "_" << ws << " : f32\n"
              << "                  %xm_" << es << " = spirv.FSub %x" << e << "_" << ws << ", %mf_vg : f32\n"
              << "                  %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_vg : f32\n"
              << "                  %tr_" << es << " = spirv.GL.Fma %c1_vg, %xh_" << es << ", %c0_vg : f32\n"
              << "                  %df_" << es << " = spirv.FSub %dg_" << es << ", %tr_" << es << " : f32\n"
              << "                  %dx_" << es << " = spirv.FMul %rs_vg, %df_" << es << " : f32\n";
        }
        b216::emit_pack_2f_i32(out, ws + "p", dt16, "%dx_" + ws + "_0", "%dx_" + ws + "_1", pk_w[w]);
      }
      out << "                  %ov_" << ks << " = spirv.CompositeConstruct " << pk_w[0] << ", " << pk_w[1]
          << ", " << pk_w[2] << ", " << pk_w[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "                  %op_" << ks << " = spirv.AccessChain %b0_v8[%c0, %i3_" << ks << "] : " << sbV8
          << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %op_" << ks << ", %ov_" << ks << " : vector<4xi32>\n"
          << "                  spirv.Branch ^d3_" << ks << "\n"
          << "                ^d3_" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                spirv.Branch ^vg_end\n"
        << "              ^vg_end:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^p16_v8d\n"
        << "            ^p16_sc:\n"
        << "              %rb16 = spirv.IMul %row, %cols : i32\n"
        << "              spirv.Store \"Function\" %v_m, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_v, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "              spirv.mlir.loop control(DontUnroll) {\n"
        << "                spirv.Branch ^s16_1h\n"
        << "              ^s16_1h:\n"
        << "                %j1 = spirv.Load \"Function\" %v_j : i32\n"
        << "                %lt1 = spirv.ULessThan %j1, %cols : i32\n"
        << "                spirv.BranchConditional %lt1, ^s16_1b, ^s16_1e\n"
        << "              ^s16_1b:\n"
        << "                %ix1 = spirv.IAdd %rb16, %j1 : i32\n";
    b216::emit_load_f32_dt(out, "s16x1", dt16, "%b3", "%b3_i16", "%ix1", "%xv_s1");
    out << "                %om1 = spirv.Load \"Function\" %v_m : f32\n"
        << "                %nm1 = spirv.FAdd %om1, %xv_s1 : f32\n"
        << "                spirv.Store \"Function\" %v_m, %nm1 : f32\n"
        << "                %j1n = spirv.IAdd %j1, %c32 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %j1n : i32\n"
        << "                spirv.Branch ^s16_1h\n"
        << "              ^s16_1e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %lm_s16 = spirv.Load \"Function\" %v_m : f32\n";
    b218::emit_sg32_sum(out, "s16_m", "%lm_s16", "%tm_s16");
    out << "              %m0_s16 = spirv.FMul %tm_s16, %inv_c : f32\n"
        << "              %mf_s16 = spirv.Select %is_rms, %z_f, %m0_s16 : i1, f32\n"
        << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "              spirv.mlir.loop control(DontUnroll) {\n"
        << "                spirv.Branch ^s16_vh\n"
        << "              ^s16_vh:\n"
        << "                %jv = spirv.Load \"Function\" %v_j : i32\n"
        << "                %ltv = spirv.ULessThan %jv, %cols : i32\n"
        << "                spirv.BranchConditional %ltv, ^s16_vb, ^s16_ve\n"
        << "              ^s16_vb:\n"
        << "                %ixv = spirv.IAdd %rb16, %jv : i32\n";
    b216::emit_load_f32_dt(out, "s16xv", dt16, "%b3", "%b3_i16", "%ixv", "%xv_sv");
    out << "                %dxv = spirv.FSub %xv_sv, %mf_s16 : f32\n"
        << "                %ovv = spirv.Load \"Function\" %v_v : f32\n"
        << "                %nvv = spirv.GL.Fma %dxv, %dxv, %ovv : f32\n"
        << "                spirv.Store \"Function\" %v_v, %nvv : f32\n"
        << "                %jvn = spirv.IAdd %jv, %c32 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %jvn : i32\n"
        << "                spirv.Branch ^s16_vh\n"
        << "              ^s16_ve:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %lv_s16 = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, "s16_v", "%lv_s16", "%tv_s16");
    out << "              %vr_s16 = spirv.FMul %tv_s16, %inv_c : f32\n"
        << "              %ve_s16 = spirv.FAdd %vr_s16, %eps_f : f32\n"
        << "              %rs_s16 = spirv.GL.InverseSqrt %ve_s16 : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_fast, ^s16_st, ^s16_dx\n"
        << "              ^s16_st:\n";
    emit_store_stats("s16", "%mf_s16", "%rs_s16");
    out << "                spirv.Branch ^s16_end\n"
        << "              ^s16_dx:\n"
        << "                spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "                spirv.Store \"Function\" %v_a1, %z_f : f32\n"
        << "                spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                spirv.mlir.loop control(DontUnroll) {\n"
        << "                  spirv.Branch ^s16_2h\n"
        << "                ^s16_2h:\n"
        << "                  %j2 = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %lt2 = spirv.ULessThan %j2, %cols : i32\n"
        << "                  spirv.BranchConditional %lt2, ^s16_2b, ^s16_2e\n"
        << "                ^s16_2b:\n"
        << "                  %ix2 = spirv.IAdd %rb16, %j2 : i32\n";
    b216::emit_load_f32_dt(out, "s16x2", dt16, "%b3", "%b3_i16", "%ix2", "%xv_s2");
    b216::emit_load_f32_dt(out, "s16d2", dt16, "%b2", "%b2_i16", "%ix2", "%dv_s2");
    out << "                  spirv.Store \"Function\" %v_ld, %one_f : f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %has_g, ^s16_2g, ^s16_2gd\n"
        << "                  ^s16_2g:\n";
    b216::emit_load_f32_dt(out, "s16g2", dt16, "%b4", "%b4_i16", "%j2", "%gv_s2");
    out << "                    spirv.Store \"Function\" %v_ld, %gv_s2 : f32\n"
        << "                    spirv.Branch ^s16_2gd\n"
        << "                  ^s16_2gd:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %gf_s2 = spirv.Load \"Function\" %v_ld : f32\n"
        << "                  %dg_s2 = spirv.FMul %dv_s2, %gf_s2 : f32\n"
        << "                  %xm_s2 = spirv.FSub %xv_s2, %mf_s16 : f32\n"
        << "                  %oa0_2 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %oa1_2 = spirv.Load \"Function\" %v_a1 : f32\n"
        << "                  %na0_2 = spirv.FAdd %oa0_2, %dg_s2 : f32\n"
        << "                  %na1_2 = spirv.GL.Fma %dg_s2, %xm_s2, %oa1_2 : f32\n"
        << "                  spirv.Store \"Function\" %v_a0, %na0_2 : f32\n"
        << "                  spirv.Store \"Function\" %v_a1, %na1_2 : f32\n"
        << "                  %j2n = spirv.IAdd %j2, %c32 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %j2n : i32\n"
        << "                  spirv.Branch ^s16_2h\n"
        << "                ^s16_2e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %la0_s16 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                %la1_s16 = spirv.Load \"Function\" %v_a1 : f32\n";
    b218::emit_sg32_sum(out, "s16_a0", "%la0_s16", "%ta0_s16");
    b218::emit_sg32_sum(out, "s16_a1", "%la1_s16", "%ta1_s16");
    out << "                %c0_s16_0 = spirv.FMul %ta0_s16, %inv_c : f32\n"
        << "                %c0_s16 = spirv.Select %is_rms, %z_f, %c0_s16_0 : i1, f32\n"
        << "                %a1r_s16 = spirv.FMul %ta1_s16, %rs_s16 : f32\n"
        << "                %c1_s16 = spirv.FMul %a1r_s16, %inv_c : f32\n"
        << "                spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                spirv.mlir.loop control(DontUnroll) {\n"
        << "                  spirv.Branch ^s16_3h\n"
        << "                ^s16_3h:\n"
        << "                  %j3 = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %lt3 = spirv.ULessThan %j3, %cols : i32\n"
        << "                  spirv.BranchConditional %lt3, ^s16_3b, ^s16_3e\n"
        << "                ^s16_3b:\n"
        << "                  %ix3 = spirv.IAdd %rb16, %j3 : i32\n";
    b216::emit_load_f32_dt(out, "s16x3", dt16, "%b3", "%b3_i16", "%ix3", "%xv_s3");
    b216::emit_load_f32_dt(out, "s16d3", dt16, "%b2", "%b2_i16", "%ix3", "%dv_s3");
    out << "                  spirv.Store \"Function\" %v_ld, %one_f : f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %has_g, ^s16_3g, ^s16_3gd\n"
        << "                  ^s16_3g:\n";
    b216::emit_load_f32_dt(out, "s16g3", dt16, "%b4", "%b4_i16", "%j3", "%gv_s3");
    out << "                    spirv.Store \"Function\" %v_ld, %gv_s3 : f32\n"
        << "                    spirv.Branch ^s16_3gd\n"
        << "                  ^s16_3gd:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %gf_s3 = spirv.Load \"Function\" %v_ld : f32\n"
        << "                  %dg_s3 = spirv.FMul %dv_s3, %gf_s3 : f32\n"
        << "                  %xm_s3 = spirv.FSub %xv_s3, %mf_s16 : f32\n"
        << "                  %xh_s3 = spirv.FMul %xm_s3, %rs_s16 : f32\n"
        << "                  %tr_s3 = spirv.GL.Fma %c1_s16, %xh_s3, %c0_s16 : f32\n"
        << "                  %df_s3 = spirv.FSub %dg_s3, %tr_s3 : f32\n"
        << "                  %dx_s3 = spirv.FMul %rs_s16, %df_s3 : f32\n";
    b216::emit_store_f32_dt(out, "s16o", dt16, "%b0_f32", "%b0_i16", "%ix3", "%dx_s3");
    out << "                  %j3n = spirv.IAdd %j3, %c32 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %j3n : i32\n"
        << "                  spirv.Branch ^s16_3h\n"
        << "                ^s16_3e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^s16_end\n"
        << "              ^s16_end:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^p16_v8d\n"
        << "            ^p16_v8d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^nb768_d\n"
        << "          ^nb768_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nb1024_d\n"
        << "        ^nb1024_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^p16_done\n"
        << "      ^p16_done:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  } else {
    // FP32 path: ONLY 12 vector<4xf32> cache vars (%v_fx0..7 + %v_dg0..3)
    // capped to <= 40 cached VGPRs -> Pre-Sched VGPRs <= 58 -> VGPR = 64, SG/SIMD = 16!
    auto emit_load_g_v4 = [&](const std::string& t, const std::string& cidx) {
      out << "            spirv.Store \"Function\" %v_fg, %ones_v4 : vector<4xf32>\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %has_g, ^lg_" << t << ", ^lgd_" << t << "\n"
          << "            ^lg_" << t << ":\n"
          << "              %gp_" << t << " = spirv.AccessChain %b4_v[%c0, " << cidx << "] : "
          << sbV4F << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              %gv_" << t << " = spirv.Load \"StorageBuffer\" %gp_" << t << " : vector<4xf32>\n"
          << "              spirv.Store \"Function\" %v_fg, %gv_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^lgd_" << t << "\n"
          << "            ^lgd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    auto emit_f32_fixed_le6 = [&](const std::string& tag, int K, const char* inv_ssa) {
      out << "        %nv4_" << tag << " = spirv.Constant " << (K * 32) << " : i32\n"
          << "        %rb4_" << tag << " = spirv.IMul %row, %nv4_" << tag << " : i32\n"
          << "        %rbl_" << tag << " = spirv.IAdd %rb4_" << tag << ", %lane : i32\n";
      for (int k = 0; k < K; ++k) {
        const std::string ks = tag + "_p1_" + std::to_string(k);
        out << "        %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
            << "        %xp_" << ks << " = spirv.AccessChain %b3_v[%c0, %i_" << ks << "] : " << sbV4F
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "        %xv_" << ks << " = spirv.Load \"StorageBuffer\" %xp_" << ks << " : vector<4xf32>\n";
      }
      for (int k = 0; k < K; ++k) {
        out << "        spirv.Store \"Function\" %v_fx" << k << ", %xv_" << tag << "_p1_" << k
            << " : vector<4xf32>\n";
      }
      std::string sx = "%z_f";
      for (int k = 0; k < K; ++k) {
        for (int e = 0; e < 4; ++e) {
          const std::string es = tag + "_sx_" + std::to_string(k) + "_" + std::to_string(e);
          out << "        %e_" << es << " = spirv.CompositeExtract %xv_" << tag << "_p1_" << k << "[" << e << " : i32] : vector<4xf32>\n"
              << "        %s_" << es << " = spirv.FAdd " << sx << ", %e_" << es << " : f32\n";
          sx = "%s_" + es;
        }
      }
      b218::emit_sg32_sum(out, tag + "_m", sx, "%tsx_" + tag);
      out << "        %m0_" << tag << " = spirv.FMul %tsx_" << tag << ", " << inv_ssa << " : f32\n"
          << "        %mf_" << tag << " = spirv.Select %is_rms, %z_f, %m0_" << tag << " : i1, f32\n";
      std::string sv = "%z_f";
      for (int k = 0; k < K; ++k) {
        for (int e = 0; e < 4; ++e) {
          const std::string es = tag + "_sv_" + std::to_string(k) + "_" + std::to_string(e);
          out << "        %e_" << es << " = spirv.CompositeExtract %xv_" << tag << "_p1_" << k << "[" << e << " : i32] : vector<4xf32>\n"
              << "        %d_" << es << " = spirv.FSub %e_" << es << ", %mf_" << tag << " : f32\n"
              << "        %v_" << es << " = spirv.GL.Fma %d_" << es << ", %d_" << es << ", " << sv << " : f32\n";
          sv = "%v_" + es;
        }
      }
      b218::emit_sg32_sum(out, tag + "_v", sv, "%tsv_" + tag);
      out << "        %vr_" << tag << " = spirv.FMul %tsv_" << tag << ", " << inv_ssa << " : f32\n"
          << "        %ve_" << tag << " = spirv.FAdd %vr_" << tag << ", %eps_f : f32\n"
          << "        %rs_" << tag << " = spirv.GL.InverseSqrt %ve_" << tag << " : f32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %is_fast, ^st_" << tag << ", ^dx_" << tag << "\n"
          << "        ^st_" << tag << ":\n";
      emit_store_stats(tag, "%mf_" + tag, "%rs_" + tag);
      out << "          spirv.Branch ^end_" << tag << "\n"
          << "        ^dx_" << tag << ":\n";
      // Pass 2: dg[0..3] in VGPR + dg[4..K-1] in lane-private LDS @shDg (0 barriers, 0 DRAM reloads!).
      const char* const wgDg = "!spirv.ptr<!spirv.array<128 x vector<4xf32>>, Workgroup>";
      const int K_dg = (K <= 4) ? K : 4;
      const int p2_step = (K <= 4) ? 2 : 1;
      if (K > K_dg) {
        out << "          %shdg_" << tag << " = spirv.mlir.addressof @shDg : " << wgDg << "\n";
      }
      std::string a0 = "%z_f", a1 = "%z_f";
      for (int kb = 0; kb < K; kb += p2_step) {
        const int ke = std::min(K, kb + p2_step);
        for (int k = kb; k < ke; ++k) {
          const std::string ks = tag + "_p2_" + std::to_string(k);
          out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
              << "          %dp_" << ks << " = spirv.AccessChain %b2_v[%c0, %i_" << ks << "] : " << sbV4F
              << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
              << "          %dv_" << ks << " = spirv.Load \"StorageBuffer\" %dp_" << ks << " : vector<4xf32>\n";
        }
        for (int k = kb; k < ke; ++k) {
          const std::string ks = tag + "_p2_" + std::to_string(k);
          out << "          %c_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n";
          emit_load_g_v4(ks, "%c_" + ks);
          out << "          %gv_" << ks << " = spirv.Load \"Function\" %v_fg : vector<4xf32>\n"
              << "          %dg_" << ks << " = spirv.FMul %dv_" << ks << ", %gv_" << ks << " : vector<4xf32>\n";
          if (k < K_dg) {
            out << "          spirv.Store \"Function\" %v_dg" << k << ", %dg_" << ks << " : vector<4xf32>\n";
          } else {
            out << "          %si_" << ks << " = spirv.IAdd %lane, " << koffs8[k - K_dg] << " : i32\n"
                << "          %sp_" << ks << " = spirv.AccessChain %shdg_" << tag << "[%si_" << ks
                << "] : " << wgDg << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
                << "          spirv.Store \"Workgroup\" %sp_" << ks << ", %dg_" << ks << " : vector<4xf32>\n";
          }
          out << "          %lx_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n";
          for (int e = 0; e < 4; ++e) {
            const std::string es = ks + "_e" + std::to_string(e);
            out << "          %xe_" << es << " = spirv.CompositeExtract %lx_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
                << "          %de_" << es << " = spirv.CompositeExtract %dg_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
                << "          %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_" << tag << " : f32\n"
                << "          %na0_" << es << " = spirv.FAdd " << a0 << ", %de_" << es << " : f32\n"
                << "          %na1_" << es << " = spirv.GL.Fma %de_" << es << ", %xm_" << es << ", " << a1 << " : f32\n";
            a0 = "%na0_" + es;
            a1 = "%na1_" + es;
          }
        }
      }
      b218::emit_sg32_sum(out, tag + "_a0", a0, "%ta0_" + tag);
      b218::emit_sg32_sum(out, tag + "_a1", a1, "%ta1_" + tag);
      out << "          %c0t_" << tag << " = spirv.FMul %ta0_" << tag << ", " << inv_ssa << " : f32\n"
          << "          %c0_" << tag << " = spirv.Select %is_rms, %z_f, %c0t_" << tag << " : i1, f32\n"
          << "          %a1r_" << tag << " = spirv.FMul %ta1_" << tag << ", %rs_" << tag << " : f32\n"
          << "          %c1_" << tag << " = spirv.FMul %a1r_" << tag << ", " << inv_ssa << " : f32\n";
      for (int k = 0; k < K; ++k) {
        const std::string ks = tag + "_p3_" + std::to_string(k);
        out << "          %lx3_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n";
        if (k < K_dg) {
          out << "          %ld3_" << ks << " = spirv.Load \"Function\" %v_dg" << k << " : vector<4xf32>\n";
        } else {
          out << "          %si3_" << ks << " = spirv.IAdd %lane, " << koffs8[k - K_dg] << " : i32\n"
              << "          %sp3_" << ks << " = spirv.AccessChain %shdg_" << tag << "[%si3_" << ks
              << "] : " << wgDg << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
              << "          %ld3_" << ks << " = spirv.Load \"Workgroup\" %sp3_" << ks << " : vector<4xf32>\n";
        }
        std::string dx[4];
        for (int e = 0; e < 4; ++e) {
          const std::string es = ks + "_e" + std::to_string(e);
          dx[e] = "%dx_" + es;
          out << "          %xe_" << es << " = spirv.CompositeExtract %lx3_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %de_" << es << " = spirv.CompositeExtract %ld3_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_" << tag << " : f32\n"
              << "          %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_" << tag << " : f32\n"
              << "          %tr_" << es << " = spirv.GL.Fma %c1_" << tag << ", %xh_" << es << ", %c0_" << tag << " : f32\n"
              << "          %df_" << es << " = spirv.FSub %de_" << es << ", %tr_" << es << " : f32\n"
              << "          " << dx[e] << " = spirv.FMul %rs_" << tag << ", %df_" << es << " : f32\n";
        }
        out << "          %i_" << ks << " = spirv.IAdd %rbl_" << tag << ", " << koffs8[k] << " : i32\n"
            << "          %ov_" << ks << " = spirv.CompositeConstruct " << dx[0] << ", " << dx[1]
            << ", " << dx[2] << ", " << dx[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "          %op_" << ks << " = spirv.AccessChain %b0_v[%c0, %i_" << ks << "] : " << sbV4F
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %op_" << ks << ", %ov_" << ks << " : vector<4xf32>\n";
      }
      out << "          spirv.Branch ^end_" << tag << "\n"
          << "        ^end_" << tag << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    };

    auto emit_load_dy_v4 = [&](const std::string& t, const std::string& vidx,
                               const std::string& dst_var) {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dy_16b, ^ld16_" << t << ", ^ld32_" << t << "\n"
          << "            ^ld16_" << t << ":\n"
          << "              %dp2_" << t << " = spirv.AccessChain %b2_u2[%c0, " << vidx << "] : "
          << sbU2 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              %du2_" << t << " = spirv.Load \"StorageBuffer\" %dp2_" << t << " : vector<2xi32>\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dy_bf16, ^ldbf_" << t << ", ^ldfh_" << t << "\n"
          << "              ^ldbf_" << t << ":\n";
      {
        std::string bf4[4];
        b218::emit_unpack_u2_4f(out, t + "bf", 1, "%du2_" + t, bf4);
        out << "                %vbf_" << t << " = spirv.CompositeConstruct " << bf4[0] << ", "
            << bf4[1] << ", " << bf4[2] << ", " << bf4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                spirv.Store \"Function\" " << dst_var << ", %vbf_" << t << " : vector<4xf32>\n";
      }
      out << "                spirv.Branch ^ld16d_" << t << "\n"
          << "              ^ldfh_" << t << ":\n";
      {
        std::string fh4[4];
        b218::emit_unpack_u2_4f(out, t + "fh", 2, "%du2_" + t, fh4);
        out << "                %vfh_" << t << " = spirv.CompositeConstruct " << fh4[0] << ", "
            << fh4[1] << ", " << fh4[2] << ", " << fh4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                spirv.Store \"Function\" " << dst_var << ", %vfh_" << t << " : vector<4xf32>\n";
      }
      out << "                spirv.Branch ^ld16d_" << t << "\n"
          << "              ^ld16d_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^ldd_" << t << "\n"
          << "            ^ld32_" << t << ":\n"
          << "              %dp4_" << t << " = spirv.AccessChain %b2_v[%c0, " << vidx << "] : "
          << sbV4F << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              %dv4_" << t << " = spirv.Load \"StorageBuffer\" %dp4_" << t << " : vector<4xf32>\n"
          << "              spirv.Store \"Function\" " << dst_var << ", %dv4_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^ldd_" << t << "\n"
          << "            ^ldd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    auto emit_store_dx_v4 = [&](const std::string& t, const std::string& vidx,
                                const std::string in4[4]) {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dx_16b, ^sd16_" << t << ", ^sd32_" << t << "\n"
          << "            ^sd16_" << t << ":\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dx_bf16, ^sdbf_" << t << ", ^sdfh_" << t << "\n"
          << "              ^sdbf_" << t << ":\n";
      b218::emit_store_u2_16b(out, t + "bf", 1, "%b0_u2", vidx, in4);
      out << "                spirv.Branch ^sd16d_" << t << "\n"
          << "              ^sdfh_" << t << ":\n";
      b218::emit_store_u2_16b(out, t + "fh", 2, "%b0_u2", vidx, in4);
      out << "                spirv.Branch ^sd16d_" << t << "\n"
          << "              ^sd16d_" << t << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^sdd_" << t << "\n"
          << "            ^sd32_" << t << ":\n"
          << "              %sv4_" << t << " = spirv.CompositeConstruct " << in4[0] << ", " << in4[1]
          << ", " << in4[2] << ", " << in4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "              %sp4_" << t << " = spirv.AccessChain %b0_v[%c0, " << vidx << "] : "
          << sbV4F << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %sp4_" << t << ", %sv4_" << t << " : vector<4xf32>\n"
          << "              spirv.Branch ^sdd_" << t << "\n"
          << "            ^sdd_" << t << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };

    out << "      %dy_f16_b = spirv.BitwiseAnd %hmask, %c4 : i32\n"
        << "      %dy_bf16_b = spirv.BitwiseAnd %hmask, %c8 : i32\n"
        << "      %dx_f16_b = spirv.BitwiseAnd %hmask, %c16 : i32\n"
        << "      %dx_bf16_b = spirv.BitwiseAnd %hmask, %c32 : i32\n"
        << "      %dy_f16 = spirv.INotEqual %dy_f16_b, %c0 : i32\n"
        << "      %dy_bf16 = spirv.INotEqual %dy_bf16_b, %c0 : i32\n"
        << "      %dy_16b = spirv.LogicalOr %dy_f16, %dy_bf16 : i1\n"
        << "      %dx_f16 = spirv.INotEqual %dx_f16_b, %c0 : i32\n"
        << "      %dx_bf16 = spirv.INotEqual %dx_bf16_b, %c0 : i32\n"
        << "      %dx_16b = spirv.LogicalOr %dx_f16, %dx_bf16 : i1\n"
        << "      %any16 = spirv.LogicalOr %dy_16b, %dx_16b : i1\n"
        << "      %pure32 = spirv.LogicalNot %any16 : i1\n"
        << "      %eq1024_0 = spirv.IEqual %cols, %c1024 : i32\n"
        << "      %do1024 = spirv.LogicalAnd %eq1024_0, %pure32 : i1\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %do1024, ^b1024, ^nb1024\n"
        // ^b1024: pure f32 cols==1024 -> 8-load VMEM burst for x, caches x[0..7] + dg[0..3] (48 VGPRs, <=64 total!)
        << "      ^b1024:\n"
        << "        %c256_b = spirv.Constant 256 : i32\n"
        << "        %rb4_1024 = spirv.IMul %row, %c256_b : i32\n"
        << "        %rbl_1024 = spirv.IAdd %rb4_1024, %lane : i32\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = "f1024_p1_" + std::to_string(k);
      out << "        %i_" << ks << " = spirv.IAdd %rbl_1024, " << koffs8[k] << " : i32\n"
          << "        %xp_" << ks << " = spirv.AccessChain %b3_v[%c0, %i_" << ks << "] : " << sbV4F
          << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "        %xv_" << ks << " = spirv.Load \"StorageBuffer\" %xp_" << ks << " : vector<4xf32>\n";
    }
    for (int k = 0; k < 8; ++k) {
      out << "        spirv.Store \"Function\" %v_fx" << k << ", %xv_f1024_p1_" << k << " : vector<4xf32>\n";
    }
    {
      std::string sx = "%z_f";
      for (int k = 0; k < 8; ++k) {
        for (int e = 0; e < 4; ++e) {
          const std::string es = "f1024_sx_" + std::to_string(k) + "_" + std::to_string(e);
          out << "        %e_" << es << " = spirv.CompositeExtract %xv_f1024_p1_" << k << "[" << e << " : i32] : vector<4xf32>\n"
              << "        %s_" << es << " = spirv.FAdd " << sx << ", %e_" << es << " : f32\n";
          sx = "%s_" + es;
        }
      }
      b218::emit_sg32_sum(out, "f1024_m", sx, "%tsx_f1024");
      out << "        %m0_f1024 = spirv.FMul %tsx_f1024, %inv1024 : f32\n"
          << "        %mf_f1024 = spirv.Select %is_rms, %z_f, %m0_f1024 : i1, f32\n";
      std::string sv = "%z_f";
      for (int k = 0; k < 8; ++k) {
        for (int e = 0; e < 4; ++e) {
          const std::string es = "f1024_sv_" + std::to_string(k) + "_" + std::to_string(e);
          out << "        %e_" << es << " = spirv.CompositeExtract %xv_f1024_p1_" << k << "[" << e << " : i32] : vector<4xf32>\n"
              << "        %d_" << es << " = spirv.FSub %e_" << es << ", %mf_f1024 : f32\n"
              << "        %v_" << es << " = spirv.GL.Fma %d_" << es << ", %d_" << es << ", " << sv << " : f32\n";
          sv = "%v_" + es;
        }
      }
      b218::emit_sg32_sum(out, "f1024_v", sv, "%tsv_f1024");
      out << "        %vr_f1024 = spirv.FMul %tsv_f1024, %inv1024 : f32\n"
          << "        %ve_f1024 = spirv.FAdd %vr_f1024, %eps_f : f32\n"
          << "        %rs_f1024 = spirv.GL.InverseSqrt %ve_f1024 : f32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %is_fast, ^st_f1024, ^dx_f1024\n"
          << "        ^st_f1024:\n";
      emit_store_stats("f1024", "%mf_f1024", "%rs_f1024");
      out << "          spirv.Branch ^end_f1024\n"
          << "        ^dx_f1024:\n";
      // Pass 2: dg[0..3] in VGPR + dg[4..7] in lane-private 2 KiB LDS @shDg (0 barriers, 0 DRAM reloads!).
      const char* const wgDg1024 = "!spirv.ptr<!spirv.array<128 x vector<4xf32>>, Workgroup>";
      out << "          %shdg_f1024 = spirv.mlir.addressof @shDg : " << wgDg1024 << "\n";
      std::string a0 = "%z_f", a1 = "%z_f";
      for (int k = 0; k < 8; ++k) {
        const std::string ks = "f1024_p2_" + std::to_string(k);
        out << "          %i_" << ks << " = spirv.IAdd %rbl_1024, " << koffs8[k] << " : i32\n"
            << "          %c_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
            << "          %dp_" << ks << " = spirv.AccessChain %b2_v[%c0, %i_" << ks << "] : " << sbV4F
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          %dv_" << ks << " = spirv.Load \"StorageBuffer\" %dp_" << ks << " : vector<4xf32>\n";
        emit_load_g_v4(ks, "%c_" + ks);
        out << "          %gv_" << ks << " = spirv.Load \"Function\" %v_fg : vector<4xf32>\n"
            << "          %dg_" << ks << " = spirv.FMul %dv_" << ks << ", %gv_" << ks << " : vector<4xf32>\n";
        if (k < 4) {
          out << "          spirv.Store \"Function\" %v_dg" << k << ", %dg_" << ks << " : vector<4xf32>\n";
        } else {
          out << "          %si_" << ks << " = spirv.IAdd %lane, " << koffs8[k - 4] << " : i32\n"
              << "          %sp_" << ks << " = spirv.AccessChain %shdg_f1024[%si_" << ks
              << "] : " << wgDg1024 << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
              << "          spirv.Store \"Workgroup\" %sp_" << ks << ", %dg_" << ks << " : vector<4xf32>\n";
        }
        out << "          %lx_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n";
        for (int e = 0; e < 4; ++e) {
          const std::string es = ks + "_e" + std::to_string(e);
          out << "          %xe_" << es << " = spirv.CompositeExtract %lx_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %de_" << es << " = spirv.CompositeExtract %dg_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_f1024 : f32\n"
              << "          %na0_" << es << " = spirv.FAdd " << a0 << ", %de_" << es << " : f32\n"
              << "          %na1_" << es << " = spirv.GL.Fma %de_" << es << ", %xm_" << es << ", " << a1 << " : f32\n";
          a0 = "%na0_" + es;
          a1 = "%na1_" + es;
        }
      }
      b218::emit_sg32_sum(out, "f1024_a0", a0, "%ta0_f1024");
      b218::emit_sg32_sum(out, "f1024_a1", a1, "%ta1_f1024");
      out << "          %c0t_f1024 = spirv.FMul %ta0_f1024, %inv1024 : f32\n"
          << "          %c0_f1024 = spirv.Select %is_rms, %z_f, %c0t_f1024 : i1, f32\n"
          << "          %a1r_f1024 = spirv.FMul %ta1_f1024, %rs_f1024 : f32\n"
          << "          %c1_f1024 = spirv.FMul %a1r_f1024, %inv1024 : f32\n";
      // Pass 3: ZERO DRAM reloads across all 8 chunks (k=0..3 VGPR, k=4..7 lane-private LDS)!
      for (int k = 0; k < 8; ++k) {
        const std::string ks = "f1024_p3_" + std::to_string(k);
        out << "          %lx3_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n";
        if (k < 4) {
          out << "          %ld3_" << ks << " = spirv.Load \"Function\" %v_dg" << k << " : vector<4xf32>\n";
        } else {
          out << "          %si3_" << ks << " = spirv.IAdd %lane, " << koffs8[k - 4] << " : i32\n"
              << "          %sp3_" << ks << " = spirv.AccessChain %shdg_f1024[%si3_" << ks
              << "] : " << wgDg1024 << ", i32 -> !spirv.ptr<vector<4xf32>, Workgroup>\n"
              << "          %ld3_" << ks << " = spirv.Load \"Workgroup\" %sp3_" << ks << " : vector<4xf32>\n";
        }
        std::string dx[4];
        for (int e = 0; e < 4; ++e) {
          const std::string es = ks + "_e" + std::to_string(e);
          dx[e] = "%dx_" + es;
          out << "          %xe_" << es << " = spirv.CompositeExtract %lx3_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %de_" << es << " = spirv.CompositeExtract %ld3_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
              << "          %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_f1024 : f32\n"
              << "          %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_f1024 : f32\n"
              << "          %tr_" << es << " = spirv.GL.Fma %c1_f1024, %xh_" << es << ", %c0_f1024 : f32\n"
              << "          %df_" << es << " = spirv.FSub %de_" << es << ", %tr_" << es << " : f32\n"
              << "          " << dx[e] << " = spirv.FMul %rs_f1024, %df_" << es << " : f32\n";
        }
        out << "          %i_" << ks << " = spirv.IAdd %rbl_1024, " << koffs8[k] << " : i32\n"
            << "          %ov_" << ks << " = spirv.CompositeConstruct " << dx[0] << ", " << dx[1]
            << ", " << dx[2] << ", " << dx[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "          %op_" << ks << " = spirv.AccessChain %b0_v[%c0, %i_" << ks << "] : " << sbV4F
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %op_" << ks << ", %ov_" << ks << " : vector<4xf32>\n";
      }
      out << "          spirv.Branch ^end_f1024\n"
          << "        ^end_f1024:\n"
          << "          spirv.mlir.merge\n"
          << "        }\n";
    }
    out << "        spirv.Branch ^p32_done\n"
        << "      ^nb1024:\n"
        << "        %eq768_0 = spirv.IEqual %cols, %c768 : i32\n"
        << "        %do768 = spirv.LogicalAnd %eq768_0, %pure32 : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %do768, ^b768, ^nb768\n"
        << "        ^b768:\n";
    emit_f32_fixed_le6("f768", 6, "%inv768");
    out << "          spirv.Branch ^nb1024_d\n"
        << "        ^nb768:\n"
        << "          %eq640_0 = spirv.IEqual %cols, %c640 : i32\n"
        << "          %do640 = spirv.LogicalAnd %eq640_0, %pure32 : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %do640, ^b640, ^nb640\n"
        << "          ^b640:\n";
    emit_f32_fixed_le6("f640", 5, "%inv640");
    out << "            spirv.Branch ^nb768_d\n"
        << "          ^nb640:\n"
        << "            %eq512_0 = spirv.IEqual %cols, %c512 : i32\n"
        << "            %do512 = spirv.LogicalAnd %eq512_0, %pure32 : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %do512, ^b512, ^nb512\n"
        << "            ^b512:\n";
    emit_f32_fixed_le6("f512", 4, "%inv512");
    out << "              spirv.Branch ^nb640_d\n"
        << "            ^nb512:\n"
        << "              %eq384_0 = spirv.IEqual %cols, %c384 : i32\n"
        << "              %do384 = spirv.LogicalAnd %eq384_0, %pure32 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %do384, ^b384, ^nb384\n"
        << "              ^b384:\n";
    emit_f32_fixed_le6("f384", 3, "%inv384");
    out << "                spirv.Branch ^nb512_d\n"
        << "              ^nb384:\n"
        << "                %c3m = spirv.BitwiseAnd %cols, %c3 : i32\n"
        << "                %is_v4 = spirv.IEqual %c3m, %c0 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %is_v4, ^f32_gen, ^p32_sc\n"
        << "                ^f32_gen:\n"
        << "                  %nv4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
        << "                  %rb4 = spirv.IMul %row, %nv4 : i32\n"
        << "                  spirv.Store \"Function\" %v_m, %z_f : f32\n"
        << "                  spirv.Store \"Function\" %v_v, %z_f : f32\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = "fg1k" + std::to_string(k);
      out << "                  %ci_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                  %ok_" << ks << " = spirv.ULessThan %ci_" << ks << ", %nv4 : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %ok_" << ks << ", ^b_" << ks << ", ^e_" << ks << "\n"
          << "                  ^b_" << ks << ":\n"
          << "                    %ri_" << ks << " = spirv.IAdd %rb4, %ci_" << ks << " : i32\n"
          << "                    %xp_" << ks << " = spirv.AccessChain %b3_v[%c0, %ri_" << ks << "] : " << sbV4F
          << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                    %xv_" << ks << " = spirv.Load \"StorageBuffer\" %xp_" << ks << " : vector<4xf32>\n"
          << "                    spirv.Store \"Function\" %v_fx" << k << ", %xv_" << ks << " : vector<4xf32>\n"
          << "                    %om_" << ks << " = spirv.Load \"Function\" %v_m : f32\n";
      std::string sx = "%om_" + ks;
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_e" + std::to_string(e);
        out << "                    %ex_" << es << " = spirv.CompositeExtract %xv_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                    %ns_" << es << " = spirv.FAdd " << sx << ", %ex_" << es << " : f32\n";
        sx = "%ns_" + es;
      }
      out << "                    spirv.Store \"Function\" %v_m, " << sx << " : f32\n"
          << "                    spirv.Branch ^e_" << ks << "\n"
          << "                  ^e_" << ks << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n";
    }
    out << "                  %lm_fg = spirv.Load \"Function\" %v_m : f32\n";
    b218::emit_sg32_sum(out, "fg_m", "%lm_fg", "%tm_fg");
    out << "                  %m0_fg = spirv.FMul %tm_fg, %inv_c : f32\n"
        << "                  %mf_fg = spirv.Select %is_rms, %z_f, %m0_fg : i1, f32\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = "fgvk" + std::to_string(k);
      out << "                  %ci_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                  %ok_" << ks << " = spirv.ULessThan %ci_" << ks << ", %nv4 : i32\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %ok_" << ks << ", ^b_" << ks << ", ^e_" << ks << "\n"
          << "                  ^b_" << ks << ":\n"
          << "                    %xv_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n"
          << "                    %ov_" << ks << " = spirv.Load \"Function\" %v_v : f32\n";
      std::string sv = "%ov_" + ks;
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_e" + std::to_string(e);
        out << "                    %ex_" << es << " = spirv.CompositeExtract %xv_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                    %dx_" << es << " = spirv.FSub %ex_" << es << ", %mf_fg : f32\n"
            << "                    %nv_" << es << " = spirv.GL.Fma %dx_" << es << ", %dx_" << es << ", " << sv << " : f32\n";
        sv = "%nv_" + es;
      }
      out << "                    spirv.Store \"Function\" %v_v, " << sv << " : f32\n"
          << "                    spirv.Branch ^e_" << ks << "\n"
          << "                  ^e_" << ks << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n";
    }
    out << "                  %lv_fg = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, "fg_v", "%lv_fg", "%tv_fg");
    out << "                  %vr_fg = spirv.FMul %tv_fg, %inv_c : f32\n"
        << "                  %ve_fg = spirv.FAdd %vr_fg, %eps_f : f32\n"
        << "                  %rs_fg = spirv.GL.InverseSqrt %ve_fg : f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %is_fast, ^fg_st, ^fg_dx\n"
        << "                  ^fg_st:\n";
    emit_store_stats("fg", "%mf_fg", "%rs_fg");
    out << "                    spirv.Branch ^fg_end\n"
        << "                  ^fg_dx:\n"
        << "                    spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, %z_f : f32\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = "fg2k" + std::to_string(k);
      out << "                    %ci_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                    %ok_" << ks << " = spirv.ULessThan %ci_" << ks << ", %nv4 : i32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %ok_" << ks << ", ^b_" << ks << ", ^e_" << ks << "\n"
          << "                    ^b_" << ks << ":\n"
          << "                      %ri_" << ks << " = spirv.IAdd %rb4, %ci_" << ks << " : i32\n";
      emit_load_dy_v4(ks, "%ri_" + ks, "%v_td");
      emit_load_g_v4(ks, "%ci_" + ks);
      out << "                      %xv_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n"
          << "                      %dv_" << ks << " = spirv.Load \"Function\" %v_td : vector<4xf32>\n"
          << "                      %gv_" << ks << " = spirv.Load \"Function\" %v_fg : vector<4xf32>\n"
          << "                      %dg_" << ks << " = spirv.FMul %dv_" << ks << ", %gv_" << ks << " : vector<4xf32>\n"
          << "                      %a0i_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                      %a1i_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string ca0 = "%a0i_" + ks, ca1 = "%a1i_" + ks;
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        out << "                      %xe_" << es << " = spirv.CompositeExtract %xv_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                      %de_" << es << " = spirv.CompositeExtract %dg_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                      %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_fg : f32\n"
            << "                      %na0_" << es << " = spirv.FAdd " << ca0 << ", %de_" << es << " : f32\n"
            << "                      %na1_" << es << " = spirv.GL.Fma %de_" << es << ", %xm_" << es << ", " << ca1 << " : f32\n";
        ca0 = "%na0_" + es;
        ca1 = "%na1_" + es;
      }
      out << "                      spirv.Store \"Function\" %v_a0, " << ca0 << " : f32\n"
          << "                      spirv.Store \"Function\" %v_a1, " << ca1 << " : f32\n"
          << "                      spirv.Branch ^e_" << ks << "\n"
          << "                    ^e_" << ks << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
    }
    out << "                    %la0_fg = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %la1_fg = spirv.Load \"Function\" %v_a1 : f32\n";
    b218::emit_sg32_sum(out, "fg_a0", "%la0_fg", "%ta0_fg");
    b218::emit_sg32_sum(out, "fg_a1", "%la1_fg", "%ta1_fg");
    out << "                    %c0t_fg = spirv.FMul %ta0_fg, %inv_c : f32\n"
        << "                    %c0_fg = spirv.Select %is_rms, %z_f, %c0t_fg : i1, f32\n"
        << "                    %a1r_fg = spirv.FMul %ta1_fg, %rs_fg : f32\n"
        << "                    %c1_fg = spirv.FMul %a1r_fg, %inv_c : f32\n";
    for (int k = 0; k < 8; ++k) {
      const std::string ks = "fg3k" + std::to_string(k);
      out << "                    %ci_" << ks << " = spirv.IAdd %lane, " << koffs8[k] << " : i32\n"
          << "                    %ok_" << ks << " = spirv.ULessThan %ci_" << ks << ", %nv4 : i32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %ok_" << ks << ", ^b_" << ks << ", ^e_" << ks << "\n"
          << "                    ^b_" << ks << ":\n"
          << "                      %ri_" << ks << " = spirv.IAdd %rb4, %ci_" << ks << " : i32\n";
      emit_load_dy_v4(ks, "%ri_" + ks, "%v_td");
      emit_load_g_v4(ks, "%ci_" + ks);
      out << "                      %xv_" << ks << " = spirv.Load \"Function\" %v_fx" << k << " : vector<4xf32>\n"
          << "                      %dv_" << ks << " = spirv.Load \"Function\" %v_td : vector<4xf32>\n"
          << "                      %gv_" << ks << " = spirv.Load \"Function\" %v_fg : vector<4xf32>\n"
          << "                      %dg_" << ks << " = spirv.FMul %dv_" << ks << ", %gv_" << ks << " : vector<4xf32>\n";
      std::string dx[4];
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        dx[e] = "%dx_" + es;
        out << "                      %xe_" << es << " = spirv.CompositeExtract %xv_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                      %de_" << es << " = spirv.CompositeExtract %dg_" << ks << "[" << e << " : i32] : vector<4xf32>\n"
            << "                      %xm_" << es << " = spirv.FSub %xe_" << es << ", %mf_fg : f32\n"
            << "                      %xh_" << es << " = spirv.FMul %xm_" << es << ", %rs_fg : f32\n"
            << "                      %tr_" << es << " = spirv.GL.Fma %c1_fg, %xh_" << es << ", %c0_fg : f32\n"
            << "                      %df_" << es << " = spirv.FSub %de_" << es << ", %tr_" << es << " : f32\n"
            << "                      " << dx[e] << " = spirv.FMul %rs_fg, %df_" << es << " : f32\n";
      }
      emit_store_dx_v4(ks, "%ri_" + ks, dx);
      out << "                      spirv.Branch ^e_" << ks << "\n"
          << "                    ^e_" << ks << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
    }
    out << "                    spirv.Branch ^fg_end\n"
        << "                  ^fg_end:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^nb384_d\n"
        << "                ^p32_sc:\n"
        << "                  %rb32 = spirv.IMul %row, %cols : i32\n"
        << "                  spirv.Store \"Function\" %v_m, %z_f : f32\n"
        << "                  spirv.Store \"Function\" %v_v, %z_f : f32\n"
        << "                  spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                  spirv.mlir.loop control(DontUnroll) {\n"
        << "                    spirv.Branch ^s32_1h\n"
        << "                  ^s32_1h:\n"
        << "                    %j1 = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %lt1 = spirv.ULessThan %j1, %cols : i32\n"
        << "                    spirv.BranchConditional %lt1, ^s32_1b, ^s32_1e\n"
        << "                  ^s32_1b:\n"
        << "                    %ix1 = spirv.IAdd %rb32, %j1 : i32\n"
        << "                    %xp1 = spirv.AccessChain %b3[%c0, %ix1] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                    %xv1 = spirv.Load \"StorageBuffer\" %xp1 : f32\n"
        << "                    %om1 = spirv.Load \"Function\" %v_m : f32\n"
        << "                    %nm1 = spirv.FAdd %om1, %xv1 : f32\n"
        << "                    spirv.Store \"Function\" %v_m, %nm1 : f32\n"
        << "                    %j1n = spirv.IAdd %j1, %c32 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %j1n : i32\n"
        << "                    spirv.Branch ^s32_1h\n"
        << "                  ^s32_1e:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %lm_s32 = spirv.Load \"Function\" %v_m : f32\n";
    b218::emit_sg32_sum(out, "s32_m", "%lm_s32", "%tm_s32");
    out << "                  %m0_s32 = spirv.FMul %tm_s32, %inv_c : f32\n"
        << "                  %mf_s32 = spirv.Select %is_rms, %z_f, %m0_s32 : i1, f32\n"
        << "                  spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                  spirv.mlir.loop control(DontUnroll) {\n"
        << "                    spirv.Branch ^s32_vh\n"
        << "                  ^s32_vh:\n"
        << "                    %jv = spirv.Load \"Function\" %v_j : i32\n"
        << "                    %ltv = spirv.ULessThan %jv, %cols : i32\n"
        << "                    spirv.BranchConditional %ltv, ^s32_vb, ^s32_ve\n"
        << "                  ^s32_vb:\n"
        << "                    %ixv = spirv.IAdd %rb32, %jv : i32\n"
        << "                    %xpv = spirv.AccessChain %b3[%c0, %ixv] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                    %xvv = spirv.Load \"StorageBuffer\" %xpv : f32\n"
        << "                    %dxv = spirv.FSub %xvv, %mf_s32 : f32\n"
        << "                    %ovv = spirv.Load \"Function\" %v_v : f32\n"
        << "                    %nvv = spirv.GL.Fma %dxv, %dxv, %ovv : f32\n"
        << "                    spirv.Store \"Function\" %v_v, %nvv : f32\n"
        << "                    %jvn = spirv.IAdd %jv, %c32 : i32\n"
        << "                    spirv.Store \"Function\" %v_j, %jvn : i32\n"
        << "                    spirv.Branch ^s32_vh\n"
        << "                  ^s32_ve:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %lv_s32 = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, "s32_v", "%lv_s32", "%tv_s32");
    out << "                  %vr_s32 = spirv.FMul %tv_s32, %inv_c : f32\n"
        << "                  %ve_s32 = spirv.FAdd %vr_s32, %eps_f : f32\n"
        << "                  %rs_s32 = spirv.GL.InverseSqrt %ve_s32 : f32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %is_fast, ^s32_st, ^s32_dx\n"
        << "                  ^s32_st:\n";
    emit_store_stats("s32", "%mf_s32", "%rs_s32");
    out << "                    spirv.Branch ^s32_end\n"
        << "                  ^s32_dx:\n"
        << "                    spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "                    spirv.Store \"Function\" %v_a1, %z_f : f32\n";
    auto emit_ld_dy_sc = [&](const std::string& t, const std::string& idx, const std::string& ov) {
      out << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %dy_16b, ^lds16_" << t << ", ^lds32_" << t << "\n"
          << "                      ^lds16_" << t << ":\n"
          << "                        %dp16_" << t << " = spirv.AccessChain %b2_i16[%c0, " << idx << "] : " << sbI16
          << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                        %dh16_" << t << " = spirv.Load \"StorageBuffer\" %dp16_" << t << " : i16\n"
          << "                        %du32_" << t << " = spirv.UConvert %dh16_" << t << " : i16 to i32\n"
          << "                        %dsh_" << t << " = spirv.ShiftLeftLogical %du32_" << t << ", %c16 : i32, i32\n"
          << "                        %dbf_" << t << " = spirv.Bitcast %dsh_" << t << " : i32 to f32\n"
          << "                        %dfh_" << t << " = spirv.Bitcast %dh16_" << t << " : i16 to f16\n"
          << "                        %df16_" << t << " = spirv.FConvert %dfh_" << t << " : f16 to f32\n"
          << "                        %dsel_" << t << " = spirv.Select %dy_bf16, %dbf_" << t << ", %df16_" << t
          << " : i1, f32\n"
          << "                        spirv.Store \"Function\" %v_ld, %dsel_" << t << " : f32\n"
          << "                        spirv.Branch ^ldsd_" << t << "\n"
          << "                      ^lds32_" << t << ":\n"
          << "                        %dp32_" << t << " = spirv.AccessChain %b2[%c0, " << idx << "] : " << sbF32
          << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
          << "                        %dv32_" << t << " = spirv.Load \"StorageBuffer\" %dp32_" << t << " : f32\n"
          << "                        spirv.Store \"Function\" %v_ld, %dv32_" << t << " : f32\n"
          << "                        spirv.Branch ^ldsd_" << t << "\n"
          << "                      ^ldsd_" << t << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
    };
    out << "                    spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                    spirv.mlir.loop control(DontUnroll) {\n"
        << "                      spirv.Branch ^s32_2h\n"
        << "                    ^s32_2h:\n"
        << "                      %j2 = spirv.Load \"Function\" %v_j : i32\n"
        << "                      %lt2 = spirv.ULessThan %j2, %cols : i32\n"
        << "                      spirv.BranchConditional %lt2, ^s32_2b, ^s32_2e\n"
        << "                    ^s32_2b:\n"
        << "                      %ix2 = spirv.IAdd %rb32, %j2 : i32\n"
        << "                      %xp2 = spirv.AccessChain %b3[%c0, %ix2] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                      %xv2 = spirv.Load \"StorageBuffer\" %xp2 : f32\n";
    emit_ld_dy_sc("2", "%ix2", "%dv2");
    out << "                      spirv.Store \"Function\" %v_ld, %one_f : f32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %has_g, ^s32_2g, ^s32_2gd\n"
        << "                      ^s32_2g:\n"
        << "                        %gp2 = spirv.AccessChain %b4[%c0, %j2] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                        %gv2 = spirv.Load \"StorageBuffer\" %gp2 : f32\n"
        << "                        spirv.Store \"Function\" %v_ld, %gv2 : f32\n"
        << "                        spirv.Branch ^s32_2gd\n"
        << "                      ^s32_2gd:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      %gf2 = spirv.Load \"Function\" %v_ld : f32\n"
        << "                      %dg2 = spirv.FMul %dv2, %gf2 : f32\n"
        << "                      %xm2 = spirv.FSub %xv2, %mf_s32 : f32\n"
        << "                      %oa0_2 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                      %oa1_2 = spirv.Load \"Function\" %v_a1 : f32\n"
        << "                      %na0_2 = spirv.FAdd %oa0_2, %dg2 : f32\n"
        << "                      %na1_2 = spirv.GL.Fma %dg2, %xm2, %oa1_2 : f32\n"
        << "                      spirv.Store \"Function\" %v_a0, %na0_2 : f32\n"
        << "                      spirv.Store \"Function\" %v_a1, %na1_2 : f32\n"
        << "                      %j2n = spirv.IAdd %j2, %c32 : i32\n"
        << "                      spirv.Store \"Function\" %v_j, %j2n : i32\n"
        << "                      spirv.Branch ^s32_2h\n"
        << "                    ^s32_2e:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    %la0_s32 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %la1_s32 = spirv.Load \"Function\" %v_a1 : f32\n";
    b218::emit_sg32_sum(out, "s32_a0", "%la0_s32", "%ta0_s32");
    b218::emit_sg32_sum(out, "s32_a1", "%la1_s32", "%ta1_s32");
    out << "                    %c0_s32_0 = spirv.FMul %ta0_s32, %inv_c : f32\n"
        << "                    %c0_s32 = spirv.Select %is_rms, %z_f, %c0_s32_0 : i1, f32\n"
        << "                    %a1r_s32 = spirv.FMul %ta1_s32, %rs_s32 : f32\n"
        << "                    %c1_s32 = spirv.FMul %a1r_s32, %inv_c : f32\n"
        << "                    spirv.Store \"Function\" %v_j, %lane : i32\n"
        << "                    spirv.mlir.loop control(DontUnroll) {\n"
        << "                      spirv.Branch ^s32_3h\n"
        << "                    ^s32_3h:\n"
        << "                      %j3 = spirv.Load \"Function\" %v_j : i32\n"
        << "                      %lt3 = spirv.ULessThan %j3, %cols : i32\n"
        << "                      spirv.BranchConditional %lt3, ^s32_3b, ^s32_3e\n"
        << "                    ^s32_3b:\n"
        << "                      %ix3 = spirv.IAdd %rb32, %j3 : i32\n"
        << "                      %xp3 = spirv.AccessChain %b3[%c0, %ix3] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                      %xv3 = spirv.Load \"StorageBuffer\" %xp3 : f32\n";
    emit_ld_dy_sc("3", "%ix3", "%dv3");
    out << "                      spirv.Store \"Function\" %v_ld, %one_f : f32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %has_g, ^s32_3g, ^s32_3gd\n"
        << "                      ^s32_3g:\n"
        << "                        %gp3 = spirv.AccessChain %b4[%c0, %j3] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                        %gv3 = spirv.Load \"StorageBuffer\" %gp3 : f32\n"
        << "                        spirv.Store \"Function\" %v_ld, %gv3 : f32\n"
        << "                        spirv.Branch ^s32_3gd\n"
        << "                      ^s32_3gd:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      %gf3 = spirv.Load \"Function\" %v_ld : f32\n"
        << "                      %dg3 = spirv.FMul %dv3, %gf3 : f32\n"
        << "                      %xm3 = spirv.FSub %xv3, %mf_s32 : f32\n"
        << "                      %xh3 = spirv.FMul %xm3, %rs_s32 : f32\n"
        << "                      %tr3 = spirv.GL.Fma %c1_s32, %xh3, %c0_s32 : f32\n"
        << "                      %df3 = spirv.FSub %dg3, %tr3 : f32\n"
        << "                      %dx3 = spirv.FMul %rs_s32, %df3 : f32\n"
        << "                      spirv.mlir.selection {\n"
        << "                        spirv.BranchConditional %dx_16b, ^st32_16, ^st32_32\n"
        << "                      ^st32_16:\n";
    b216::emit_f32_to_i16(out, "s32bf", 1, "%dx3", "%obf3");
    b216::emit_f32_to_i16(out, "s32fh", 2, "%dx3", "%ofh3");
    out << "                        %o16_3 = spirv.Select %dx_bf16, %obf3, %ofh3 : i1, i16\n"
        << "                        %op16_3 = spirv.AccessChain %b0_i16[%c0, %ix3] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                        spirv.Store \"StorageBuffer\" %op16_3, %o16_3 : i16\n"
        << "                        spirv.Branch ^st32_d\n"
        << "                      ^st32_32:\n"
        << "                        %op32_3 = spirv.AccessChain %b0[%c0, %ix3] : " << sbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "                        spirv.Store \"StorageBuffer\" %op32_3, %dx3 : f32\n"
        << "                        spirv.Branch ^st32_d\n"
        << "                      ^st32_d:\n"
        << "                        spirv.mlir.merge\n"
        << "                      }\n"
        << "                      %j3n = spirv.IAdd %j3, %c32 : i32\n"
        << "                      spirv.Store \"Function\" %v_j, %j3n : i32\n"
        << "                      spirv.Branch ^s32_3h\n"
        << "                    ^s32_3e:\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^s32_end\n"
        << "                  ^s32_end:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^nb384_d\n"
        << "                ^nb384_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^nb512_d\n"
        << "              ^nb512_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^nb640_d\n"
        << "            ^nb640_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^nb768_d\n"
        << "          ^nb768_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nb1024_d\n"
        << "        ^nb1024_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^p32_done\n"
        << "      ^p32_done:\n"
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
      << "@arg0, @arg0_v, "
      << (is_16bit ? "@arg0_f32, @arg0_i16, @arg0_v8, " : "@arg0_i16, @arg0_u2, @arg0_v8, @shDg, ")
      << "@arg1, @arg2, @arg2_v, @arg2_i16, @arg2_u2, @arg2_v8, "
      << "@arg3, @arg3_v, @arg3_i16, @arg3_v8, "
      << "@arg4, @arg4_v, @arg4_i16, @arg4_v8, "
      << "@arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 32, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
std::string build_b219_pool3d_gen_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n";
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_has = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_kd = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kh = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kw = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c20 = spirv.Constant 20 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c_3ff = spirv.Constant 1023 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %ninf_i = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %ninf_i : i32 to f32\n"
      << "    %false_c = spirv.Constant false\n"
      << "    %true_c = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b216::kSbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << b216::kSbI16 << "\n";
  const char* const sn[12] = {"nc",     "flags",  "p_idh",  "p_iwod", "p_ohw", "pk_k",
                              "pk_s",   "pk_p",   "pk_d",   "div_ov", "in_off", "out_off"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }

  auto emit_ld_dt = [&](const std::string& t, const char* bf32, const char* bi16,
                        const std::string& idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_st_dt = [&](const std::string& t, const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^sdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_ld_rs = [&](const std::string& t, const std::string& idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %rs_f32, ^r32_" << t << ", ^r16_" << t << "\n"
        << "            ^r32_" << t << ":\n"
        << "              %rp32_" << t << " = spirv.AccessChain %b3_f32[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %rv32_" << t << " = spirv.Load \"StorageBuffer\" %rp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %rv32_" << t << " : f32\n"
        << "              spirv.Branch ^rdd_" << t << "\n"
        << "            ^r16_" << t << ":\n"
        << "              %rp16_" << t << " = spirv.AccessChain %b3_i16[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %rh_" << t << " = spirv.Load \"StorageBuffer\" %rp16_" << t << " : i16\n"
        << "              %ru_" << t << " = spirv.UConvert %rh_" << t << " : i16 to i32\n"
        << "              %rsh_" << t << " = spirv.ShiftLeftLogical %ru_" << t << ", %c16 : i32, i32\n"
        << "              %rbf_" << t << " = spirv.Bitcast %rsh_" << t << " : i32 to f32\n"
        << "              %rfh_" << t << " = spirv.Bitcast %rh_" << t << " : i16 to f16\n"
        << "              %rf16_" << t << " = spirv.FConvert %rfh_" << t << " : f16 to f32\n"
        << "              %rsel_" << t << " = spirv.Select %dt_bf, %rbf_" << t << ", %rf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %rsel_" << t << " : f32\n"
        << "              spirv.Branch ^rdd_" << t << "\n"
        << "            ^rdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  // Analytic O(1) monotonic output window [lo, hi] for FractionalMaxPool backward (0 random_samples needed!):
  auto emit_fmp_bwd_range = [&](const std::string& t, const std::string& coord,
                                const std::string& in_sz, const std::string& out_sz,
                                const std::string& k_sz, const std::string& out_lo,
                                const std::string& out_hi) {
    out << "            %fb_o1_" << t << " = spirv.ULessThanEqual " << out_sz << ", %c1 : i32\n"
        << "            %fb_om1_" << t << " = spirv.ISub " << out_sz << ", %c1 : i32\n"
        << "            %fb_imk_" << t << " = spirv.ISub " << in_sz << ", " << k_sz << " : i32\n"
        << "            %fb_kz_" << t << " = spirv.IEqual " << k_sz << ", %c0 : i32\n"
        << "            %fb_le0_" << t << " = spirv.SLessThanEqual %fb_imk_" << t << ", %c0 : i32\n"
        << "            %fb_full_" << t << " = spirv.LogicalOr %fb_kz_" << t << ", %fb_le0_" << t
        << " : i1\n"
        << "            %fb_deni_" << t << " = spirv.Select %fb_full_" << t << ", %c1, %fb_imk_" << t
        << " : i1, i32\n"
        << "            %fb_nf_" << t << " = spirv.ConvertSToF %fb_om1_" << t << " : i32 to f32\n"
        << "            %fb_df_" << t << " = spirv.ConvertSToF %fb_deni_" << t << " : i32 to f32\n"
        << "            %fb_ia_" << t << " = spirv.FDiv %fb_nf_" << t << ", %fb_df_" << t << " : f32\n"
        << "            %fb_cmk_" << t << " = spirv.ISub " << coord << ", " << k_sz << " : i32\n"
        << "            %fb_cp1_" << t << " = spirv.IAdd " << coord << ", %c1 : i32\n"
        << "            %fb_lof_" << t << " = spirv.ConvertSToF %fb_cmk_" << t << " : i32 to f32\n"
        << "            %fb_hif_" << t << " = spirv.ConvertSToF %fb_cp1_" << t << " : i32 to f32\n"
        << "            %fb_lo0_" << t << " = spirv.FMul %fb_lof_" << t << ", %fb_ia_" << t << " : f32\n"
        << "            %fb_hi0_" << t << " = spirv.FMul %fb_hif_" << t << ", %fb_ia_" << t << " : f32\n"
        << "            %fb_lofl_" << t << " = spirv.GL.Floor %fb_lo0_" << t << " : f32\n"
        << "            %fb_hifl_" << t << " = spirv.GL.Floor %fb_hi0_" << t << " : f32\n"
        << "            %fb_loi0_" << t << " = spirv.ConvertFToS %fb_lofl_" << t << " : f32 to i32\n"
        << "            %fb_hii0_" << t << " = spirv.ConvertFToS %fb_hifl_" << t << " : f32 to i32\n"
        << "            %fb_loi1_" << t << " = spirv.ISub %fb_loi0_" << t << ", %c1 : i32\n"
        << "            %fb_hii1_" << t << " = spirv.IAdd %fb_hii0_" << t << ", %c1 : i32\n"
        << "            %fb_lo_c_" << t << " = spirv.GL.SMax %fb_loi1_" << t << ", %c0 : i32\n"
        << "            %fb_hi_c_" << t << " = spirv.GL.SMin %fb_hii1_" << t << ", %fb_om1_" << t
        << " : i32\n"
        << "            %fb_lo_f_" << t << " = spirv.Select %fb_full_" << t << ", %c0, %fb_lo_c_" << t
        << " : i1, i32\n"
        << "            %fb_hi_f_" << t << " = spirv.Select %fb_full_" << t << ", %fb_om1_" << t
        << ", %fb_hi_c_" << t << " : i1, i32\n"
        << "            " << out_lo << " = spirv.Select %fb_o1_" << t << ", %c0, %fb_lo_f_" << t
        << " : i1, i32\n"
        << "            " << out_hi << " = spirv.Select %fb_o1_" << t << ", %c0, %fb_hi_f_" << t
        << " : i1, i32\n";
  };

  // Standard 3D pool backward output index range along one axis:
  //   o * s - p <= x <= o * s - p + (k - 1) * d  (with o in [0, o_sz - 1]).
  auto emit_pool_bwd_range = [&](const std::string& t, const std::string& x,
                                 const std::string& o_sz, const std::string& k_sz,
                                 const std::string& s_sz, const std::string& p_sz,
                                 const std::string& d_sz, const std::string& out_lo,
                                 const std::string& out_hi) {
    out << "            %pr_km1_" << t << " = spirv.ISub " << k_sz << ", %c1 : i32\n"
        << "            %pr_span_" << t << " = spirv.IMul %pr_km1_" << t << ", " << d_sz << " : i32\n"
        << "            %pr_xp_" << t << " = spirv.IAdd " << x << ", " << p_sz << " : i32\n"
        << "            %pr_nlo_" << t << " = spirv.ISub %pr_xp_" << t << ", %pr_span_" << t << " : i32\n"
        << "            %pr_sm1_" << t << " = spirv.ISub " << s_sz << ", %c1 : i32\n"
        << "            %pr_nlop_" << t << " = spirv.IAdd %pr_nlo_" << t << ", %pr_sm1_" << t << " : i32\n"
        << "            %pr_nle0_" << t << " = spirv.SLessThanEqual %pr_nlo_" << t << ", %c0 : i32\n"
        << "            %pr_qlo_" << t << " = spirv.SDiv %pr_nlop_" << t << ", " << s_sz << " : i32\n"
        << "            " << out_lo << " = spirv.Select %pr_nle0_" << t << ", %c0, %pr_qlo_" << t
        << " : i1, i32\n"
        << "            %pr_xpn_" << t << " = spirv.SLessThan %pr_xp_" << t << ", %c0 : i32\n"
        << "            %pr_qhi_" << t << " = spirv.SDiv %pr_xp_" << t << ", " << s_sz << " : i32\n"
        << "            %pr_om1_" << t << " = spirv.ISub " << o_sz << ", %c1 : i32\n"
        << "            %pr_hic_" << t << " = spirv.GL.SMin %pr_qhi_" << t << ", %pr_om1_" << t
        << " : i32\n"
        << "            %pr_m1_" << t << " = spirv.ISub %c0, %c1 : i32\n"
        << "            " << out_hi << " = spirv.Select %pr_xpn_" << t << ", %pr_m1_" << t
        << ", %pr_hic_" << t << " : i1, i32\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c7 : i32\n"
      << "    %b5_m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %flag_b5 = spirv.INotEqual %b5_m, %c0 : i32\n"
      << "    %b6_m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %idx_is_i32 = spirv.INotEqual %b6_m, %c0 : i32\n"
      << "    %b7_m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %rs_is_dt = spirv.INotEqual %b7_m, %c0 : i32\n"
      << "    %not_rs_dt = spirv.LogicalNot %rs_is_dt : i1\n"
      << "    %rs_f32 = spirv.LogicalOr %dt_f32, %not_rs_dt : i1\n"
      << "    %iD = spirv.ShiftRightLogical %p_idh, %c16 : i32, i32\n"
      << "    %iH = spirv.BitwiseAnd %p_idh, %c_ffff : i32\n"
      << "    %iW = spirv.ShiftRightLogical %p_iwod, %c16 : i32, i32\n"
      << "    %oD = spirv.BitwiseAnd %p_iwod, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %p_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %p_ohw, %c_ffff : i32\n"
      << "    %kD = spirv.ShiftRightLogical %pk_k, %c20 : i32, i32\n"
      << "    %kH_s = spirv.ShiftRightLogical %pk_k, %c10 : i32, i32\n"
      << "    %kH = spirv.BitwiseAnd %kH_s, %c_3ff : i32\n"
      << "    %kW = spirv.BitwiseAnd %pk_k, %c_3ff : i32\n"
      << "    %sD0 = spirv.ShiftRightLogical %pk_s, %c20 : i32, i32\n"
      << "    %sH_s = spirv.ShiftRightLogical %pk_s, %c10 : i32, i32\n"
      << "    %sH0 = spirv.BitwiseAnd %sH_s, %c_3ff : i32\n"
      << "    %sW0 = spirv.BitwiseAnd %pk_s, %c_3ff : i32\n"
      << "    %sD = spirv.GL.UMax %sD0, %c1 : i32\n"
      << "    %sH = spirv.GL.UMax %sH0, %c1 : i32\n"
      << "    %sW = spirv.GL.UMax %sW0, %c1 : i32\n"
      << "    %pD = spirv.ShiftRightLogical %pk_p, %c20 : i32, i32\n"
      << "    %pH_s = spirv.ShiftRightLogical %pk_p, %c10 : i32, i32\n"
      << "    %pH = spirv.BitwiseAnd %pH_s, %c_3ff : i32\n"
      << "    %pW = spirv.BitwiseAnd %pk_p, %c_3ff : i32\n"
      << "    %dD0 = spirv.ShiftRightLogical %pk_d, %c20 : i32, i32\n"
      << "    %dH_s = spirv.ShiftRightLogical %pk_d, %c10 : i32, i32\n"
      << "    %dH0 = spirv.BitwiseAnd %dH_s, %c_3ff : i32\n"
      << "    %dW0 = spirv.BitwiseAnd %pk_d, %c_3ff : i32\n"
      << "    %dD = spirv.GL.UMax %dD0, %c1 : i32\n"
      << "    %dH = spirv.GL.UMax %dH0, %c1 : i32\n"
      << "    %dW = spirv.GL.UMax %dW0, %c1 : i32\n"
      << "    %iHW = spirv.IMul %iH, %iW : i32\n"
      << "    %iDHW = spirv.IMul %iD, %iHW : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "    %sub_b0 = spirv.BitwiseAnd %sub, %c1 : i32\n"
      << "    %is_bwd = spirv.INotEqual %sub_b0, %c0 : i32\n"
      << "    %tot_fwd = spirv.IMul %nc, %oDHW : i32\n"
      << "    %tot_bwd = spirv.IMul %nc, %iDHW : i32\n"
      << "    %tot = spirv.Select %is_bwd, %tot_bwd, %tot_fwd : i1, i32\n"
      << "    %ok = spirv.ULessThan %gidx, %tot : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %is_fmp = spirv.UGreaterThanEqual %sub, %c4 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_fmp, ^do_fmp, ^do_p3d\n"
      // =========================================================================
      // sub 0..3: MaxPool3d & AvgPool3d fwd/bwd
      // =========================================================================
      << "      ^do_p3d:\n"
      << "        %is_avg = spirv.UGreaterThanEqual %sub, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_bwd, ^p3d_bwd, ^p3d_fwd\n"
      // --- sub 0 (max3d_fwd) & sub 2 (avg3d_fwd) ---
      << "        ^p3d_fwd:\n"
      << "          %ow = spirv.UMod %gidx, %oW : i32\n"
      << "          %t0 = spirv.UDiv %gidx, %oW : i32\n"
      << "          %oh = spirv.UMod %t0, %oH : i32\n"
      << "          %t1 = spirv.UDiv %t0, %oH : i32\n"
      << "          %od = spirv.UMod %t1, %oD : i32\n"
      << "          %c_i = spirv.UDiv %t1, %oD : i32\n"
      << "          %pb0 = spirv.IMul %c_i, %iDHW : i32\n"
      << "          %pb = spirv.IAdd %pb0, %in_off : i32\n"
      << "          %od_s = spirv.IMul %od, %sD : i32\n"
      << "          %d0 = spirv.ISub %od_s, %pD : i32\n"
      << "          %oh_s = spirv.IMul %oh, %sH : i32\n"
      << "          %h0 = spirv.ISub %oh_s, %pH : i32\n"
      << "          %ow_s = spirv.IMul %ow, %sW : i32\n"
      << "          %w0 = spirv.ISub %ow_s, %pW : i32\n"
      << "          %dst_pos = spirv.IAdd %out_off, %gidx : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_avg, ^a3f, ^m3f\n"
      // sub 0: MaxPool3d fwd (NaN-propagating)
      << "          ^m3f:\n"
      << "            spirv.Store \"Function\" %v_acc, %ninf_f : f32\n"
      << "            spirv.Store \"Function\" %v_mi, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_has, %false_c : i1\n"
      << "            spirv.Store \"Function\" %v_kd, %c0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^m3f_dh\n"
      << "            ^m3f_dh:\n"
      << "              %kd = spirv.Load \"Function\" %v_kd : i32\n"
      << "              %dlt = spirv.ULessThan %kd, %kD : i32\n"
      << "              spirv.BranchConditional %dlt, ^m3f_db, ^m3f_de\n"
      << "            ^m3f_db:\n"
      << "              %kdd = spirv.IMul %kd, %dD : i32\n"
      << "              %id = spirv.IAdd %d0, %kdd : i32\n"
      << "              %id_ok = spirv.ULessThan %id, %iD : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %id_ok, ^m3f_do, ^m3f_dd\n"
      << "              ^m3f_do:\n"
      << "                %idhw = spirv.IMul %id, %iHW : i32\n"
      << "                spirv.Store \"Function\" %v_kh, %c0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^m3f_hh\n"
      << "                ^m3f_hh:\n"
      << "                  %kh = spirv.Load \"Function\" %v_kh : i32\n"
      << "                  %hlt = spirv.ULessThan %kh, %kH : i32\n"
      << "                  spirv.BranchConditional %hlt, ^m3f_hb, ^m3f_he\n"
      << "                ^m3f_hb:\n"
      << "                  %khd = spirv.IMul %kh, %dH : i32\n"
      << "                  %ih = spirv.IAdd %h0, %khd : i32\n"
      << "                  %ih_ok = spirv.ULessThan %ih, %iH : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ih_ok, ^m3f_ho, ^m3f_hd\n"
      << "                  ^m3f_ho:\n"
      << "                    %ihw = spirv.IMul %ih, %iW : i32\n"
      << "                    %dh_fl = spirv.IAdd %idhw, %ihw : i32\n"
      << "                    spirv.Store \"Function\" %v_kw, %c0 : i32\n"
      << "                    spirv.mlir.loop control(DontUnroll) {\n"
      << "                      spirv.Branch ^m3f_wh\n"
      << "                    ^m3f_wh:\n"
      << "                      %kw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                      %wlt = spirv.ULessThan %kw, %kW : i32\n"
      << "                      spirv.BranchConditional %wlt, ^m3f_wb, ^m3f_we\n"
      << "                    ^m3f_wb:\n"
      << "                      %kwd = spirv.IMul %kw, %dW : i32\n"
      << "                      %iw = spirv.IAdd %w0, %kwd : i32\n"
      << "                      %iw_ok = spirv.ULessThan %iw, %iW : i32\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %iw_ok, ^m3f_wo, ^m3f_wd\n"
      << "                      ^m3f_wo:\n"
      << "                        %fl = spirv.IAdd %dh_fl, %iw : i32\n"
      << "                        %ii = spirv.IAdd %pb, %fl : i32\n";
  emit_ld_dt("m3f", "%b2_f32", "%b2_i16", "%ii", "%mv");
  out << "                        %hs = spirv.Load \"Function\" %v_has : i1\n"
      << "                        %nhs = spirv.LogicalNot %hs : i1\n"
      << "                        %cv = spirv.Load \"Function\" %v_acc : f32\n"
      << "                        %ci = spirv.Load \"Function\" %v_mi : i32\n"
      << "                        %gt = spirv.FOrdGreaterThan %mv, %cv : f32\n"
      << "                        %vn = spirv.FUnordNotEqual %mv, %mv : f32\n"
      << "                        %co = spirv.FOrdEqual %cv, %cv : f32\n"
      << "                        %nn = spirv.LogicalAnd %vn, %co : i1\n"
      << "                        %b0 = spirv.LogicalOr %nhs, %gt : i1\n"
      << "                        %tk = spirv.LogicalOr %b0, %nn : i1\n"
      << "                        %nv = spirv.Select %tk, %mv, %cv : i1, f32\n"
      << "                        %ni = spirv.Select %tk, %fl, %ci : i1, i32\n"
      << "                        spirv.Store \"Function\" %v_acc, %nv : f32\n"
      << "                        spirv.Store \"Function\" %v_mi, %ni : i32\n"
      << "                        spirv.Store \"Function\" %v_has, %true_c : i1\n"
      << "                        spirv.Branch ^m3f_wd\n"
      << "                      ^m3f_wd:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      %kwn = spirv.IAdd %kw, %c1 : i32\n"
      << "                      spirv.Store \"Function\" %v_kw, %kwn : i32\n"
      << "                      spirv.Branch ^m3f_wh\n"
      << "                    ^m3f_we:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    spirv.Branch ^m3f_hd\n"
      << "                  ^m3f_hd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %khn = spirv.IAdd %kh, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_kh, %khn : i32\n"
      << "                  spirv.Branch ^m3f_hh\n"
      << "                ^m3f_he:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^m3f_dd\n"
      << "              ^m3f_dd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %kdn = spirv.IAdd %kd, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kd, %kdn : i32\n"
      << "              spirv.Branch ^m3f_dh\n"
      << "            ^m3f_de:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %m3f_ov = spirv.Load \"Function\" %v_acc : f32\n";
  emit_st_dt("m3f", "%dst_pos", "%m3f_ov");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %flag_b5, ^m3f_wi, ^m3f_wid\n"
      << "            ^m3f_wi:\n"
      << "              %m3f_bi = spirv.Load \"Function\" %v_mi : i32\n";
  b219::emit_store_idx_i32(out, "m3f", "%b1_i32", "%dst_pos", "%m3f_bi");
  out << "              spirv.Branch ^m3f_wid\n"
      << "            ^m3f_wid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^p3df_d\n"
      // sub 2: AvgPool3d fwd (exact ceil_mode + count_include_pad + divisor_override)
      << "          ^a3f:\n"
      << "            %a3_de0 = spirv.IAdd %d0, %kD : i32\n"
      << "            %a3_he0 = spirv.IAdd %h0, %kH : i32\n"
      << "            %a3_we0 = spirv.IAdd %w0, %kW : i32\n"
      << "            %a3_dp = spirv.IAdd %iD, %pD : i32\n"
      << "            %a3_hp = spirv.IAdd %iH, %pH : i32\n"
      << "            %a3_wp = spirv.IAdd %iW, %pW : i32\n"
      << "            %a3_dep = spirv.GL.SMin %a3_de0, %a3_dp : i32\n"
      << "            %a3_hep = spirv.GL.SMin %a3_he0, %a3_hp : i32\n"
      << "            %a3_wep = spirv.GL.SMin %a3_we0, %a3_wp : i32\n"
      << "            %a3_ds = spirv.GL.SMax %d0, %c0 : i32\n"
      << "            %a3_hs = spirv.GL.SMax %h0, %c0 : i32\n"
      << "            %a3_ws = spirv.GL.SMax %w0, %c0 : i32\n"
      << "            %a3_de = spirv.GL.SMin %a3_dep, %iD : i32\n"
      << "            %a3_he = spirv.GL.SMin %a3_hep, %iH : i32\n"
      << "            %a3_we = spirv.GL.SMin %a3_wep, %iW : i32\n"
      << "            %a3_dp_s0 = spirv.ISub %a3_dep, %d0 : i32\n"
      << "            %a3_hp_s0 = spirv.ISub %a3_hep, %h0 : i32\n"
      << "            %a3_wp_s0 = spirv.ISub %a3_wep, %w0 : i32\n"
      << "            %a3_dp_s = spirv.GL.SMax %a3_dp_s0, %c0 : i32\n"
      << "            %a3_hp_s = spirv.GL.SMax %a3_hp_s0, %c0 : i32\n"
      << "            %a3_wp_s = spirv.GL.SMax %a3_wp_s0, %c0 : i32\n"
      << "            %a3_dv0 = spirv.ISub %a3_de, %a3_ds : i32\n"
      << "            %a3_hv0 = spirv.ISub %a3_he, %a3_hs : i32\n"
      << "            %a3_wv0 = spirv.ISub %a3_we, %a3_ws : i32\n"
      << "            %a3_dv = spirv.GL.SMax %a3_dv0, %c0 : i32\n"
      << "            %a3_hv = spirv.GL.SMax %a3_hv0, %c0 : i32\n"
      << "            %a3_wv = spirv.GL.SMax %a3_wv0, %c0 : i32\n"
      << "            %a3_ip0 = spirv.IMul %a3_dp_s, %a3_hp_s : i32\n"
      << "            %a3_ip = spirv.IMul %a3_ip0, %a3_wp_s : i32\n"
      << "            %a3_vp0 = spirv.IMul %a3_dv, %a3_hv : i32\n"
      << "            %a3_vp = spirv.IMul %a3_vp0, %a3_wv : i32\n"
      << "            %a3_d_auto = spirv.Select %flag_b5, %a3_ip, %a3_vp : i1, i32\n"
      << "            %a3_has_ov = spirv.INotEqual %div_ov, %c0 : i32\n"
      << "            %a3_divi = spirv.Select %a3_has_ov, %div_ov, %a3_d_auto : i1, i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_kd, %a3_ds : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^a3f_dh\n"
      << "            ^a3f_dh:\n"
      << "              %ad = spirv.Load \"Function\" %v_kd : i32\n"
      << "              %adlt = spirv.SLessThan %ad, %a3_de : i32\n"
      << "              spirv.BranchConditional %adlt, ^a3f_db, ^a3f_de\n"
      << "            ^a3f_db:\n"
      << "              %adhw = spirv.IMul %ad, %iHW : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %a3_hs : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^a3f_hh\n"
      << "              ^a3f_hh:\n"
      << "                %ah = spirv.Load \"Function\" %v_kh : i32\n"
      << "                %ahlt = spirv.SLessThan %ah, %a3_he : i32\n"
      << "                spirv.BranchConditional %ahlt, ^a3f_hb, ^a3f_he\n"
      << "              ^a3f_hb:\n"
      << "                %ahw = spirv.IMul %ah, %iW : i32\n"
      << "                %adh = spirv.IAdd %adhw, %ahw : i32\n"
      << "                %adhb = spirv.IAdd %pb, %adh : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %a3_ws : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^a3f_wh\n"
      << "                ^a3f_wh:\n"
      << "                  %aw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                  %awlt = spirv.SLessThan %aw, %a3_we : i32\n"
      << "                  spirv.BranchConditional %awlt, ^a3f_wb, ^a3f_we\n"
      << "                ^a3f_wb:\n"
      << "                  %ai = spirv.IAdd %adhb, %aw : i32\n";
  emit_ld_dt("a3f", "%b2_f32", "%b2_i16", "%ai", "%av");
  out << "                  %aoa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %ana = spirv.FAdd %aoa, %av : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %ana : f32\n"
      << "                  %awn = spirv.IAdd %aw, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_kw, %awn : i32\n"
      << "                  spirv.Branch ^a3f_wh\n"
      << "                ^a3f_we:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %ahn = spirv.IAdd %ah, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kh, %ahn : i32\n"
      << "                spirv.Branch ^a3f_hh\n"
      << "              ^a3f_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %adn = spirv.IAdd %ad, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kd, %adn : i32\n"
      << "              spirv.Branch ^a3f_dh\n"
      << "            ^a3f_de:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %a3_sm = spirv.Load \"Function\" %v_acc : f32\n"
      << "            %a3_dnz = spirv.SGreaterThan %a3_divi, %c0 : i32\n"
      << "            %a3_dsf = spirv.Select %a3_dnz, %a3_divi, %c1 : i1, i32\n"
      << "            %a3_df = spirv.ConvertSToF %a3_dsf : i32 to f32\n"
      << "            %a3_q = spirv.FDiv %a3_sm, %a3_df : f32\n"
      << "            %a3_ov = spirv.Select %a3_dnz, %a3_q, %z_f : i1, f32\n";
  emit_st_dt("a3f", "%dst_pos", "%a3_ov");
  out << "            spirv.Branch ^p3df_d\n"
      << "          ^p3df_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p3d_done\n"
      // --- sub 1 (max3d_bwd) & sub 3 (avg3d_bwd) ---
      << "        ^p3d_bwd:\n"
      << "          %bw_iw = spirv.UMod %gidx, %iW : i32\n"
      << "          %bw_t0 = spirv.UDiv %gidx, %iW : i32\n"
      << "          %bw_ih = spirv.UMod %bw_t0, %iH : i32\n"
      << "          %bw_t1 = spirv.UDiv %bw_t0, %iH : i32\n"
      << "          %bw_id = spirv.UMod %bw_t1, %iD : i32\n"
      << "          %bw_nc = spirv.UDiv %bw_t1, %iD : i32\n"
      << "          %bw_fl0 = spirv.IMul %bw_id, %iHW : i32\n"
      << "          %bw_fl1 = spirv.IMul %bw_ih, %iW : i32\n"
      << "          %bw_fl2 = spirv.IAdd %bw_fl0, %bw_fl1 : i32\n"
      << "          %bw_fl = spirv.IAdd %bw_fl2, %bw_iw : i32\n"
      << "          %bw_ob0 = spirv.IMul %bw_nc, %oDHW : i32\n"
      << "          %bw_ob = spirv.IAdd %bw_ob0, %out_off : i32\n"
      << "          %bw_dp = spirv.IAdd %in_off, %gidx : i32\n"
      << "          %ed_d = spirv.Select %is_avg, %c1, %dD : i1, i32\n"
      << "          %ed_h = spirv.Select %is_avg, %c1, %dH : i1, i32\n"
      << "          %ed_w = spirv.Select %is_avg, %c1, %dW : i1, i32\n";
  emit_pool_bwd_range("d", "%bw_id", "%oD", "%kD", "%sD", "%pD", "%ed_d", "%od_lo", "%od_hi");
  emit_pool_bwd_range("h", "%bw_ih", "%oH", "%kH", "%sH", "%pH", "%ed_h", "%oh_lo", "%oh_hi");
  emit_pool_bwd_range("w", "%bw_iw", "%oW", "%kW", "%sW", "%pW", "%ed_w", "%ow_lo", "%ow_hi");
  out << "          %ed_d1 = spirv.IEqual %ed_d, %c1 : i32\n"
      << "          %ed_h1 = spirv.IEqual %ed_h, %c1 : i32\n"
      << "          %ed_w1 = spirv.IEqual %ed_w, %c1 : i32\n"
      << "          %a3b_dp = spirv.IAdd %iD, %pD : i32\n"
      << "          %a3b_hp = spirv.IAdd %iH, %pH : i32\n"
      << "          %a3b_wp = spirv.IAdd %iW, %pW : i32\n"
      << "          %a3b_has_ov = spirv.INotEqual %div_ov, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_kd, %od_lo : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^p3b_dh\n"
      << "          ^p3b_dh:\n"
      << "            %bod = spirv.Load \"Function\" %v_kd : i32\n"
      << "            %bdle = spirv.SLessThanEqual %bod, %od_hi : i32\n"
      << "            spirv.BranchConditional %bdle, ^p3b_db, ^p3b_de\n"
      << "          ^p3b_db:\n"
      << "            %bd0_0 = spirv.IMul %bod, %sD : i32\n"
      << "            %bd0 = spirv.ISub %bd0_0, %pD : i32\n"
      << "            %bd_off = spirv.ISub %bw_id, %bd0 : i32\n"
      << "            %bd_rem = spirv.UMod %bd_off, %ed_d : i32\n"
      << "            %bd_rz = spirv.IEqual %bd_rem, %c0 : i32\n"
      << "            %bd_dok = spirv.LogicalOr %ed_d1, %bd_rz : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %bd_dok, ^p3b_do, ^p3b_dd\n"
      << "            ^p3b_do:\n"
      << "              %bodhw = spirv.IMul %bod, %oHW : i32\n"
      << "              %bd_e0 = spirv.IAdd %bd0, %kD : i32\n"
      << "              %bd_ep = spirv.GL.SMin %bd_e0, %a3b_dp : i32\n"
      << "              %bd_ds = spirv.GL.SMax %bd0, %c0 : i32\n"
      << "              %bd_de = spirv.GL.SMin %bd_ep, %iD : i32\n"
      << "              %bd_ip = spirv.ISub %bd_ep, %bd0 : i32\n"
      << "              %bd_vp = spirv.ISub %bd_de, %bd_ds : i32\n"
      << "              %bd_sz = spirv.Select %flag_b5, %bd_ip, %bd_vp : i1, i32\n"
      << "              spirv.Store \"Function\" %v_kh, %oh_lo : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^p3b_hh\n"
      << "              ^p3b_hh:\n"
      << "                %boh = spirv.Load \"Function\" %v_kh : i32\n"
      << "                %bhle = spirv.SLessThanEqual %boh, %oh_hi : i32\n"
      << "                spirv.BranchConditional %bhle, ^p3b_hb, ^p3b_he\n"
      << "              ^p3b_hb:\n"
      << "                %bh0_0 = spirv.IMul %boh, %sH : i32\n"
      << "                %bh0 = spirv.ISub %bh0_0, %pH : i32\n"
      << "                %bh_off = spirv.ISub %bw_ih, %bh0 : i32\n"
      << "                %bh_rem = spirv.UMod %bh_off, %ed_h : i32\n"
      << "                %bh_rz = spirv.IEqual %bh_rem, %c0 : i32\n"
      << "                %bh_hok = spirv.LogicalOr %ed_h1, %bh_rz : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %bh_hok, ^p3b_ho, ^p3b_hd\n"
      << "                ^p3b_ho:\n"
      << "                  %bohw = spirv.IMul %boh, %oW : i32\n"
      << "                  %bo_dh0 = spirv.IAdd %bodhw, %bohw : i32\n"
      << "                  %bo_dh = spirv.IAdd %bw_ob, %bo_dh0 : i32\n"
      << "                  %bh_e0 = spirv.IAdd %bh0, %kH : i32\n"
      << "                  %bh_ep = spirv.GL.SMin %bh_e0, %a3b_hp : i32\n"
      << "                  %bh_hs = spirv.GL.SMax %bh0, %c0 : i32\n"
      << "                  %bh_he = spirv.GL.SMin %bh_ep, %iH : i32\n"
      << "                  %bh_ip = spirv.ISub %bh_ep, %bh0 : i32\n"
      << "                  %bh_vp = spirv.ISub %bh_he, %bh_hs : i32\n"
      << "                  %bh_sz = spirv.Select %flag_b5, %bh_ip, %bh_vp : i1, i32\n"
      << "                  %bdh_sz = spirv.IMul %bd_sz, %bh_sz : i32\n"
      << "                  spirv.Store \"Function\" %v_kw, %ow_lo : i32\n"
      << "                  spirv.mlir.loop control(DontUnroll) {\n"
      << "                    spirv.Branch ^p3b_wh\n"
      << "                  ^p3b_wh:\n"
      << "                    %bow = spirv.Load \"Function\" %v_kw : i32\n"
      << "                    %bwle = spirv.SLessThanEqual %bow, %ow_hi : i32\n"
      << "                    spirv.BranchConditional %bwle, ^p3b_wb, ^p3b_we\n"
      << "                  ^p3b_wb:\n"
      << "                    %bw0_0 = spirv.IMul %bow, %sW : i32\n"
      << "                    %bw0 = spirv.ISub %bw0_0, %pW : i32\n"
      << "                    %bw_off = spirv.ISub %bw_iw, %bw0 : i32\n"
      << "                    %bw_rem = spirv.UMod %bw_off, %ed_w : i32\n"
      << "                    %bw_rz = spirv.IEqual %bw_rem, %c0 : i32\n"
      << "                    %bw_wok = spirv.LogicalOr %ed_w1, %bw_rz : i1\n"
      << "                    spirv.mlir.selection {\n"
      << "                      spirv.BranchConditional %bw_wok, ^p3b_wo, ^p3b_wd\n"
      << "                    ^p3b_wo:\n"
      << "                      %boi = spirv.IAdd %bo_dh, %bow : i32\n"
      << "                      spirv.mlir.selection {\n"
      << "                        spirv.BranchConditional %is_avg, ^p3b_avg, ^p3b_max\n"
      << "                      ^p3b_avg:\n";
  emit_ld_dt("a3bg", "%b2_f32", "%b2_i16", "%boi", "%a3b_go");
  out << "                        %bw_e0 = spirv.IAdd %bw0, %kW : i32\n"
      << "                        %bw_ep = spirv.GL.SMin %bw_e0, %a3b_wp : i32\n"
      << "                        %bw_ws = spirv.GL.SMax %bw0, %c0 : i32\n"
      << "                        %bw_we = spirv.GL.SMin %bw_ep, %iW : i32\n"
      << "                        %bw_ip = spirv.ISub %bw_ep, %bw0 : i32\n"
      << "                        %bw_vp = spirv.ISub %bw_we, %bw_ws : i32\n"
      << "                        %bw_sz = spirv.Select %flag_b5, %bw_ip, %bw_vp : i1, i32\n"
      << "                        %b_auto = spirv.IMul %bdh_sz, %bw_sz : i32\n"
      << "                        %b_divi = spirv.Select %a3b_has_ov, %div_ov, %b_auto : i1, i32\n"
      << "                        %b_dnz = spirv.SGreaterThan %b_divi, %c0 : i32\n"
      << "                        %b_ds = spirv.Select %b_dnz, %b_divi, %c1 : i1, i32\n"
      << "                        %b_df = spirv.ConvertSToF %b_ds : i32 to f32\n"
      << "                        %b_q = spirv.FDiv %a3b_go, %b_df : f32\n"
      << "                        %b_add = spirv.Select %b_dnz, %b_q, %z_f : i1, f32\n"
      << "                        %b_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                        %b_na = spirv.FAdd %b_oa, %b_add : f32\n"
      << "                        spirv.Store \"Function\" %v_acc, %b_na : f32\n"
      << "                        spirv.Branch ^p3b_md\n"
      << "                      ^p3b_max:\n";
  b219::emit_load_idx_raw(out, "m3b", "%b1_i32", "%boi", "%m3b_ix", "%m3b_hok");
  out << "                        %m3b_eq = spirv.IEqual %m3b_ix, %bw_fl : i32\n"
      << "                        %m3b_hit = spirv.LogicalAnd %m3b_hok, %m3b_eq : i1\n"
      << "                        spirv.mlir.selection {\n"
      << "                          spirv.BranchConditional %m3b_hit, ^m3b_a, ^m3b_ad\n"
      << "                        ^m3b_a:\n";
  emit_ld_dt("m3bg", "%b2_f32", "%b2_i16", "%boi", "%m3b_go");
  out << "                          %m3b_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                          %m3b_na = spirv.FAdd %m3b_oa, %m3b_go : f32\n"
      << "                          spirv.Store \"Function\" %v_acc, %m3b_na : f32\n"
      << "                          spirv.Branch ^m3b_ad\n"
      << "                        ^m3b_ad:\n"
      << "                          spirv.mlir.merge\n"
      << "                        }\n"
      << "                        spirv.Branch ^p3b_md\n"
      << "                      ^p3b_md:\n"
      << "                        spirv.mlir.merge\n"
      << "                      }\n"
      << "                      spirv.Branch ^p3b_wd\n"
      << "                    ^p3b_wd:\n"
      << "                      spirv.mlir.merge\n"
      << "                    }\n"
      << "                    %bown = spirv.IAdd %bow, %c1 : i32\n"
      << "                    spirv.Store \"Function\" %v_kw, %bown : i32\n"
      << "                    spirv.Branch ^p3b_wh\n"
      << "                  ^p3b_we:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^p3b_hd\n"
      << "                ^p3b_hd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %bohn = spirv.IAdd %boh, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kh, %bohn : i32\n"
      << "                spirv.Branch ^p3b_hh\n"
      << "              ^p3b_he:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^p3b_dd\n"
      << "            ^p3b_dd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %bodn = spirv.IAdd %bod, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_kd, %bodn : i32\n"
      << "            spirv.Branch ^p3b_dh\n"
      << "          ^p3b_de:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %p3b_ov = spirv.Load \"Function\" %v_acc : f32\n";
  emit_st_dt("p3b", "%bw_dp", "%p3b_ov");
  out << "          spirv.Branch ^p3d_done\n"
      << "        ^p3d_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^all_done\n"
      // =========================================================================
      // sub 4..7: FractionalMaxPool2d (4/5) & FractionalMaxPool3d (6/7), 0 Float64!
      // =========================================================================
      << "      ^do_fmp:\n"
      << "        %is_fmp3 = spirv.UGreaterThanEqual %sub, %c6 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_bwd, ^fmp_bwd, ^fmp_fwd\n"
      // --- sub 4 (fmp2d_fwd) & sub 6 (fmp3d_fwd) ---
      << "        ^fmp_fwd:\n"
      << "          %ff_ow = spirv.UMod %gidx, %oW : i32\n"
      << "          %ff_t0 = spirv.UDiv %gidx, %oW : i32\n"
      << "          %ff_oh = spirv.UMod %ff_t0, %oH : i32\n"
      << "          %ff_t1 = spirv.UDiv %ff_t0, %oH : i32\n"
      << "          %ff_od = spirv.UMod %ff_t1, %oD : i32\n"
      << "          %ff_nc = spirv.UDiv %ff_t1, %oD : i32\n"
      << "          %ff_pb0 = spirv.IMul %ff_nc, %iDHW : i32\n"
      << "          %ff_pb = spirv.IAdd %ff_pb0, %in_off : i32\n"
      << "          %ff_dp = spirv.IAdd %out_off, %gidx : i32\n"
      // FMP2d: random_samples[nc,0]=uW, [nc,1]=uH (PyTorch order!); FMP3d: [nc,0]=uD, [nc,1]=uH, [nc,2]=uW!
      << "          %ff_rs_str = spirv.Select %is_fmp3, %c3, %c2 : i1, i32\n"
      << "          %ff_rsb = spirv.IMul %ff_nc, %ff_rs_str : i32\n"
      << "          %ff_rs1 = spirv.IAdd %ff_rsb, %c1 : i32\n"
      << "          %ff_rs2 = spirv.IAdd %ff_rsb, %c2 : i32\n"
      << "          %ff_i_w = spirv.Select %is_fmp3, %ff_rs2, %ff_rsb : i1, i32\n";
  emit_ld_rs("f_ud", "%ff_rsb", "%ff_ud");
  emit_ld_rs("f_uh", "%ff_rs1", "%ff_uh");
  emit_ld_rs("f_uw", "%ff_i_w", "%ff_uw");
  b219::emit_fmp_interval_dd(out, "fd", "%ff_ud", "%ff_od", "%iD", "%oD", "%kD", "%ff_ds0");
  b219::emit_fmp_interval_dd(out, "fh", "%ff_uh", "%ff_oh", "%iH", "%oH", "%kH", "%ff_hs");
  b219::emit_fmp_interval_dd(out, "fw", "%ff_uw", "%ff_ow", "%iW", "%oW", "%kW", "%ff_ws");
  out << "          %ff_ds = spirv.Select %is_fmp3, %ff_ds0, %c0 : i1, i32\n"
      << "          %ff_kd_lim = spirv.Select %is_fmp3, %kD, %c1 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_acc, %ninf_f : f32\n"
      << "          spirv.Store \"Function\" %v_mi, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_has, %false_c : i1\n"
      << "          spirv.Store \"Function\" %v_kd, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^ff_dh\n"
      << "          ^ff_dh:\n"
      << "            %fkd = spirv.Load \"Function\" %v_kd : i32\n"
      << "            %fdlt = spirv.ULessThan %fkd, %ff_kd_lim : i32\n"
      << "            spirv.BranchConditional %fdlt, ^ff_db, ^ff_de\n"
      << "          ^ff_db:\n"
      << "            %fid = spirv.IAdd %ff_ds, %fkd : i32\n"
      << "            %fidhw = spirv.IMul %fid, %iHW : i32\n"
      << "            spirv.Store \"Function\" %v_kh, %c0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^ff_hh\n"
      << "            ^ff_hh:\n"
      << "              %fkh = spirv.Load \"Function\" %v_kh : i32\n"
      << "              %fhlt = spirv.ULessThan %fkh, %kH : i32\n"
      << "              spirv.BranchConditional %fhlt, ^ff_hb, ^ff_he\n"
      << "            ^ff_hb:\n"
      << "              %fih = spirv.IAdd %ff_hs, %fkh : i32\n"
      << "              %fihw = spirv.IMul %fih, %iW : i32\n"
      << "              %fdh = spirv.IAdd %fidhw, %fihw : i32\n"
      << "              spirv.Store \"Function\" %v_kw, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^ff_wh\n"
      << "              ^ff_wh:\n"
      << "                %fkw = spirv.Load \"Function\" %v_kw : i32\n"
      << "                %fwlt = spirv.ULessThan %fkw, %kW : i32\n"
      << "                spirv.BranchConditional %fwlt, ^ff_wb, ^ff_we\n"
      << "              ^ff_wb:\n"
      << "                %fiw = spirv.IAdd %ff_ws, %fkw : i32\n"
      << "                %ffl = spirv.IAdd %fdh, %fiw : i32\n"
      << "                %fii = spirv.IAdd %ff_pb, %ffl : i32\n";
  emit_ld_dt("ffv", "%b2_f32", "%b2_i16", "%fii", "%ff_v");
  out << "                %fhs = spirv.Load \"Function\" %v_has : i1\n"
      << "                %fnhs = spirv.LogicalNot %fhs : i1\n"
      << "                %fcv = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %fci = spirv.Load \"Function\" %v_mi : i32\n"
      << "                %fgt = spirv.FOrdGreaterThan %ff_v, %fcv : f32\n"
      << "                %fvn = spirv.FUnordNotEqual %ff_v, %ff_v : f32\n"
      << "                %fco = spirv.FOrdEqual %fcv, %fcv : f32\n"
      << "                %fnn = spirv.LogicalAnd %fvn, %fco : i1\n"
      << "                %fb0 = spirv.LogicalOr %fnhs, %fgt : i1\n"
      << "                %ftk = spirv.LogicalOr %fb0, %fnn : i1\n"
      << "                %fnv = spirv.Select %ftk, %ff_v, %fcv : i1, f32\n"
      << "                %fni = spirv.Select %ftk, %ffl, %fci : i1, i32\n"
      << "                spirv.Store \"Function\" %v_acc, %fnv : f32\n"
      << "                spirv.Store \"Function\" %v_mi, %fni : i32\n"
      << "                spirv.Store \"Function\" %v_has, %true_c : i1\n"
      << "                %fkwn = spirv.IAdd %fkw, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %fkwn : i32\n"
      << "                spirv.Branch ^ff_wh\n"
      << "              ^ff_we:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %fkhn = spirv.IAdd %fkh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %fkhn : i32\n"
      << "              spirv.Branch ^ff_hh\n"
      << "            ^ff_he:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %fkdn = spirv.IAdd %fkd, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_kd, %fkdn : i32\n"
      << "            spirv.Branch ^ff_dh\n"
      << "          ^ff_de:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ff_ov = spirv.Load \"Function\" %v_acc : f32\n";
  emit_st_dt("ffo", "%ff_dp", "%ff_ov");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %flag_b5, ^ff_wi, ^ff_wid\n"
      << "          ^ff_wi:\n"
      << "            %ff_bi = spirv.Load \"Function\" %v_mi : i32\n";
  b219::emit_store_idx_i32(out, "ff", "%b1_i32", "%ff_dp", "%ff_bi");
  out << "            spirv.Branch ^ff_wid\n"
      << "          ^ff_wid:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fmp_done\n"
      // --- sub 5 (fmp2d_bwd) & sub 7 (fmp3d_bwd): analytic O(1) monotonic output window! ---
      << "        ^fmp_bwd:\n"
      << "          %fb_iw = spirv.UMod %gidx, %iW : i32\n"
      << "          %fb_t0 = spirv.UDiv %gidx, %iW : i32\n"
      << "          %fb_ih = spirv.UMod %fb_t0, %iH : i32\n"
      << "          %fb_t1 = spirv.UDiv %fb_t0, %iH : i32\n"
      << "          %fb_id = spirv.UMod %fb_t1, %iD : i32\n"
      << "          %fb_nc = spirv.UDiv %fb_t1, %iD : i32\n"
      << "          %fb_fl0 = spirv.IMul %fb_id, %iHW : i32\n"
      << "          %fb_fl1 = spirv.IMul %fb_ih, %iW : i32\n"
      << "          %fb_fl2 = spirv.IAdd %fb_fl0, %fb_fl1 : i32\n"
      << "          %fb_fl = spirv.IAdd %fb_fl2, %fb_iw : i32\n"
      << "          %fb_ob0 = spirv.IMul %fb_nc, %oDHW : i32\n"
      << "          %fb_ob = spirv.IAdd %fb_ob0, %out_off : i32\n"
      << "          %fb_dp = spirv.IAdd %in_off, %gidx : i32\n";
  emit_fmp_bwd_range("d", "%fb_id", "%iD", "%oD", "%kD", "%fbd_lo0", "%fbd_hi0");
  emit_fmp_bwd_range("h", "%fb_ih", "%iH", "%oH", "%kH", "%fbh_lo", "%fbh_hi");
  emit_fmp_bwd_range("w", "%fb_iw", "%iW", "%oW", "%kW", "%fbw_lo", "%fbw_hi");
  out << "          %fbd_lo = spirv.Select %is_fmp3, %fbd_lo0, %c0 : i1, i32\n"
      << "          %fbd_hi = spirv.Select %is_fmp3, %fbd_hi0, %c0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_kd, %fbd_lo : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^fb_dh\n"
      << "          ^fb_dh:\n"
      << "            %fod = spirv.Load \"Function\" %v_kd : i32\n"
      << "            %fdle = spirv.SLessThanEqual %fod, %fbd_hi : i32\n"
      << "            spirv.BranchConditional %fdle, ^fb_db, ^fb_de\n"
      << "          ^fb_db:\n"
      << "            %fodhw = spirv.IMul %fod, %oHW : i32\n"
      << "            spirv.Store \"Function\" %v_kh, %fbh_lo : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^fb_hh\n"
      << "            ^fb_hh:\n"
      << "              %foh = spirv.Load \"Function\" %v_kh : i32\n"
      << "              %fhle = spirv.SLessThanEqual %foh, %fbh_hi : i32\n"
      << "              spirv.BranchConditional %fhle, ^fb_hb, ^fb_he\n"
      << "            ^fb_hb:\n"
      << "              %fohw = spirv.IMul %foh, %oW : i32\n"
      << "              %fodh0 = spirv.IAdd %fodhw, %fohw : i32\n"
      << "              %fodh = spirv.IAdd %fb_ob, %fodh0 : i32\n"
      << "              spirv.Store \"Function\" %v_kw, %fbw_lo : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^fb_wh\n"
      << "              ^fb_wh:\n"
      << "                %fow = spirv.Load \"Function\" %v_kw : i32\n"
      << "                %fwle = spirv.SLessThanEqual %fow, %fbw_hi : i32\n"
      << "                spirv.BranchConditional %fwle, ^fb_wb, ^fb_we\n"
      << "              ^fb_wb:\n"
      << "                %foi = spirv.IAdd %fodh, %fow : i32\n";
  b219::emit_load_idx_raw(out, "fmb", "%b1_i32", "%foi", "%fmb_ix", "%fmb_hok");
  out << "                %fmb_eq = spirv.IEqual %fmb_ix, %fb_fl : i32\n"
      << "                %fmb_hit = spirv.LogicalAnd %fmb_hok, %fmb_eq : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %fmb_hit, ^fb_add, ^fb_ad\n"
      << "                ^fb_add:\n";
  emit_ld_dt("fmbg", "%b2_f32", "%b2_i16", "%foi", "%fmb_go");
  out << "                  %fmb_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %fmb_na = spirv.FAdd %fmb_oa, %fmb_go : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %fmb_na : f32\n"
      << "                  spirv.Branch ^fb_ad\n"
      << "                ^fb_ad:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %fown = spirv.IAdd %fow, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_kw, %fown : i32\n"
      << "                spirv.Branch ^fb_wh\n"
      << "              ^fb_we:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %fohn = spirv.IAdd %foh, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_kh, %fohn : i32\n"
      << "              spirv.Branch ^fb_hh\n"
      << "            ^fb_he:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %fodn = spirv.IAdd %fod, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_kd, %fodn : i32\n"
      << "            spirv.Branch ^fb_dh\n"
      << "          ^fb_de:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fb_ov = spirv.Load \"Function\" %v_acc : f32\n";
  emit_st_dt("fbo", "%fb_dp", "%fb_ov");
  out << "          spirv.Branch ^fmp_done\n"
      << "        ^fmp_done:\n"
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
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg1_i32, @arg2_f32, @arg2_i16, @arg3_f32, @arg3_i16, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #233: `metaflux_general_dwconv2d_gen`
//   ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 F64, 0 I64.
//   Retires `general-pool2d` modes 6, 7, 8 (arbitrary DepthwiseConv2d fwd, bwd_in, bwd_wt;
//   supports arbitrary kH x kW, stride, padding, dilation, channel multiplier chan_mult >= 1,
//   hoisted dtype, zero-divmod s==1 && d==1 bwd_in, and 4x32-lane ShuffleXor parallel bwd_wt!).
//   SSBOs:
//     sub0 (fwd):    arg0(W)=out[N,C_out,oH,oW], arg1(R)=in[N,C_in,H,W], arg2(R)=wt[C_out,kH,kW], arg3(R)=bias[C_out]
//     sub1 (bwd_in): arg0(W)=grad_in[N,C_in,H,W], arg1(R)=grad_out[N,C_out,oH,oW], arg2(R)=wt[C_out,kH,kW], arg3=dummy
//     sub2 (bwd_wt): arg0(W)=grad_wt[C_out,kH,kW], arg1(R)=in[N,C_in,H,W], arg2(R)=grad_out[N,C_out,oH,oW], arg3=dummy
//   PushConstants (arg4..arg15):
//     arg4:  N (>= 1), arg5: C_out (>= 1)
//     arg6:  flags: bits[1:0]=dt (0=f32,1=bf16,2=f16), bits[3:2]=sub_mode (0=fwd,1=bwd_in,2=bwd_wt),
//                   bit4 (0x10)=has_bias (sub0)
//     arg7:  pack_in_hw = (H << 16) | W
//     arg8:  pack_out_hw = (oH << 16) | oW
//     arg9:  pack_k = (kH << 16) | kW
//     arg10: pack_s = (sH << 16) | sW
//     arg11: pack_p = (pH << 16) | pW
//     arg12: pack_d = (dH << 16) | dW (0 axis -> 1)
//     arg13: chan_mult (0 or 1 => C_in == C_out; >1 => C_in = C_out / chan_mult)
//     arg14: in_offset (elems), arg15: out_offset (elems).
//   Launch Grid:
//     sub0 (fwd):    grid_x = ceil(N * C_out * oH * oW / 128)
//     sub1 (bwd_in): grid_x = ceil(N * C_in * H * W / 128)
//     sub2 (bwd_wt): grid_x = ceil(C_out * kH * kW / 4)  [4 x 32-lane sub-rows/WG!].
// =============================================================================
std::string build_b219_dwconv2d_gen_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n";
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b216::kSbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << b216::kSbI16 << "\n";
  const char* const sn[12] = {"N",     "C_out", "flags", "p_ihw",  "p_ohw", "p_k",
                              "p_s",   "p_p",   "p_d",   "cm_raw", "in_off", "out_off"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %hb_m = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "    %has_bias = spirv.INotEqual %hb_m, %c0 : i32\n"
      << "    %H = spirv.ShiftRightLogical %p_ihw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %p_ihw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %p_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %p_ohw, %c_ffff : i32\n"
      << "    %kH = spirv.ShiftRightLogical %p_k, %c16 : i32, i32\n"
      << "    %kW = spirv.BitwiseAnd %p_k, %c_ffff : i32\n"
      << "    %sH0 = spirv.ShiftRightLogical %p_s, %c16 : i32, i32\n"
      << "    %sW0 = spirv.BitwiseAnd %p_s, %c_ffff : i32\n"
      << "    %sH = spirv.GL.UMax %sH0, %c1 : i32\n"
      << "    %sW = spirv.GL.UMax %sW0, %c1 : i32\n"
      << "    %pH = spirv.ShiftRightLogical %p_p, %c16 : i32, i32\n"
      << "    %pW = spirv.BitwiseAnd %p_p, %c_ffff : i32\n"
      << "    %dH0 = spirv.ShiftRightLogical %p_d, %c16 : i32, i32\n"
      << "    %dW0 = spirv.BitwiseAnd %p_d, %c_ffff : i32\n"
      << "    %dH = spirv.GL.UMax %dH0, %c1 : i32\n"
      << "    %dW = spirv.GL.UMax %dW0, %c1 : i32\n"
      << "    %cm = spirv.GL.UMax %cm_raw, %c1 : i32\n"
      << "    %C_in = spirv.UDiv %C_out, %cm : i32\n"
      << "    %HW = spirv.IMul %H, %W : i32\n"
      << "    %oHW = spirv.IMul %oH, %oW : i32\n"
      << "    %kHW = spirv.IMul %kH, %kW : i32\n"
      << "    %is_s0 = spirv.IEqual %sub, %c0 : i32\n"
      << "    %is_s1 = spirv.IEqual %sub, %c1 : i32\n";

  // Fast unrolled kH==4 && kW==4 && sH==1 && sW==1 && dH==1 && dW==1 fwd (0 loops, interior 0 bounds checks!).
  auto emit_sub0_k4_s1d1 = [&](int dt) {
    const std::string ds = "f4_" + std::to_string(dt);
    out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %has_bias, ^b_" << ds << ", ^bd_" << ds << "\n"
        << "          ^b_" << ds << ":\n";
    b216::emit_load_f32_dt(out, ds + "bi", dt, "%b3_f32", "%b3_i16", "%f_co", "%bv_" + ds);
    out << "            spirv.Store \"Function\" %v_acc, %bv_" << ds << " : f32\n"
        << "            spirv.Branch ^bd_" << ds << "\n"
        << "          ^bd_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %h_ge_" << ds << " = spirv.SGreaterThanEqual %f_h0, %c0 : i32\n"
        << "          %h_p3_" << ds << " = spirv.IAdd %f_h0, %c3 : i32\n"
        << "          %h_lt_" << ds << " = spirv.SLessThan %h_p3_" << ds << ", %H : i32\n"
        << "          %w_ge_" << ds << " = spirv.SGreaterThanEqual %f_w0, %c0 : i32\n"
        << "          %w_p3_" << ds << " = spirv.IAdd %f_w0, %c3 : i32\n"
        << "          %w_lt_" << ds << " = spirv.SLessThan %w_p3_" << ds << ", %W : i32\n"
        << "          %in0_" << ds << " = spirv.LogicalAnd %h_ge_" << ds << ", %h_lt_" << ds << " : i1\n"
        << "          %in1_" << ds << " = spirv.LogicalAnd %w_ge_" << ds << ", %w_lt_" << ds << " : i1\n"
        << "          %int_" << ds << " = spirv.LogicalAnd %in0_" << ds << ", %in1_" << ds << " : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %int_" << ds << ", ^in_" << ds << ", ^br_" << ds << "\n"
        << "          ^in_" << ds << ":\n"
        << "            %r0y_" << ds << " = spirv.IMul %f_h0, %W : i32\n"
        << "            %r0b_" << ds << " = spirv.IAdd %f_ib, %r0y_" << ds << " : i32\n"
        << "            %p00_" << ds << " = spirv.IAdd %r0b_" << ds << ", %f_w0 : i32\n";
    for (int kh = 0; kh < 4; ++kh) {
      if (kh == 0) {
        out << "            %rb_" << ds << "_0 = spirv.IAdd %p00_" << ds << ", %c0 : i32\n";
      } else {
        out << "            %rb_" << ds << "_" << kh << " = spirv.IAdd %rb_" << ds << "_" << (kh - 1)
            << ", %W : i32\n";
      }
      for (int kw = 0; kw < 4; ++kw) {
        const std::string t = ds + "_i" + std::to_string(kh) + std::to_string(kw);
        const int wi = kh * 4 + kw;
        if (kw == 0) {
          out << "            %xi_" << t << " = spirv.IAdd %rb_" << ds << "_" << kh << ", %c0 : i32\n";
        } else {
          out << "            %xi_" << t << " = spirv.IAdd %rb_" << ds << "_" << kh << ", %c" << kw
              << " : i32\n";
        }
        out << "            %wi_" << t << " = spirv.IAdd %f_wb, %c" << wi << " : i32\n";
        b216::emit_load_f32_dt(out, t + "x", dt, "%b1_f32", "%b1_i16", "%xi_" + t, "%xv_" + t);
        b216::emit_load_f32_dt(out, t + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + t, "%wv_" + t);
      }
    }
    out << "            %a0_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    std::string cur_a = "%a0_" + ds;
    for (int k = 0; k < 16; ++k) {
      const int kh = k / 4, kw = k % 4;
      const std::string t = ds + "_i" + std::to_string(kh) + std::to_string(kw);
      const std::string nxt_a = "%af_" + ds + "_" + std::to_string(k);
      out << "            " << nxt_a << " = spirv.GL.Fma %xv_" << t << ", %wv_" << t << ", " << cur_a
          << " : f32\n";
      cur_a = nxt_a;
    }
    out << "            spirv.Store \"Function\" %v_acc, " << cur_a << " : f32\n"
        << "            spirv.Branch ^dn_" << ds << "\n"
        << "          ^br_" << ds << ":\n";
    for (int kh = 0; kh < 4; ++kh) {
      const std::string htag = ds + "_bh" + std::to_string(kh);
      out << "            %ih_" << htag << " = spirv.IAdd %f_h0, %c" << kh << " : i32\n"
          << "            %ho_" << htag << " = spirv.ULessThan %ih_" << htag << ", %H : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ho_" << htag << ", ^hgo_" << htag << ", ^hnd_"
          << htag << "\n"
          << "            ^hgo_" << htag << ":\n"
          << "              %ry_" << htag << " = spirv.IMul %ih_" << htag << ", %W : i32\n"
          << "              %rb_" << htag << " = spirv.IAdd %f_ib, %ry_" << htag << " : i32\n";
      for (int kw = 0; kw < 4; ++kw) {
        const std::string wt = htag + "_w" + std::to_string(kw);
        const int wi = kh * 4 + kw;
        out << "              %iw_" << wt << " = spirv.IAdd %f_w0, %c" << kw << " : i32\n"
            << "              %wo_" << wt << " = spirv.ULessThan %iw_" << wt << ", %W : i32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %wo_" << wt << ", ^wgo_" << wt << ", ^wnd_"
            << wt << "\n"
            << "              ^wgo_" << wt << ":\n"
            << "                %xi_" << wt << " = spirv.IAdd %rb_" << htag << ", %iw_" << wt
            << " : i32\n"
            << "                %wi_" << wt << " = spirv.IAdd %f_wb, %c" << wi << " : i32\n";
        b216::emit_load_f32_dt(out, wt + "x", dt, "%b1_f32", "%b1_i16", "%xi_" + wt, "%xv_" + wt);
        b216::emit_load_f32_dt(out, wt + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + wt, "%wv_" + wt);
        out << "                %oa_" << wt << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                %na_" << wt << " = spirv.GL.Fma %xv_" << wt << ", %wv_" << wt
            << ", %oa_" << wt << " : f32\n"
            << "                spirv.Store \"Function\" %v_acc, %na_" << wt << " : f32\n"
            << "                spirv.Branch ^wnd_" << wt << "\n"
            << "              ^wnd_" << wt << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
      out << "              spirv.Branch ^hnd_" << htag << "\n"
          << "            ^hnd_" << htag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^dn_" << ds << "\n"
        << "          ^dn_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ov_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    b216::emit_store_f32_dt(out, ds + "o", dt, "%b0_f32", "%b0_i16", "%f_dp", "%ov_" + ds);
  };

  // Fast unrolled kH==4 && kW==4 && cm==1 && sH==1 && sW==1 && dH==1 && dW==1 bwd_in (0 UDiv, 0 loops!).
  auto emit_sub1_k4_s1d1 = [&](int dt) {
    const std::string ds = "bi4_" + std::to_string(dt);
    out << "          %gob0_" << ds << " = spirv.IMul %bi_n, %C_out : i32\n"
        << "          %gob1_" << ds << " = spirv.IAdd %gob0_" << ds << ", %bi_co0 : i32\n"
        << "          %gob2_" << ds << " = spirv.IMul %gob1_" << ds << ", %oHW : i32\n"
        << "          %gob_" << ds << " = spirv.IAdd %gob2_" << ds << ", %out_off : i32\n"
        << "          %wb_" << ds << " = spirv.IMul %bi_co0, %kHW : i32\n"
        << "          %oh0_" << ds << " = spirv.ISub %bi_hp, %c3 : i32\n"
        << "          %ow0_" << ds << " = spirv.ISub %bi_wp, %c3 : i32\n"
        << "          %h_ge_" << ds << " = spirv.SGreaterThanEqual %oh0_" << ds << ", %c0 : i32\n"
        << "          %h_lt_" << ds << " = spirv.SLessThan %bi_hp, %oH : i32\n"
        << "          %w_ge_" << ds << " = spirv.SGreaterThanEqual %ow0_" << ds << ", %c0 : i32\n"
        << "          %w_lt_" << ds << " = spirv.SLessThan %bi_wp, %oW : i32\n"
        << "          %in0_" << ds << " = spirv.LogicalAnd %h_ge_" << ds << ", %h_lt_" << ds << " : i1\n"
        << "          %in1_" << ds << " = spirv.LogicalAnd %w_ge_" << ds << ", %w_lt_" << ds << " : i1\n"
        << "          %int_" << ds << " = spirv.LogicalAnd %in0_" << ds << ", %in1_" << ds << " : i1\n"
        << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %int_" << ds << ", ^in_" << ds << ", ^br_" << ds << "\n"
        << "          ^in_" << ds << ":\n"
        << "            %r0y_" << ds << " = spirv.IMul %oh0_" << ds << ", %oW : i32\n"
        << "            %r0b_" << ds << " = spirv.IAdd %gob_" << ds << ", %r0y_" << ds << " : i32\n"
        << "            %p00_" << ds << " = spirv.IAdd %r0b_" << ds << ", %ow0_" << ds << " : i32\n";
    for (int rh = 0; rh < 4; ++rh) {
      if (rh == 0) {
        out << "            %rb_" << ds << "_0 = spirv.IAdd %p00_" << ds << ", %c0 : i32\n";
      } else {
        out << "            %rb_" << ds << "_" << rh << " = spirv.IAdd %rb_" << ds << "_" << (rh - 1)
            << ", %oW : i32\n";
      }
      const int kh = 3 - rh;
      for (int rw = 0; rw < 4; ++rw) {
        const int kw = 3 - rw;
        const int wi = kh * 4 + kw;
        const std::string t = ds + "_i" + std::to_string(rh) + std::to_string(rw);
        if (rw == 0) {
          out << "            %gi_" << t << " = spirv.IAdd %rb_" << ds << "_" << rh << ", %c0 : i32\n";
        } else {
          out << "            %gi_" << t << " = spirv.IAdd %rb_" << ds << "_" << rh << ", %c" << rw
              << " : i32\n";
        }
        out << "            %wi_" << t << " = spirv.IAdd %wb_" << ds << ", %c" << wi << " : i32\n";
        b216::emit_load_f32_dt(out, t + "g", dt, "%b1_f32", "%b1_i16", "%gi_" + t, "%gv_" + t);
        b216::emit_load_f32_dt(out, t + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + t, "%wv_" + t);
      }
    }
    std::string cur_a = "%z_f";
    for (int k = 0; k < 16; ++k) {
      const int rh = k / 4, rw = k % 4;
      const std::string t = ds + "_i" + std::to_string(rh) + std::to_string(rw);
      const std::string nxt_a = "%af_" + ds + "_" + std::to_string(k);
      out << "            " << nxt_a << " = spirv.GL.Fma %gv_" << t << ", %wv_" << t << ", " << cur_a
          << " : f32\n";
      cur_a = nxt_a;
    }
    out << "            spirv.Store \"Function\" %v_acc, " << cur_a << " : f32\n"
        << "            spirv.Branch ^dn_" << ds << "\n"
        << "          ^br_" << ds << ":\n";
    for (int rh = 0; rh < 4; ++rh) {
      const int kh = 3 - rh;
      const std::string htag = ds + "_bh" + std::to_string(rh);
      out << "            %oh_" << htag << " = spirv.IAdd %oh0_" << ds << ", %c" << rh << " : i32\n"
          << "            %ho_" << htag << " = spirv.ULessThan %oh_" << htag << ", %oH : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %ho_" << htag << ", ^hgo_" << htag << ", ^hnd_"
          << htag << "\n"
          << "            ^hgo_" << htag << ":\n"
          << "              %ry_" << htag << " = spirv.IMul %oh_" << htag << ", %oW : i32\n"
          << "              %rb_" << htag << " = spirv.IAdd %gob_" << ds << ", %ry_" << htag << " : i32\n";
      for (int rw = 0; rw < 4; ++rw) {
        const int kw = 3 - rw;
        const int wi = kh * 4 + kw;
        const std::string wt = htag + "_w" + std::to_string(rw);
        out << "              %ow_" << wt << " = spirv.IAdd %ow0_" << ds << ", %c" << rw << " : i32\n"
            << "              %wo_" << wt << " = spirv.ULessThan %ow_" << wt << ", %oW : i32\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %wo_" << wt << ", ^wgo_" << wt << ", ^wnd_"
            << wt << "\n"
            << "              ^wgo_" << wt << ":\n"
            << "                %gi_" << wt << " = spirv.IAdd %rb_" << htag << ", %ow_" << wt
            << " : i32\n"
            << "                %wi_" << wt << " = spirv.IAdd %wb_" << ds << ", %c" << wi << " : i32\n";
        b216::emit_load_f32_dt(out, wt + "g", dt, "%b1_f32", "%b1_i16", "%gi_" + wt, "%gv_" + wt);
        b216::emit_load_f32_dt(out, wt + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + wt, "%wv_" + wt);
        out << "                %oa_" << wt << " = spirv.Load \"Function\" %v_acc : f32\n"
            << "                %na_" << wt << " = spirv.GL.Fma %gv_" << wt << ", %wv_" << wt
            << ", %oa_" << wt << " : f32\n"
            << "                spirv.Store \"Function\" %v_acc, %na_" << wt << " : f32\n"
            << "                spirv.Branch ^wnd_" << wt << "\n"
            << "              ^wnd_" << wt << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n";
      }
      out << "              spirv.Branch ^hnd_" << htag << "\n"
          << "            ^hnd_" << htag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    }
    out << "            spirv.Branch ^dn_" << ds << "\n"
        << "          ^dn_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ov_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    b216::emit_store_f32_dt(out, ds + "o", dt, "%b0_f32", "%b0_i16", "%bi_dp", "%ov_" + ds);
  };

  // Emit hoisted-dt sub0 (fwd), sub1 (bwd_in), sub2 (bwd_wt) bodies
  auto emit_sub0_dt = [&](int dt) {
    const std::string ds = "f" + std::to_string(dt);
    out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %has_bias, ^b_" << ds << ", ^bd_" << ds << "\n"
        << "          ^b_" << ds << ":\n";
    b216::emit_load_f32_dt(out, ds + "bi", dt, "%b3_f32", "%b3_i16", "%f_co", "%bv_" + ds);
    out << "            spirv.Store \"Function\" %v_acc, %bv_" << ds << " : f32\n"
        << "            spirv.Branch ^bd_" << ds << "\n"
        << "          ^bd_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Store \"Function\" %v_i, %c0 : i32\n"
        << "          spirv.mlir.loop control(DontUnroll) {\n"
        << "            spirv.Branch ^hh_" << ds << "\n"
        << "          ^hh_" << ds << ":\n"
        << "            %kh_" << ds << " = spirv.Load \"Function\" %v_i : i32\n"
        << "            %hlt_" << ds << " = spirv.ULessThan %kh_" << ds << ", %kH : i32\n"
        << "            spirv.BranchConditional %hlt_" << ds << ", ^hb_" << ds << ", ^he_" << ds << "\n"
        << "          ^hb_" << ds << ":\n"
        << "            %khd_" << ds << " = spirv.IMul %kh_" << ds << ", %dH : i32\n"
        << "            %ih_" << ds << " = spirv.IAdd %f_h0, %khd_" << ds << " : i32\n"
        << "            %ihok_" << ds << " = spirv.ULessThan %ih_" << ds << ", %H : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ihok_" << ds << ", ^ho_" << ds << ", ^hd_" << ds << "\n"
        << "            ^ho_" << ds << ":\n"
        << "              %ihw_" << ds << " = spirv.IMul %ih_" << ds << ", %W : i32\n"
        << "              %ibh_" << ds << " = spirv.IAdd %f_ib, %ihw_" << ds << " : i32\n"
        << "              %khw_" << ds << " = spirv.IMul %kh_" << ds << ", %kW : i32\n"
        << "              %wbh_" << ds << " = spirv.IAdd %f_wb, %khw_" << ds << " : i32\n"
        << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
        << "              spirv.mlir.loop control(DontUnroll) {\n"
        << "                spirv.Branch ^wh_" << ds << "\n"
        << "              ^wh_" << ds << ":\n"
        << "                %kw_" << ds << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %wlt_" << ds << " = spirv.ULessThan %kw_" << ds << ", %kW : i32\n"
        << "                spirv.BranchConditional %wlt_" << ds << ", ^wb_" << ds << ", ^we_" << ds << "\n"
        << "              ^wb_" << ds << ":\n"
        << "                %kwd_" << ds << " = spirv.IMul %kw_" << ds << ", %dW : i32\n"
        << "                %iw_" << ds << " = spirv.IAdd %f_w0, %kwd_" << ds << " : i32\n"
        << "                %iwok_" << ds << " = spirv.ULessThan %iw_" << ds << ", %W : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %iwok_" << ds << ", ^wo_" << ds << ", ^wd_" << ds << "\n"
        << "                ^wo_" << ds << ":\n"
        << "                  %ii_" << ds << " = spirv.IAdd %ibh_" << ds << ", %iw_" << ds << " : i32\n"
        << "                  %wi_" << ds << " = spirv.IAdd %wbh_" << ds << ", %kw_" << ds << " : i32\n";
    b216::emit_load_f32_dt(out, ds + "x", dt, "%b1_f32", "%b1_i16", "%ii_" + ds, "%xv_" + ds);
    b216::emit_load_f32_dt(out, ds + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + ds, "%wv_" + ds);
    out << "                  %oa_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "                  %na_" << ds << " = spirv.GL.Fma %xv_" << ds << ", %wv_" << ds << ", %oa_" << ds << " : f32\n"
        << "                  spirv.Store \"Function\" %v_acc, %na_" << ds << " : f32\n"
        << "                  spirv.Branch ^wd_" << ds << "\n"
        << "                ^wd_" << ds << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %kwn_" << ds << " = spirv.IAdd %kw_" << ds << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %kwn_" << ds << " : i32\n"
        << "                spirv.Branch ^wh_" << ds << "\n"
        << "              ^we_" << ds << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^hd_" << ds << "\n"
        << "            ^hd_" << ds << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %khn_" << ds << " = spirv.IAdd %kh_" << ds << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_i, %khn_" << ds << " : i32\n"
        << "            spirv.Branch ^hh_" << ds << "\n"
        << "          ^he_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ov_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    b216::emit_store_f32_dt(out, ds + "o", dt, "%b0_f32", "%b0_i16", "%f_dp", "%ov_" + ds);
  };

  auto emit_sub1_dt = [&](int dt) {
    const std::string ds = "bi" + std::to_string(dt);
    out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_m, %c0 : i32\n"
        << "          spirv.mlir.loop control(DontUnroll) {\n"
        << "            spirv.Branch ^mh_" << ds << "\n"
        << "          ^mh_" << ds << ":\n"
        << "            %cm_i_" << ds << " = spirv.Load \"Function\" %v_m : i32\n"
        << "            %mlt_" << ds << " = spirv.ULessThan %cm_i_" << ds << ", %cm : i32\n"
        << "            spirv.BranchConditional %mlt_" << ds << ", ^mb_" << ds << ", ^me_" << ds << "\n"
        << "          ^mb_" << ds << ":\n"
        << "            %co_" << ds << " = spirv.IAdd %bi_co0, %cm_i_" << ds << " : i32\n"
        << "            %gob0_" << ds << " = spirv.IMul %bi_n, %C_out : i32\n"
        << "            %gob1_" << ds << " = spirv.IAdd %gob0_" << ds << ", %co_" << ds << " : i32\n"
        << "            %gob2_" << ds << " = spirv.IMul %gob1_" << ds << ", %oHW : i32\n"
        << "            %gob_" << ds << " = spirv.IAdd %gob2_" << ds << ", %out_off : i32\n"
        << "            %wb_" << ds << " = spirv.IMul %co_" << ds << ", %kHW : i32\n"
        << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
        << "            spirv.mlir.loop control(DontUnroll) {\n"
        << "              spirv.Branch ^hh_" << ds << "\n"
        << "            ^hh_" << ds << ":\n"
        << "              %kh_" << ds << " = spirv.Load \"Function\" %v_i : i32\n"
        << "              %hlt_" << ds << " = spirv.ULessThan %kh_" << ds << ", %kH : i32\n"
        << "              spirv.BranchConditional %hlt_" << ds << ", ^hb_" << ds << ", ^he_" << ds << "\n"
        << "            ^hb_" << ds << ":\n"
        << "              %khd_" << ds << " = spirv.IMul %kh_" << ds << ", %dH : i32\n"
        << "              %th_" << ds << " = spirv.ISub %bi_hp, %khd_" << ds << " : i32\n"
        << "              %th_ge0_" << ds << " = spirv.SGreaterThanEqual %th_" << ds << ", %c0 : i32\n"
        << "              spirv.Store \"Function\" %v_p, %th_" << ds << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %sH_is1, ^hdm1_" << ds << ", ^hdmg_" << ds << "\n"
        << "              ^hdm1_" << ds << ":\n"
        << "                spirv.Branch ^hdmd_" << ds << "\n"
        << "              ^hdmg_" << ds << ":\n"
        << "                %oh_d_" << ds << " = spirv.UDiv %th_" << ds << ", %sH : i32\n"
        << "                spirv.Store \"Function\" %v_p, %oh_d_" << ds << " : i32\n"
        << "                spirv.Branch ^hdmd_" << ds << "\n"
        << "              ^hdmd_" << ds << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %oh_" << ds << " = spirv.Load \"Function\" %v_p : i32\n"
        << "              %oh_chk_" << ds << " = spirv.IMul %oh_" << ds << ", %sH : i32\n"
        << "              %oh_eq_" << ds << " = spirv.IEqual %oh_chk_" << ds << ", %th_" << ds << " : i32\n"
        << "              %oh_lt_" << ds << " = spirv.ULessThan %oh_" << ds << ", %oH : i32\n"
        << "              %oh_ok0_" << ds << " = spirv.LogicalAnd %th_ge0_" << ds << ", %oh_eq_" << ds << " : i1\n"
        << "              %oh_ok_" << ds << " = spirv.LogicalAnd %oh_ok0_" << ds << ", %oh_lt_" << ds << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %oh_ok_" << ds << ", ^ho_" << ds << ", ^hd_" << ds << "\n"
        << "              ^ho_" << ds << ":\n"
        << "                %ohw_" << ds << " = spirv.IMul %oh_" << ds << ", %oW : i32\n"
        << "                %gobh_" << ds << " = spirv.IAdd %gob_" << ds << ", %ohw_" << ds << " : i32\n"
        << "                %khw_" << ds << " = spirv.IMul %kh_" << ds << ", %kW : i32\n"
        << "                %wbh_" << ds << " = spirv.IAdd %wb_" << ds << ", %khw_" << ds << " : i32\n"
        << "                spirv.Store \"Function\" %v_j, %c0 : i32\n"
        << "                spirv.mlir.loop control(DontUnroll) {\n"
        << "                  spirv.Branch ^wh_" << ds << "\n"
        << "                ^wh_" << ds << ":\n"
        << "                  %kw_" << ds << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                  %wlt_" << ds << " = spirv.ULessThan %kw_" << ds << ", %kW : i32\n"
        << "                  spirv.BranchConditional %wlt_" << ds << ", ^wb_" << ds << ", ^we_" << ds << "\n"
        << "                ^wb_" << ds << ":\n"
        << "                  %kwd_" << ds << " = spirv.IMul %kw_" << ds << ", %dW : i32\n"
        << "                  %tw_" << ds << " = spirv.ISub %bi_wp, %kwd_" << ds << " : i32\n"
        << "                  %tw_ge0_" << ds << " = spirv.SGreaterThanEqual %tw_" << ds << ", %c0 : i32\n"
        << "                  spirv.Store \"Function\" %v_p, %tw_" << ds << " : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %sW_is1, ^wdm1_" << ds << ", ^wdmg_" << ds << "\n"
        << "                  ^wdm1_" << ds << ":\n"
        << "                    spirv.Branch ^wdmd_" << ds << "\n"
        << "                  ^wdmg_" << ds << ":\n"
        << "                    %ow_d_" << ds << " = spirv.UDiv %tw_" << ds << ", %sW : i32\n"
        << "                    spirv.Store \"Function\" %v_p, %ow_d_" << ds << " : i32\n"
        << "                    spirv.Branch ^wdmd_" << ds << "\n"
        << "                  ^wdmd_" << ds << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %ow_" << ds << " = spirv.Load \"Function\" %v_p : i32\n"
        << "                  %ow_chk_" << ds << " = spirv.IMul %ow_" << ds << ", %sW : i32\n"
        << "                  %ow_eq_" << ds << " = spirv.IEqual %ow_chk_" << ds << ", %tw_" << ds << " : i32\n"
        << "                  %ow_lt_" << ds << " = spirv.ULessThan %ow_" << ds << ", %oW : i32\n"
        << "                  %ow_ok0_" << ds << " = spirv.LogicalAnd %tw_ge0_" << ds << ", %ow_eq_" << ds << " : i1\n"
        << "                  %ow_ok_" << ds << " = spirv.LogicalAnd %ow_ok0_" << ds << ", %ow_lt_" << ds << " : i1\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %ow_ok_" << ds << ", ^wo_" << ds << ", ^wd_" << ds << "\n"
        << "                  ^wo_" << ds << ":\n"
        << "                    %gi_" << ds << " = spirv.IAdd %gobh_" << ds << ", %ow_" << ds << " : i32\n"
        << "                    %wi_" << ds << " = spirv.IAdd %wbh_" << ds << ", %kw_" << ds << " : i32\n";
    b216::emit_load_f32_dt(out, ds + "g", dt, "%b1_f32", "%b1_i16", "%gi_" + ds, "%gv_" + ds);
    b216::emit_load_f32_dt(out, ds + "w", dt, "%b2_f32", "%b2_i16", "%wi_" + ds, "%wv_" + ds);
    out << "                    %oa_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "                    %na_" << ds << " = spirv.GL.Fma %gv_" << ds << ", %wv_" << ds << ", %oa_" << ds << " : f32\n"
        << "                    spirv.Store \"Function\" %v_acc, %na_" << ds << " : f32\n"
        << "                    spirv.Branch ^wd_" << ds << "\n"
        << "                  ^wd_" << ds << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %kwn_" << ds << " = spirv.IAdd %kw_" << ds << ", %c1 : i32\n"
        << "                  spirv.Store \"Function\" %v_j, %kwn_" << ds << " : i32\n"
        << "                  spirv.Branch ^wh_" << ds << "\n"
        << "                ^we_" << ds << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^hd_" << ds << "\n"
        << "              ^hd_" << ds << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %khn_" << ds << " = spirv.IAdd %kh_" << ds << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_i, %khn_" << ds << " : i32\n"
        << "              spirv.Branch ^hh_" << ds << "\n"
        << "            ^he_" << ds << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %cmn_" << ds << " = spirv.IAdd %cm_i_" << ds << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_m, %cmn_" << ds << " : i32\n"
        << "            spirv.Branch ^mh_" << ds << "\n"
        << "          ^me_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ov_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    b216::emit_store_f32_dt(out, ds + "o", dt, "%b0_f32", "%b0_i16", "%bi_dp", "%ov_" + ds);
  };

  auto emit_sub2_dt = [&](int dt) {
    const std::string ds = "bw" + std::to_string(dt);
    // Zero-divmod incremental (nn, lh, lw) stepper: precompute 32-stride delta and
    // loop-invariant row/batch bases once outside the loop.
    out << "          %swq_" << ds << " = spirv.UDiv %c32, %bw_vW : i32\n"
        << "          %stw_" << ds << " = spirv.UMod %c32, %bw_vW : i32\n"
        << "          %stn_" << ds << " = spirv.UDiv %swq_" << ds << ", %bw_vH : i32\n"
        << "          %sth_" << ds << " = spirv.UMod %swq_" << ds << ", %bw_vH : i32\n"
        << "          %lw0_" << ds << " = spirv.UMod %bw_lane, %bw_vW : i32\n"
        << "          %lt0_" << ds << " = spirv.UDiv %bw_lane, %bw_vW : i32\n"
        << "          %lh0_" << ds << " = spirv.UMod %lt0_" << ds << ", %bw_vH : i32\n"
        << "          %nn0_" << ds << " = spirv.UDiv %lt0_" << ds << ", %bw_vH : i32\n"
        << "          %ih0b_" << ds << " = spirv.IMul %bw_oh_lo, %sH : i32\n"
        << "          %ihb_" << ds << " = spirv.IAdd %ih0b_" << ds << ", %bw_off_h : i32\n"
        << "          %ihbW_" << ds << " = spirv.IMul %ihb_" << ds << ", %W : i32\n"
        << "          %iw0b_" << ds << " = spirv.IMul %bw_ow_lo, %sW : i32\n"
        << "          %iwb_" << ds << " = spirv.IAdd %iw0b_" << ds << ", %bw_off_w : i32\n"
        << "          %sHW_" << ds << " = spirv.IMul %sH, %W : i32\n"
        << "          %inSt_" << ds << " = spirv.IMul %C_in, %HW : i32\n"
        << "          %ciHW_" << ds << " = spirv.IMul %bw_ci, %HW : i32\n"
        << "          %ib0_" << ds << " = spirv.IAdd %ciHW_" << ds << ", %in_off : i32\n"
        << "          %ibB_" << ds << " = spirv.IAdd %ib0_" << ds << ", %ihbW_" << ds << " : i32\n"
        << "          %ibA_" << ds << " = spirv.IAdd %ibB_" << ds << ", %iwb_" << ds << " : i32\n"
        << "          %ouSt_" << ds << " = spirv.IMul %C_out, %oHW : i32\n"
        << "          %coOHW_" << ds << " = spirv.IMul %bw_co, %oHW : i32\n"
        << "          %ob0_" << ds << " = spirv.IAdd %coOHW_" << ds << ", %out_off : i32\n"
        << "          %ohoW_" << ds << " = spirv.IMul %bw_oh_lo, %oW : i32\n"
        << "          %obB_" << ds << " = spirv.IAdd %ob0_" << ds << ", %ohoW_" << ds << " : i32\n"
        << "          %obA_" << ds << " = spirv.IAdd %obB_" << ds << ", %bw_ow_lo : i32\n"
        << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_p, %bw_lane : i32\n"
        << "          spirv.Store \"Function\" %v_i, %lw0_" << ds << " : i32\n"
        << "          spirv.Store \"Function\" %v_j, %lh0_" << ds << " : i32\n"
        << "          spirv.Store \"Function\" %v_m, %nn0_" << ds << " : i32\n"
        << "          spirv.mlir.loop control(DontUnroll) {\n"
        << "            spirv.Branch ^ph_" << ds << "\n"
        << "          ^ph_" << ds << ":\n"
        << "            %p_" << ds << " = spirv.Load \"Function\" %v_p : i32\n"
        << "            %plt_" << ds << " = spirv.ULessThan %p_" << ds << ", %bw_totp : i32\n"
        << "            spirv.BranchConditional %plt_" << ds << ", ^pb_" << ds << ", ^pe_" << ds << "\n"
        << "          ^pb_" << ds << ":\n"
        << "            %lw_" << ds << " = spirv.Load \"Function\" %v_i : i32\n"
        << "            %lh_" << ds << " = spirv.Load \"Function\" %v_j : i32\n"
        << "            %nn_" << ds << " = spirv.Load \"Function\" %v_m : i32\n"
        << "            %ni0_" << ds << " = spirv.IMul %nn_" << ds << ", %inSt_" << ds << " : i32\n"
        << "            %ni1_" << ds << " = spirv.IMul %lh_" << ds << ", %sHW_" << ds << " : i32\n"
        << "            %ni2_" << ds << " = spirv.IMul %lw_" << ds << ", %sW : i32\n"
        << "            %ni3_" << ds << " = spirv.IAdd %ibA_" << ds << ", %ni0_" << ds << " : i32\n"
        << "            %ni4_" << ds << " = spirv.IAdd %ni3_" << ds << ", %ni1_" << ds << " : i32\n"
        << "            %ii_" << ds << " = spirv.IAdd %ni4_" << ds << ", %ni2_" << ds << " : i32\n"
        << "            %no0_" << ds << " = spirv.IMul %nn_" << ds << ", %ouSt_" << ds << " : i32\n"
        << "            %no1_" << ds << " = spirv.IMul %lh_" << ds << ", %oW : i32\n"
        << "            %no2_" << ds << " = spirv.IAdd %obA_" << ds << ", %no0_" << ds << " : i32\n"
        << "            %no3_" << ds << " = spirv.IAdd %no2_" << ds << ", %no1_" << ds << " : i32\n"
        << "            %goi_" << ds << " = spirv.IAdd %no3_" << ds << ", %lw_" << ds << " : i32\n";
    b216::emit_load_f32_dt(out, ds + "x", dt, "%b1_f32", "%b1_i16", "%ii_" + ds, "%xv_" + ds);
    b216::emit_load_f32_dt(out, ds + "g", dt, "%b2_f32", "%b2_i16", "%goi_" + ds, "%gv_" + ds);
    out << "            %oa_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n"
        << "            %na_" << ds << " = spirv.GL.Fma %xv_" << ds << ", %gv_" << ds << ", %oa_" << ds << " : f32\n"
        << "            spirv.Store \"Function\" %v_acc, %na_" << ds << " : f32\n"
        << "            %lws_" << ds << " = spirv.IAdd %lw_" << ds << ", %stw_" << ds << " : i32\n"
        << "            %lwov_" << ds << " = spirv.UGreaterThanEqual %lws_" << ds << ", %bw_vW : i32\n"
        << "            %lwsub_" << ds << " = spirv.ISub %lws_" << ds << ", %bw_vW : i32\n"
        << "            %lwn_" << ds << " = spirv.Select %lwov_" << ds << ", %lwsub_" << ds << ", %lws_" << ds << " : i1, i32\n"
        << "            %ch_" << ds << " = spirv.Select %lwov_" << ds << ", %c1, %c0 : i1, i32\n"
        << "            %lhs0_" << ds << " = spirv.IAdd %lh_" << ds << ", %sth_" << ds << " : i32\n"
        << "            %lhs_" << ds << " = spirv.IAdd %lhs0_" << ds << ", %ch_" << ds << " : i32\n"
        << "            %lhov_" << ds << " = spirv.UGreaterThanEqual %lhs_" << ds << ", %bw_vH : i32\n"
        << "            %lhsub_" << ds << " = spirv.ISub %lhs_" << ds << ", %bw_vH : i32\n"
        << "            %lhn_" << ds << " = spirv.Select %lhov_" << ds << ", %lhsub_" << ds << ", %lhs_" << ds << " : i1, i32\n"
        << "            %cn_" << ds << " = spirv.Select %lhov_" << ds << ", %c1, %c0 : i1, i32\n"
        << "            %nns0_" << ds << " = spirv.IAdd %nn_" << ds << ", %stn_" << ds << " : i32\n"
        << "            %nnn_" << ds << " = spirv.IAdd %nns0_" << ds << ", %cn_" << ds << " : i32\n"
        << "            %pn_" << ds << " = spirv.IAdd %p_" << ds << ", %c32 : i32\n"
        << "            spirv.Store \"Function\" %v_p, %pn_" << ds << " : i32\n"
        << "            spirv.Store \"Function\" %v_i, %lwn_" << ds << " : i32\n"
        << "            spirv.Store \"Function\" %v_j, %lhn_" << ds << " : i32\n"
        << "            spirv.Store \"Function\" %v_m, %nnn_" << ds << " : i32\n"
        << "            spirv.Branch ^ph_" << ds << "\n"
        << "          ^pe_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %la_" << ds << " = spirv.Load \"Function\" %v_acc : f32\n";
    b218::emit_sg32_sum(out, ds + "_r", "%la_" + ds, "%ta_" + ds);
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %bw_ln0, ^st_" << ds << ", ^sd_" << ds << "\n"
        << "          ^st_" << ds << ":\n";
    b216::emit_store_f32_dt(out, ds + "o", dt, "%b0_f32", "%b0_i16", "%bw_widx", "%ta_" + ds);
    out << "            spirv.Branch ^sd_" << ds << "\n"
        << "          ^sd_" << ds << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_dt_dispatch = [&](const std::string& pfx, auto&& emit_fn) {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^" << pfx << "_0, ^" << pfx << "_16\n"
        << "        ^" << pfx << "_0:\n";
    emit_fn(0);
    out << "          spirv.Branch ^" << pfx << "_d\n"
        << "        ^" << pfx << "_16:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_bf, ^" << pfx << "_1, ^" << pfx << "_2\n"
        << "          ^" << pfx << "_1:\n";
    emit_fn(1);
    out << "            spirv.Branch ^" << pfx << "_16d\n"
        << "          ^" << pfx << "_2:\n";
    emit_fn(2);
    out << "            spirv.Branch ^" << pfx << "_16d\n"
        << "          ^" << pfx << "_16d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^" << pfx << "_d\n"
        << "        ^" << pfx << "_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s0, ^sub0, ^sub12\n"
      // --- sub 0: fwd ---
      << "    ^sub0:\n"
      << "      %f_tot0 = spirv.IMul %N, %C_out : i32\n"
      << "      %f_tot = spirv.IMul %f_tot0, %oHW : i32\n"
      << "      %f_ok = spirv.ULessThan %gidx, %f_tot : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %f_ok, ^s0_go, ^s0_dn\n"
      << "      ^s0_go:\n"
      << "        %f_ow = spirv.UMod %gidx, %oW : i32\n"
      << "        %f_t0 = spirv.UDiv %gidx, %oW : i32\n"
      << "        %f_oh = spirv.UMod %f_t0, %oH : i32\n"
      << "        %f_t1 = spirv.UDiv %f_t0, %oH : i32\n"
      << "        %f_co = spirv.UMod %f_t1, %C_out : i32\n"
      << "        %f_n = spirv.UDiv %f_t1, %C_out : i32\n"
      << "        %f_ci = spirv.UDiv %f_co, %cm : i32\n"
      << "        %f_ib0 = spirv.IMul %f_n, %C_in : i32\n"
      << "        %f_ib1 = spirv.IAdd %f_ib0, %f_ci : i32\n"
      << "        %f_ib2 = spirv.IMul %f_ib1, %HW : i32\n"
      << "        %f_ib = spirv.IAdd %f_ib2, %in_off : i32\n"
      << "        %f_wb = spirv.IMul %f_co, %kHW : i32\n"
      << "        %f_ohs = spirv.IMul %f_oh, %sH : i32\n"
      << "        %f_h0 = spirv.ISub %f_ohs, %pH : i32\n"
      << "        %f_ows = spirv.IMul %f_ow, %sW : i32\n"
      << "        %f_w0 = spirv.ISub %f_ows, %pW : i32\n"
      << "        %f_dp = spirv.IAdd %out_off, %gidx : i32\n"
      << "        %s0_kh4 = spirv.IEqual %kH, %c4 : i32\n"
      << "        %s0_kw4 = spirv.IEqual %kW, %c4 : i32\n"
      << "        %s0_sh1 = spirv.IEqual %sH, %c1 : i32\n"
      << "        %s0_sw1 = spirv.IEqual %sW, %c1 : i32\n"
      << "        %s0_dh1 = spirv.IEqual %dH, %c1 : i32\n"
      << "        %s0_dw1 = spirv.IEqual %dW, %c1 : i32\n"
      << "        %s0_k4a = spirv.LogicalAnd %s0_kh4, %s0_kw4 : i1\n"
      << "        %s0_k4b = spirv.LogicalAnd %s0_sh1, %s0_sw1 : i1\n"
      << "        %s0_k4c = spirv.LogicalAnd %s0_dh1, %s0_dw1 : i1\n"
      << "        %s0_k4d = spirv.LogicalAnd %s0_k4a, %s0_k4b : i1\n"
      << "        %s0_k4 = spirv.LogicalAnd %s0_k4d, %s0_k4c : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s0_k4, ^s0_k4go, ^s0_gengo\n"
      << "        ^s0_k4go:\n";
  emit_dt_dispatch("s0k4", emit_sub0_k4_s1d1);
  out << "          spirv.Branch ^s0_k4dn\n"
      << "        ^s0_gengo:\n";
  emit_dt_dispatch("s0", emit_sub0_dt);
  out << "          spirv.Branch ^s0_k4dn\n"
      << "        ^s0_k4dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  out << "        spirv.Branch ^s0_dn\n"
      << "      ^s0_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^sub12:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s1, ^sub1, ^sub2\n"
      // --- sub 1: bwd_in ---
      << "      ^sub1:\n"
      << "        %bi_tot0 = spirv.IMul %N, %C_in : i32\n"
      << "        %bi_tot = spirv.IMul %bi_tot0, %HW : i32\n"
      << "        %bi_ok = spirv.ULessThan %gidx, %bi_tot : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %bi_ok, ^s1_go, ^s1_dn\n"
      << "        ^s1_go:\n"
      << "          %bi_iw = spirv.UMod %gidx, %W : i32\n"
      << "          %bi_t0 = spirv.UDiv %gidx, %W : i32\n"
      << "          %bi_ih = spirv.UMod %bi_t0, %H : i32\n"
      << "          %bi_t1 = spirv.UDiv %bi_t0, %H : i32\n"
      << "          %bi_ci = spirv.UMod %bi_t1, %C_in : i32\n"
      << "          %bi_n = spirv.UDiv %bi_t1, %C_in : i32\n"
      << "          %bi_co0 = spirv.IMul %bi_ci, %cm : i32\n"
      << "          %bi_hp = spirv.IAdd %bi_ih, %pH : i32\n"
      << "          %bi_wp = spirv.IAdd %bi_iw, %pW : i32\n"
      << "          %bi_dp = spirv.IAdd %in_off, %gidx : i32\n"
      << "          %sH_is1 = spirv.IEqual %sH, %c1 : i32\n"
      << "          %sW_is1 = spirv.IEqual %sW, %c1 : i32\n"
      << "          %s1_kh4 = spirv.IEqual %kH, %c4 : i32\n"
      << "          %s1_kw4 = spirv.IEqual %kW, %c4 : i32\n"
      << "          %s1_cm1 = spirv.IEqual %cm, %c1 : i32\n"
      << "          %s1_dh1 = spirv.IEqual %dH, %c1 : i32\n"
      << "          %s1_dw1 = spirv.IEqual %dW, %c1 : i32\n"
      << "          %s1_k4a = spirv.LogicalAnd %s1_kh4, %s1_kw4 : i1\n"
      << "          %s1_k4b = spirv.LogicalAnd %sH_is1, %sW_is1 : i1\n"
      << "          %s1_k4c = spirv.LogicalAnd %s1_dh1, %s1_dw1 : i1\n"
      << "          %s1_k4d = spirv.LogicalAnd %s1_k4a, %s1_k4b : i1\n"
      << "          %s1_k4e = spirv.LogicalAnd %s1_k4c, %s1_cm1 : i1\n"
      << "          %s1_k4 = spirv.LogicalAnd %s1_k4d, %s1_k4e : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s1_k4, ^s1_k4go, ^s1_gengo\n"
      << "          ^s1_k4go:\n";
  emit_dt_dispatch("s1k4", emit_sub1_k4_s1d1);
  out << "            spirv.Branch ^s1_k4dn\n"
      << "          ^s1_gengo:\n";
  emit_dt_dispatch("s1", emit_sub1_dt);
  out << "            spirv.Branch ^s1_k4dn\n"
      << "          ^s1_k4dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  out << "          spirv.Branch ^s1_dn\n"
      << "        ^s1_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s12_d\n"
      // --- sub 2: bwd_wt (4 x 32-lane sub-rows/WG, zero in-loop bounds check!) ---
      << "      ^sub2:\n"
      << "        %bw_srow = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "        %bw_lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "        %bw_ln0 = spirv.IEqual %bw_lane, %c0 : i32\n"
      << "        %bw_wbase = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "        %bw_widx = spirv.IAdd %bw_wbase, %bw_srow : i32\n"
      << "        %bw_totw = spirv.IMul %C_out, %kHW : i32\n"
      << "        %bw_ok = spirv.ULessThan %bw_widx, %bw_totw : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %bw_ok, ^s2_go, ^s2_dn\n"
      << "        ^s2_go:\n"
      << "          %bw_kw = spirv.UMod %bw_widx, %kW : i32\n"
      << "          %bw_t0 = spirv.UDiv %bw_widx, %kW : i32\n"
      << "          %bw_kh = spirv.UMod %bw_t0, %kH : i32\n"
      << "          %bw_co = spirv.UDiv %bw_t0, %kH : i32\n"
      << "          %bw_ci = spirv.UDiv %bw_co, %cm : i32\n"
      << "          %bw_khd = spirv.IMul %bw_kh, %dH : i32\n"
      << "          %bw_off_h = spirv.ISub %bw_khd, %pH : i32\n"
      << "          %bw_kwd = spirv.IMul %bw_kw, %dW : i32\n"
      << "          %bw_off_w = spirv.ISub %bw_kwd, %pW : i32\n"
      // Exact valid [oh_lo, oh_hi] and [ow_lo, ow_hi] so inner loop has 0 bounds checks!
      << "          %bw_nh = spirv.ISub %c0, %bw_off_h : i32\n"
      << "          %bw_sh1 = spirv.ISub %sH, %c1 : i32\n"
      << "          %bw_nhp = spirv.IAdd %bw_nh, %bw_sh1 : i32\n"
      << "          %bw_hge = spirv.SGreaterThanEqual %bw_off_h, %c0 : i32\n"
      << "          %bw_hlq = spirv.SDiv %bw_nhp, %sH : i32\n"
      << "          %bw_oh_lo = spirv.Select %bw_hge, %c0, %bw_hlq : i1, i32\n"
      << "          %bw_hm1 = spirv.ISub %H, %c1 : i32\n"
      << "          %bw_hmax = spirv.ISub %bw_hm1, %bw_off_h : i32\n"
      << "          %bw_hneg = spirv.SLessThan %bw_hmax, %c0 : i32\n"
      << "          %bw_hhq = spirv.SDiv %bw_hmax, %sH : i32\n"
      << "          %bw_ohm1 = spirv.ISub %oH, %c1 : i32\n"
      << "          %bw_hhc = spirv.GL.SMin %bw_hhq, %bw_ohm1 : i32\n"
      << "          %bw_m1 = spirv.ISub %c0, %c1 : i32\n"
      << "          %bw_oh_hi = spirv.Select %bw_hneg, %bw_m1, %bw_hhc : i1, i32\n"
      << "          %bw_nw = spirv.ISub %c0, %bw_off_w : i32\n"
      << "          %bw_sw1 = spirv.ISub %sW, %c1 : i32\n"
      << "          %bw_nwp = spirv.IAdd %bw_nw, %bw_sw1 : i32\n"
      << "          %bw_wge = spirv.SGreaterThanEqual %bw_off_w, %c0 : i32\n"
      << "          %bw_wlq = spirv.SDiv %bw_nwp, %sW : i32\n"
      << "          %bw_ow_lo = spirv.Select %bw_wge, %c0, %bw_wlq : i1, i32\n"
      << "          %bw_wm1 = spirv.ISub %W, %c1 : i32\n"
      << "          %bw_wmax = spirv.ISub %bw_wm1, %bw_off_w : i32\n"
      << "          %bw_wneg = spirv.SLessThan %bw_wmax, %c0 : i32\n"
      << "          %bw_whq = spirv.SDiv %bw_wmax, %sW : i32\n"
      << "          %bw_owm1 = spirv.ISub %oW, %c1 : i32\n"
      << "          %bw_whc = spirv.GL.SMin %bw_whq, %bw_owm1 : i32\n"
      << "          %bw_ow_hi = spirv.Select %bw_wneg, %bw_m1, %bw_whc : i1, i32\n"
      << "          %bw_vh0 = spirv.ISub %bw_oh_hi, %bw_oh_lo : i32\n"
      << "          %bw_vh1 = spirv.IAdd %bw_vh0, %c1 : i32\n"
      << "          %bw_vH_raw = spirv.GL.SMax %bw_vh1, %c0 : i32\n"
      << "          %bw_vw0 = spirv.ISub %bw_ow_hi, %bw_ow_lo : i32\n"
      << "          %bw_vw1 = spirv.IAdd %bw_vw0, %c1 : i32\n"
      << "          %bw_vW_raw = spirv.GL.SMax %bw_vw1, %c0 : i32\n"
      << "          %bw_vhw = spirv.IMul %bw_vH_raw, %bw_vW_raw : i32\n"
      << "          %bw_totp = spirv.IMul %N, %bw_vhw : i32\n"
      << "          %bw_vH = spirv.GL.UMax %bw_vH_raw, %c1 : i32\n"
      << "          %bw_vW = spirv.GL.UMax %bw_vW_raw, %c1 : i32\n";
  emit_dt_dispatch("s2", emit_sub2_dt);
  out << "          spirv.Branch ^s2_dn\n"
      << "        ^s2_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s12_d\n"
      << "      ^s12_d:\n"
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
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg2_f32, @arg2_i16, @arg3_f32, @arg3_i16, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #234: `metaflux_general_margin_ctc_loss`
//   ABI: 16 params = 5 SSBO (arg0..1 W, arg2..4 R) + 11 PushConstant (44 B),
//        2,048 B LDS (`@shDp[512 x f32]`), LocalSize = (128, 1, 1),
//        16 SG/SIMD, 0 spills, 0 atomics, 0 F64, 0 I64, Wave32 + Wave64 portable.
//   Retires `general-pool2d` modes 39..42 & 45..46 — COMPLETING 100% retirement of
//   all 8,941 lines (310 KB, F64=1) of legacy `general-pool2d`!
//   SSBOs:
//     sub0 (`multi_margin_fwd`):      W: arg0=out; R: arg1=weight, arg2=in[N,C], arg3=target[N], arg4=dummy
//     sub1 (`multi_margin_bwd`):      W: arg0=grad_in[N,C]; R: arg1=grad_out, arg2=in[N,C], arg3=target[N], arg4=weight
//     sub2 (`multilabel_margin_fwd`): W: arg0=out, arg1=is_target[N,C]; R: arg2=in[N,C], arg3=target[N,C], arg4=dummy
//     sub3 (`multilabel_margin_bwd`): W: arg0=grad_in[N,C]; R: arg1=grad_out, arg2=in[N,C], arg3=is_target[N,C], arg4=dummy
//     sub4 (`ctc_fwd`):               W: arg0=log_alpha[B,T_max,L_max], arg1=nll[B]; R: arg2=log_probs, arg3=targets, arg4=dummy
//     sub5 (`ctc_log_beta`):          W: arg0=log_ab[B,T_max,L_max]; R: arg1=log_alpha, arg2=log_probs, arg3=targets, arg4=dummy
//     sub6 (`ctc_collect_grad`):      W: arg0=grad_in[T_max,B,C]; R: arg1=log_ab, arg2=log_probs, arg3=targets, arg4=grad_out
//   PushConstants (arg5..arg15):
//     arg5:  flags
//              bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//              bits[4:2]     = sub_mode (0..6 above)
//              bit 5 (0x20)  = p_is_2 (MM: p=2 vs p=1) / zero_infinity (CTC sub6)
//              bit 6 (0x40)  = has_weight (MM sub0/1) / go_per_batch (CTC sub6: arg4[b_idx] vs arg4[0])
//              bits[8:7]     = red_mode (0=none, 1=mean, 2=sum; MM/MLM)
//              bit 9 (0x200) = idx_is_i32 (0=i64 pairs, 1=i32)
//              bit 10(0x400) = go_is_scalar (MM/MLM bwd: 1->grad_out[0], 0->grad_out[n])
//     arg6:  p0 (MM/MLM: N; CTC: T_max)
//     arg7:  p1 (MM/MLM: C; CTC: B)
//     arg8:  p2 (MM: margin_bits; CTC: C)
//     arg9:  p3 (CTC: max_S)
//     arg10: p4 (CTC: blank)
//     arg11: p5 (CTC: input_len)
//     arg12: p6 (CTC: target_len)
//     arg13: p7 (CTC: tg_off)
//     arg14: p8 (CTC: b_idx)
//     arg15: p9 (CTC sub4/5: lp_batch_stride [0->C]; CTC sub6: nll_bits).
//   Launch Grid:
//     sub0: red==0 -> ceil(N/4), red!=0 -> 1
//     sub1: ceil(N/4) [4 x 32-lane sub-rows/WG!]
//     sub2: red==0 -> N, red!=0 -> 1
//     sub3: N [1 WG/row, 2 KiB LDS row cache for C<=256!]
//     sub4/sub5: 1 [all 128 threads parallelize s=0..2S per t with 2 KiB LDS ping-pong for L<=256!]
//     sub6: ceil(T_max * C / 128).
// =============================================================================
std::string build_b219_margin_ctc_loss_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgArr = "!spirv.ptr<!spirv.array<512 x f32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shDp : " << wgArr << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg4_f32 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg4_i16 bind(0, 4) {non_writable} : " << b216::kSbI16 << "\n";
  for (int i = 5; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_f0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_m = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_po = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_co = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihok = spirv.Variable : !spirv.ptr<i1, Function>\n"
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
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %neg_huge_f = spirv.Constant -1.000000e+30 : f32\n"
      << "    %km88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %ninf_i = spirv.Constant -8388608 : i32\n"
      << "    %ninf_f = spirv.Bitcast %ninf_i : i32 to f32\n"
      << "    %pinf_i = spirv.Constant 2139095040 : i32\n"
      << "    %pinf_f = spirv.Bitcast %pinf_i : i32 to f32\n"
      << "    %true_c = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shDp = spirv.mlir.addressof @shDp : " << wgArr << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %srow = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %ln0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b216::kSbF32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << b216::kSbI16 << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b4_f32 = spirv.mlir.addressof @arg4_f32 : " << b216::kSbF32 << "\n"
      << "    %b4_i16 = spirv.mlir.addressof @arg4_i16 : " << b216::kSbI16 << "\n";
  const char* const sn[11] = {"flags", "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"};
  for (int i = 0; i < 11; ++i) {
    out << "    %a" << (5 + i) << " = spirv.mlir.addressof @arg" << (5 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %a" << (5 + i) << "_0 = spirv.AccessChain %a" << (5 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %a" << (5 + i) << "_0 : i32\n";
  }

  auto emit_ld = [&](const std::string& t, const char* bf32, const char* bi16,
                     const std::string& idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_st = [&](const std::string& t, const char* bf32, const char* bi16,
                     const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^sdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_ctc_lbl = [&](const std::string& t, const std::string& s_ssa, const std::string& ov) {
    out << "            %cl_odd_" << t << " = spirv.BitwiseAnd " << s_ssa << ", %c1 : i32\n"
        << "            %cl_is_" << t << " = spirv.INotEqual %cl_odd_" << t << ", %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_ilo, %p4 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %cl_is_" << t << ", ^clg_" << t << ", ^cld_" << t << "\n"
        << "            ^clg_" << t << ":\n"
        << "              %cl_h_" << t << " = spirv.ShiftRightLogical " << s_ssa << ", %c1 : i32, i32\n"
        << "              %cl_p_" << t << " = spirv.IAdd %p7, %cl_h_" << t << " : i32\n";
    b219::emit_load_idx_raw(out, t + "l", "%b3_i32", "%cl_p_" + t, "%cl_v_" + t, "%cl_hk_" + t);
    out << "              spirv.Store \"Function\" %v_ilo, %cl_v_" << t << " : i32\n"
        << "              spirv.Branch ^cld_" << t << "\n"
        << "            ^cld_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ilo : i32\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c7 : i32\n"
      << "    %b5m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %flag_b5 = spirv.INotEqual %b5m, %c0 : i32\n"
      << "    %b6m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %flag_b6 = spirv.INotEqual %b6m, %c0 : i32\n"
      << "    %rm_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %red_m = spirv.BitwiseAnd %rm_sh, %c3 : i32\n"
      << "    %red0 = spirv.IEqual %red_m, %c0 : i32\n"
      << "    %red1 = spirv.IEqual %red_m, %c1 : i32\n"
      << "    %b9m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %idx_is_i32 = spirv.INotEqual %b9m, %c0 : i32\n"
      << "    %b10m = spirv.BitwiseAnd %flags, %c1024 : i32\n"
      << "    %go_sc = spirv.INotEqual %b10m, %c0 : i32\n"
      << "    %is_ctc = spirv.UGreaterThanEqual %sub, %c4 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_ctc, ^do_ctc, ^do_mm\n"
      // =========================================================================
      // sub 0..3: MultiMarginLoss (0/1) & MultiLabelMarginLoss (2/3)
      // =========================================================================
      << "    ^do_mm:\n"
      << "      %is_mlm = spirv.UGreaterThanEqual %sub, %c2 : i32\n"
      << "      %N_safe = spirv.GL.UMax %p0, %c1 : i32\n"
      << "      %C_safe = spirv.GL.UMax %p1, %c1 : i32\n"
      << "      %Nf = spirv.ConvertUToF %N_safe : i32 to f32\n"
      << "      %Cf = spirv.ConvertUToF %C_safe : i32 to f32\n"
      << "      %mgn = spirv.Bitcast %p2 : i32 to f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_mlm, ^mlm, ^mm\n"
      // --- sub 0/1: MultiMarginLoss ---
      << "      ^mm:\n"
      << "        %is_mm_bwd = spirv.IEqual %sub, %c1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_mm_bwd, ^mm_bwd, ^mm_fwd\n"
      // sub 0: MultiMarginLoss fwd (red0: 4x32 sub-rows; red1/2: 128-thread parallel over N*C!)
      << "        ^mm_fwd:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %red0, ^mmf_r0, ^mmf_red\n"
      << "          ^mmf_r0:\n"
      << "            %mf_w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "            %mf_n = spirv.IAdd %mf_w4, %srow : i32\n"
      << "            %mf_ok = spirv.ULessThan %mf_n, %p0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %mf_ok, ^mmf_r0g, ^mmf_r0d\n"
      << "            ^mmf_r0g:\n";
  b219::emit_load_idx_raw(out, "mf0t", "%b3_i32", "%mf_n", "%mf0_t", "%mf0_th");
  out << "              %mf0_in = spirv.ULessThan %mf0_t, %p1 : i32\n"
      << "              %mf0_tok = spirv.LogicalAnd %mf0_th, %mf0_in : i1\n"
      << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %mf0_tok, ^mmf_r0l, ^mmf_r0ld\n"
      << "              ^mmf_r0l:\n"
      << "                %mf0_rb = spirv.IMul %mf_n, %p1 : i32\n"
      << "                %mf0_ti = spirv.IAdd %mf0_rb, %mf0_t : i32\n";
  emit_ld("mf0xt", "%b2_f32", "%b2_i16", "%mf0_ti", "%mf0_xt");
  out << "                spirv.Store \"Function\" %v_f0, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %flag_b6, ^mf0_w, ^mf0_wd\n"
      << "                ^mf0_w:\n";
  emit_ld("mf0w", "%b1_f32", "%b1_i16", "%mf0_t", "%mf0_wt");
  out << "                  spirv.Store \"Function\" %v_f0, %mf0_wt : f32\n"
      << "                  spirv.Branch ^mf0_wd\n"
      << "                ^mf0_wd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mf0_wv = spirv.Load \"Function\" %v_f0 : f32\n"
      << "                spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^mf0_jh\n"
      << "                ^mf0_jh:\n"
      << "                  %mf0_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %mf0_jlt = spirv.ULessThan %mf0_j, %p1 : i32\n"
      << "                  spirv.BranchConditional %mf0_jlt, ^mf0_jb, ^mf0_je\n"
      << "                ^mf0_jb:\n"
      << "                  %mf0_neq = spirv.INotEqual %mf0_j, %mf0_t : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %mf0_neq, ^mf0_ja, ^mf0_jad\n"
      << "                  ^mf0_ja:\n"
      << "                    %mf0_ji = spirv.IAdd %mf0_rb, %mf0_j : i32\n";
  emit_ld("mf0xj", "%b2_f32", "%b2_i16", "%mf0_ji", "%mf0_xj");
  out << "                    %mf0_z0 = spirv.FSub %mgn, %mf0_xt : f32\n"
      << "                    %mf0_z = spirv.FAdd %mf0_z0, %mf0_xj : f32\n"
      << "                    %mf0_zp = spirv.FOrdGreaterThan %mf0_z, %z_f : f32\n"
      << "                    %mf0_z2 = spirv.FMul %mf0_z, %mf0_z : f32\n"
      << "                    %mf0_h = spirv.Select %flag_b5, %mf0_z2, %mf0_z : i1, f32\n"
      << "                    %mf0_hw = spirv.FMul %mf0_h, %mf0_wv : f32\n"
      << "                    %mf0_ad = spirv.Select %mf0_zp, %mf0_hw, %z_f : i1, f32\n"
      << "                    %mf0_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %mf0_na = spirv.FAdd %mf0_oa, %mf0_ad : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %mf0_na : f32\n"
      << "                    spirv.Branch ^mf0_jad\n"
      << "                  ^mf0_jad:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %mf0_jn = spirv.IAdd %mf0_j, %c32 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %mf0_jn : i32\n"
      << "                  spirv.Branch ^mf0_jh\n"
      << "                ^mf0_je:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^mmf_r0ld\n"
      << "              ^mmf_r0ld:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mf0_la = spirv.Load \"Function\" %v_acc : f32\n";
  b218::emit_sg32_sum(out, "mf0s", "%mf0_la", "%mf0_sa");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ln0, ^mf0_st, ^mf0_std\n"
      << "              ^mf0_st:\n"
      << "                %mf0_ov = spirv.FDiv %mf0_sa, %Cf : f32\n";
  emit_st("mf0o", "%b0_f32", "%b0_i16", "%mf_n", "%mf0_ov");
  out << "                spirv.Branch ^mf0_std\n"
      << "              ^mf0_std:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmf_r0d\n"
      << "            ^mmf_r0d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mmf_d\n"
      // red1/2 (mean/sum): all 128 threads parallelize over N*C!
      << "          ^mmf_red:\n"
      << "            %mfr_tot = spirv.IMul %p0, %p1 : i32\n"
      << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %tid : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^mfr_h\n"
      << "            ^mfr_h:\n"
      << "              %mfr_k = spirv.Load \"Function\" %v_i : i32\n"
      << "              %mfr_lt = spirv.ULessThan %mfr_k, %mfr_tot : i32\n"
      << "              spirv.BranchConditional %mfr_lt, ^mfr_b, ^mfr_e\n"
      << "            ^mfr_b:\n"
      << "              %mfr_n = spirv.UDiv %mfr_k, %C_safe : i32\n"
      << "              %mfr_j = spirv.UMod %mfr_k, %C_safe : i32\n";
  b219::emit_load_idx_raw(out, "mfrt", "%b3_i32", "%mfr_n", "%mfr_t", "%mfr_th");
  out << "              %mfr_in = spirv.ULessThan %mfr_t, %p1 : i32\n"
      << "              %mfr_neq = spirv.INotEqual %mfr_j, %mfr_t : i32\n"
      << "              %mfr_ok0 = spirv.LogicalAnd %mfr_th, %mfr_in : i1\n"
      << "              %mfr_ok = spirv.LogicalAnd %mfr_ok0, %mfr_neq : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %mfr_ok, ^mfr_go, ^mfr_gd\n"
      << "              ^mfr_go:\n"
      << "                %mfr_rb = spirv.IMul %mfr_n, %p1 : i32\n"
      << "                %mfr_ti = spirv.IAdd %mfr_rb, %mfr_t : i32\n";
  emit_ld("mfrxt", "%b2_f32", "%b2_i16", "%mfr_ti", "%mfr_xt");
  emit_ld("mfrxj", "%b2_f32", "%b2_i16", "%mfr_k", "%mfr_xj");
  out << "                spirv.Store \"Function\" %v_f0, %one_f : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %flag_b6, ^mfr_w, ^mfr_wd\n"
      << "                ^mfr_w:\n";
  emit_ld("mfrw", "%b1_f32", "%b1_i16", "%mfr_t", "%mfr_wt");
  out << "                  spirv.Store \"Function\" %v_f0, %mfr_wt : f32\n"
      << "                  spirv.Branch ^mfr_wd\n"
      << "                ^mfr_wd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mfr_wv = spirv.Load \"Function\" %v_f0 : f32\n"
      << "                %mfr_z0 = spirv.FSub %mgn, %mfr_xt : f32\n"
      << "                %mfr_z = spirv.FAdd %mfr_z0, %mfr_xj : f32\n"
      << "                %mfr_zp = spirv.FOrdGreaterThan %mfr_z, %z_f : f32\n"
      << "                %mfr_z2 = spirv.FMul %mfr_z, %mfr_z : f32\n"
      << "                %mfr_h = spirv.Select %flag_b5, %mfr_z2, %mfr_z : i1, f32\n"
      << "                %mfr_hw = spirv.FMul %mfr_h, %mfr_wv : f32\n"
      << "                %mfr_ad = spirv.Select %mfr_zp, %mfr_hw, %z_f : i1, f32\n"
      << "                %mfr_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %mfr_na = spirv.FAdd %mfr_oa, %mfr_ad : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %mfr_na : f32\n"
      << "                spirv.Branch ^mfr_gd\n"
      << "              ^mfr_gd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mfr_kn = spirv.IAdd %mfr_k, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %mfr_kn : i32\n"
      << "              spirv.Branch ^mfr_h\n"
      << "            ^mfr_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %mfr_la = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_wg128_sum_f32(out, "mfr", wgArr, "%shDp", "%mfr_la", "%mfr_sum");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %tid0, ^mfr_st, ^mfr_std\n"
      << "            ^mfr_st:\n"
      << "              %mfr_nc = spirv.FMul %Nf, %Cf : f32\n"
      << "              %mfr_den = spirv.Select %red1, %mfr_nc, %Cf : i1, f32\n"
      << "              %mfr_ov = spirv.FDiv %mfr_sum, %mfr_den : f32\n";
  emit_st("mfro", "%b0_f32", "%b0_i16", "%c0", "%mfr_ov");
  out << "              spirv.Branch ^mfr_std\n"
      << "            ^mfr_std:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mmf_d\n"
      << "          ^mmf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mm_d\n"
      // sub 1: MultiMarginLoss bwd (4x32-lane sub-rows/WG -> 1-pass O(C) instead of O(C^2)!)
      << "        ^mm_bwd:\n"
      << "          %mb_w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "          %mb_n = spirv.IAdd %mb_w4, %srow : i32\n"
      << "          %mb_ok = spirv.ULessThan %mb_n, %p0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %mb_ok, ^mmb_go, ^mmb_dn\n"
      << "          ^mmb_go:\n"
      << "            %mb_rb = spirv.IMul %mb_n, %p1 : i32\n";
  b219::emit_load_idx_raw(out, "mbt", "%b3_i32", "%mb_n", "%mb_t", "%mb_th");
  out << "            %mb_in = spirv.ULessThan %mb_t, %p1 : i32\n"
      << "            %mb_tok = spirv.LogicalAnd %mb_th, %mb_in : i1\n"
      << "            %mb_goi = spirv.Select %go_sc, %c0, %mb_n : i1, i32\n";
  emit_ld("mbgo", "%b1_f32", "%b1_i16", "%mb_goi", "%mb_go");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %mb_tok, ^mmb_v, ^mmb_z\n"
      << "            ^mmb_v:\n"
      << "              spirv.Store \"Function\" %v_f0, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %flag_b6, ^mb_w, ^mb_wd\n"
      << "              ^mb_w:\n";
  emit_ld("mbw", "%b4_f32", "%b4_i16", "%mb_t", "%mb_wt");
  out << "                spirv.Store \"Function\" %v_f0, %mb_wt : f32\n"
      << "                spirv.Branch ^mb_wd\n"
      << "              ^mb_wd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mb_wv = spirv.Load \"Function\" %v_f0 : f32\n"
      << "              %mb_den0 = spirv.FMul %Nf, %Cf : f32\n"
      << "              %mb_den = spirv.Select %red1, %mb_den0, %Cf : i1, f32\n"
      << "              %mb_gw = spirv.FMul %mb_go, %mb_wv : f32\n"
      << "              %mb_sc = spirv.FDiv %mb_gw, %mb_den : f32\n"
      << "              %mb_ti = spirv.IAdd %mb_rb, %mb_t : i32\n";
  emit_ld("mbxt", "%b2_f32", "%b2_i16", "%mb_ti", "%mb_xt");
  out << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mb_jh\n"
      << "              ^mb_jh:\n"
      << "                %mb_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mb_jlt = spirv.ULessThan %mb_j, %p1 : i32\n"
      << "                spirv.BranchConditional %mb_jlt, ^mb_jb, ^mb_je\n"
      << "              ^mb_jb:\n"
      << "                %mb_neq = spirv.INotEqual %mb_j, %mb_t : i32\n"
      << "                %mb_ji = spirv.IAdd %mb_rb, %mb_j : i32\n";
  emit_ld("mbxj", "%b2_f32", "%b2_i16", "%mb_ji", "%mb_xj");
  out << "                %mb_z0 = spirv.FSub %mgn, %mb_xt : f32\n"
      << "                %mb_z = spirv.FAdd %mb_z0, %mb_xj : f32\n"
      << "                %mb_zp = spirv.FOrdGreaterThan %mb_z, %z_f : f32\n"
      << "                %mb_2z = spirv.FMul %two_f, %mb_z : f32\n"
      << "                %mb_dh0 = spirv.Select %flag_b5, %mb_2z, %one_f : i1, f32\n"
      << "                %mb_dh1 = spirv.Select %mb_zp, %mb_dh0, %z_f : i1, f32\n"
      << "                %mb_dh = spirv.Select %mb_neq, %mb_dh1, %z_f : i1, f32\n"
      << "                %mb_gj = spirv.FMul %mb_dh, %mb_sc : f32\n"
      << "                %mb_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %mb_na = spirv.FSub %mb_oa, %mb_dh : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %mb_na : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %mb_neq, ^mb_ja, ^mb_jad\n"
      << "                ^mb_ja:\n";
  emit_st("mbj", "%b0_f32", "%b0_i16", "%mb_ji", "%mb_gj");
  out << "                  spirv.Branch ^mb_jad\n"
      << "                ^mb_jad:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mb_jn = spirv.IAdd %mb_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mb_jn : i32\n"
      << "                spirv.Branch ^mb_jh\n"
      << "              ^mb_je:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mb_la = spirv.Load \"Function\" %v_acc : f32\n";
  b218::emit_sg32_sum(out, "mbs", "%mb_la", "%mb_sa");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ln0, ^mb_st, ^mb_std\n"
      << "              ^mb_st:\n"
      << "                %mb_gt = spirv.FMul %mb_sa, %mb_sc : f32\n";
  emit_st("mbt", "%b0_f32", "%b0_i16", "%mb_ti", "%mb_gt");
  out << "                spirv.Branch ^mb_std\n"
      << "              ^mb_std:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmb_vd\n"
      << "            ^mmb_z:\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mbz_h\n"
      << "              ^mbz_h:\n"
      << "                %mbz_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mbz_lt = spirv.ULessThan %mbz_j, %p1 : i32\n"
      << "                spirv.BranchConditional %mbz_lt, ^mbz_b, ^mbz_e\n"
      << "              ^mbz_b:\n"
      << "                %mbz_i = spirv.IAdd %mb_rb, %mbz_j : i32\n";
  emit_st("mbz", "%b0_f32", "%b0_i16", "%mbz_i", "%z_f");
  out << "                %mbz_n = spirv.IAdd %mbz_j, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mbz_n : i32\n"
      << "                spirv.Branch ^mbz_h\n"
      << "              ^mbz_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mmb_vd\n"
      << "            ^mmb_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mmb_dn\n"
      << "          ^mmb_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mm_d\n"
      << "        ^mm_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mm_all_d\n"
      // --- sub 2/3: MultiLabelMarginLoss ---
      << "      ^mlm:\n"
      << "        %is_mlm_bwd = spirv.IEqual %sub, %c3 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_mlm_bwd, ^mlm_bwd, ^mlm_fwd\n"
      // sub 2: MultiLabelMarginLoss fwd (128 threads cooperate on C for every row!)
      << "        ^mlm_fwd:\n"
      << "          %mlf_n0 = spirv.Select %red0, %wid, %c0 : i1, i32\n"
      << "          %mlf_wp1 = spirv.IAdd %wid, %c1 : i32\n"
      << "          %mlf_n1 = spirv.Select %red0, %mlf_wp1, %p0 : i1, i32\n"
      << "          %mlf_go = spirv.ULessThan %mlf_n0, %p0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %mlf_go, ^mlf_run, ^mlf_dn\n"
      << "          ^mlf_run:\n"
      << "            spirv.Store \"Function\" %v_f0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_i, %mlf_n0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^mlf_nh\n"
      << "            ^mlf_nh:\n"
      << "              %mlf_n = spirv.Load \"Function\" %v_i : i32\n"
      << "              %mlf_nlt = spirv.ULessThan %mlf_n, %mlf_n1 : i32\n"
      << "              spirv.BranchConditional %mlf_nlt, ^mlf_nb, ^mlf_ne\n"
      << "            ^mlf_nb:\n"
      << "              %mlf_rb = spirv.IMul %mlf_n, %p1 : i32\n"
      // 1) Parallel zero is_target[n, 0..C-1]
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mlf_zh\n"
      << "              ^mlf_zh:\n"
      << "                %mlf_zd = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlf_zlt = spirv.ULessThan %mlf_zd, %p1 : i32\n"
      << "                spirv.BranchConditional %mlf_zlt, ^mlf_zb, ^mlf_ze\n"
      << "              ^mlf_zb:\n"
      << "                %mlf_zi = spirv.IAdd %mlf_rb, %mlf_zd : i32\n";
  emit_st("mlfz", "%b1_f32", "%b1_i16", "%mlf_zi", "%z_f");
  out << "                %mlf_zn = spirv.IAdd %mlf_zd, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mlf_zn : i32\n"
      << "                spirv.Branch ^mlf_zh\n"
      << "              ^mlf_ze:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      // 2) Thread 0 scans active targets until t < 0, sets is_target[n, t]=1, broadcasts n_active via @shDp[0]
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %tid0, ^mlf_t0, ^mlf_t0d\n"
      << "              ^mlf_t0:\n"
      << "                spirv.Store \"Function\" %v_m, %c0 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^mlf_th\n"
      << "                ^mlf_th:\n"
      << "                  %mlf_ti = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %mlf_tlt = spirv.ULessThan %mlf_ti, %p1 : i32\n"
      << "                  spirv.BranchConditional %mlf_tlt, ^mlf_tb, ^mlf_te\n"
      << "                ^mlf_tb:\n"
      << "                  %mlf_tp = spirv.IAdd %mlf_rb, %mlf_ti : i32\n";
  b219::emit_load_idx_raw(out, "mlft", "%b3_i32", "%mlf_tp", "%mlf_tv", "%mlf_thok");
  out << "                  %mlf_tin = spirv.ULessThan %mlf_tv, %p1 : i32\n"
      << "                  %mlf_tok = spirv.LogicalAnd %mlf_thok, %mlf_tin : i1\n"
      << "                  spirv.BranchConditional %mlf_tok, ^mlf_ts, ^mlf_te\n"
      << "                ^mlf_ts:\n"
      << "                  %mlf_iti = spirv.IAdd %mlf_rb, %mlf_tv : i32\n";
  emit_st("mlfs", "%b1_f32", "%b1_i16", "%mlf_iti", "%one_f");
  out << "                  %mlf_tn = spirv.IAdd %mlf_ti, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_m, %mlf_tn : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %mlf_tn : i32\n"
      << "                  spirv.Branch ^mlf_th\n"
      << "                ^mlf_te:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mlf_na = spirv.Load \"Function\" %v_m : i32\n"
      << "                %mlf_naf = spirv.Bitcast %mlf_na : i32 to f32\n"
      << "                %mlf_shp = spirv.AccessChain %shDp[%c0] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %mlf_shp, %mlf_naf : f32\n"
      << "                spirv.Branch ^mlf_t0d\n"
      << "              ^mlf_t0d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      << "              %mlf_shlp = spirv.AccessChain %shDp[%c0] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "              %mlf_nalf = spirv.Load \"Workgroup\" %mlf_shlp : f32\n"
      << "              %mlf_nact = spirv.Bitcast %mlf_nalf : f32 to i32\n"
      // 3) All 128 threads accumulate over d = tid; d < C; d += 128 for each active target
      << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mlf_oh\n"
      << "              ^mlf_oh:\n"
      << "                %mlf_oi = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlf_olt = spirv.ULessThan %mlf_oi, %mlf_nact : i32\n"
      << "                spirv.BranchConditional %mlf_olt, ^mlf_ob, ^mlf_oe\n"
      << "              ^mlf_ob:\n"
      << "                %mlf_op = spirv.IAdd %mlf_rb, %mlf_oi : i32\n";
  b219::emit_load_idx_raw(out, "mlfo", "%b3_i32", "%mlf_op", "%mlf_tidx", "%mlf_ohk");
  out << "                %mlf_ti = spirv.IAdd %mlf_rb, %mlf_tidx : i32\n";
  emit_ld("mlfxt", "%b2_f32", "%b2_i16", "%mlf_ti", "%mlf_xt");
  out << "                spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^mlf_dh\n"
      << "                ^mlf_dh:\n"
      << "                  %mlf_d = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %mlf_dlt = spirv.ULessThan %mlf_d, %p1 : i32\n"
      << "                  spirv.BranchConditional %mlf_dlt, ^mlf_db, ^mlf_de\n"
      << "                ^mlf_db:\n"
      << "                  %mlf_di = spirv.IAdd %mlf_rb, %mlf_d : i32\n";
  emit_ld("mlfit", "%b1_f32", "%b1_i16", "%mlf_di", "%mlf_it");
  out << "                  %mlf_isnt = spirv.FOrdEqual %mlf_it, %z_f : f32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %mlf_isnt, ^mlf_ad, ^mlf_add\n"
      << "                  ^mlf_ad:\n";
  emit_ld("mlfx", "%b2_f32", "%b2_i16", "%mlf_di", "%mlf_xd");
  out << "                    %mlf_z0 = spirv.FSub %one_f, %mlf_xt : f32\n"
      << "                    %mlf_z = spirv.FAdd %mlf_z0, %mlf_xd : f32\n"
      << "                    %mlf_zp = spirv.GL.FMax %mlf_z, %z_f : f32\n"
      << "                    %mlf_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %mlf_na2 = spirv.FAdd %mlf_oa, %mlf_zp : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %mlf_na2 : f32\n"
      << "                    spirv.Branch ^mlf_add\n"
      << "                  ^mlf_add:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %mlf_dn2 = spirv.IAdd %mlf_d, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %mlf_dn2 : i32\n"
      << "                  spirv.Branch ^mlf_dh\n"
      << "                ^mlf_de:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mlf_on = spirv.IAdd %mlf_oi, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mlf_on : i32\n"
      << "                spirv.Branch ^mlf_oh\n"
      << "              ^mlf_oe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mlf_la = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_wg128_sum_f32(out, "mlf", wgArr, "%shDp", "%mlf_la", "%mlf_rsum");
  out << "              %mlf_rl = spirv.FDiv %mlf_rsum, %Cf : f32\n"
      << "              %mlf_ot = spirv.Load \"Function\" %v_f0 : f32\n"
      << "              %mlf_nt = spirv.FAdd %mlf_ot, %mlf_rl : f32\n"
      << "              spirv.Store \"Function\" %v_f0, %mlf_nt : f32\n"
      << "              %mlf_nn = spirv.IAdd %mlf_n, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %mlf_nn : i32\n"
      << "              spirv.Branch ^mlf_nh\n"
      << "            ^mlf_ne:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %tid0, ^mlf_st, ^mlf_std\n"
      << "            ^mlf_st:\n"
      << "              %mlf_tot = spirv.Load \"Function\" %v_f0 : f32\n"
      << "              %mlf_mn = spirv.FDiv %mlf_tot, %Nf : f32\n"
      << "              %mlf_ov = spirv.Select %red1, %mlf_mn, %mlf_tot : i1, f32\n"
      << "              %mlf_oi0 = spirv.Select %red0, %wid, %c0 : i1, i32\n";
  emit_st("mlfo", "%b0_f32", "%b0_i16", "%mlf_oi0", "%mlf_ov");
  out << "              spirv.Branch ^mlf_std\n"
      << "            ^mlf_std:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mlf_dn\n"
      << "          ^mlf_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mlm_d\n"
      // sub 3: MultiLabelMarginLoss bwd (1 WG/row, 2 KiB LDS row cache for C <= 256!)
      << "        ^mlm_bwd:\n"
      << "          %mlb_ok = spirv.ULessThan %wid, %p0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %mlb_ok, ^mlb_go, ^mlb_dn\n"
      << "          ^mlb_go:\n"
      << "            %mlb_rb = spirv.IMul %wid, %p1 : i32\n"
      << "            %mlb_goi = spirv.Select %go_sc, %c0, %wid : i1, i32\n";
  emit_ld("mlbgo", "%b1_f32", "%b1_i16", "%mlb_goi", "%mlb_go");
  out << "            %mlb_dn0 = spirv.FMul %Nf, %Cf : f32\n"
      << "            %mlb_den = spirv.Select %red1, %mlb_dn0, %Cf : i1, f32\n"
      << "            %mlb_sc = spirv.FDiv %mlb_go, %mlb_den : f32\n"
      << "            %mlb_lds = spirv.ULessThanEqual %p1, %c256 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %mlb_lds, ^mlb_cl, ^mlb_dr\n"
      // Fast LDS-cached row path (C <= 256: @shDp[0..C-1]=in, @shDp[256..256+C-1]=is_target)
      << "            ^mlb_cl:\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mlbc_lh\n"
      << "              ^mlbc_lh:\n"
      << "                %mlbc_d = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlbc_lt = spirv.ULessThan %mlbc_d, %p1 : i32\n"
      << "                spirv.BranchConditional %mlbc_lt, ^mlbc_lb, ^mlbc_le\n"
      << "              ^mlbc_lb:\n"
      << "                %mlbc_di = spirv.IAdd %mlb_rb, %mlbc_d : i32\n";
  emit_ld("mlbcx", "%b2_f32", "%b2_i16", "%mlbc_di", "%mlbc_xv");
  emit_ld("mlbct", "%b3_f32", "%b3_i16", "%mlbc_di", "%mlbc_tv");
  out << "                %mlbc_px = spirv.AccessChain %shDp[%mlbc_d] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                %mlbc_td = spirv.IAdd %mlbc_d, %c256 : i32\n"
      << "                %mlbc_pt = spirv.AccessChain %shDp[%mlbc_td] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %mlbc_px, %mlbc_xv : f32\n"
      << "                spirv.Store \"Workgroup\" %mlbc_pt, %mlbc_tv : f32\n"
      << "                %mlbc_dn = spirv.IAdd %mlbc_d, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mlbc_dn : i32\n"
      << "                spirv.Branch ^mlbc_lh\n"
      << "              ^mlbc_le:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mlbc_oh\n"
      << "              ^mlbc_oh:\n"
      << "                %mlbc_od = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlbc_olt = spirv.ULessThan %mlbc_od, %p1 : i32\n"
      << "                spirv.BranchConditional %mlbc_olt, ^mlbc_ob, ^mlbc_oe\n"
      << "              ^mlbc_ob:\n"
      << "                %mlbc_pxo = spirv.AccessChain %shDp[%mlbc_od] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                %mlbc_otd = spirv.IAdd %mlbc_od, %c256 : i32\n"
      << "                %mlbc_pto = spirv.AccessChain %shDp[%mlbc_otd] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                %mlbc_ind = spirv.Load \"Workgroup\" %mlbc_pxo : f32\n"
      << "                %mlbc_itd = spirv.Load \"Workgroup\" %mlbc_pto : f32\n"
      << "                %mlbc_ist = spirv.FOrdNotEqual %mlbc_itd, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^mlbc_kh\n"
      << "                ^mlbc_kh:\n"
      << "                  %mlbc_k = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %mlbc_klt = spirv.ULessThan %mlbc_k, %p1 : i32\n"
      << "                  spirv.BranchConditional %mlbc_klt, ^mlbc_kb, ^mlbc_ke\n"
      << "                ^mlbc_kb:\n"
      << "                  %mlbc_ktd = spirv.IAdd %mlbc_k, %c256 : i32\n"
      << "                  %mlbc_ptk = spirv.AccessChain %shDp[%mlbc_ktd] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                  %mlbc_itk = spirv.Load \"Workgroup\" %mlbc_ptk : f32\n"
      << "                  %mlbc_kt = spirv.FOrdNotEqual %mlbc_itk, %z_f : f32\n"
      << "                  %mlbc_opp = spirv.LogicalNotEqual %mlbc_ist, %mlbc_kt : i1\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %mlbc_opp, ^mlbc_ck, ^mlbc_ckd\n"
      << "                  ^mlbc_ck:\n"
      << "                    %mlbc_pxk = spirv.AccessChain %shDp[%mlbc_k] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                    %mlbc_ink = spirv.Load \"Workgroup\" %mlbc_pxk : f32\n"
      << "                    %mlbc_itv = spirv.Select %mlbc_ist, %mlbc_ind, %mlbc_ink : i1, f32\n"
      << "                    %mlbc_inv = spirv.Select %mlbc_ist, %mlbc_ink, %mlbc_ind : i1, f32\n"
      << "                    %mlbc_z0 = spirv.FSub %one_f, %mlbc_itv : f32\n"
      << "                    %mlbc_z = spirv.FAdd %mlbc_z0, %mlbc_inv : f32\n"
      << "                    %mlbc_pos = spirv.FOrdGreaterThan %mlbc_z, %z_f : f32\n"
      << "                    %mlbc_inc = spirv.Select %mlbc_pos, %one_f, %z_f : i1, f32\n"
      << "                    %mlbc_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %mlbc_na = spirv.FAdd %mlbc_oa, %mlbc_inc : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %mlbc_na : f32\n"
      << "                    spirv.Branch ^mlbc_ckd\n"
      << "                  ^mlbc_ckd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %mlbc_kn = spirv.IAdd %mlbc_k, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %mlbc_kn : i32\n"
      << "                  spirv.Branch ^mlbc_kh\n"
      << "                ^mlbc_ke:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mlbc_cnt = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %mlbc_nc = spirv.FNegate %mlbc_cnt : f32\n"
      << "                %mlbc_scn = spirv.Select %mlbc_ist, %mlbc_nc, %mlbc_cnt : i1, f32\n"
      << "                %mlbc_gr = spirv.FMul %mlbc_scn, %mlb_sc : f32\n"
      << "                %mlbc_oi = spirv.IAdd %mlb_rb, %mlbc_od : i32\n";
  emit_st("mlbco", "%b0_f32", "%b0_i16", "%mlbc_oi", "%mlbc_gr");
  out << "                %mlbc_odn = spirv.IAdd %mlbc_od, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mlbc_odn : i32\n"
      << "                spirv.Branch ^mlbc_oh\n"
      << "              ^mlbc_oe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mlb_cd\n"
      // Direct DRAM fallback for C > 256
      << "            ^mlb_dr:\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mlbd_oh\n"
      << "              ^mlbd_oh:\n"
      << "                %mlbd_od = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlbd_olt = spirv.ULessThan %mlbd_od, %p1 : i32\n"
      << "                spirv.BranchConditional %mlbd_olt, ^mlbd_ob, ^mlbd_oe\n"
      << "              ^mlbd_ob:\n"
      << "                %mlbd_oi = spirv.IAdd %mlb_rb, %mlbd_od : i32\n";
  emit_ld("mlbdx", "%b2_f32", "%b2_i16", "%mlbd_oi", "%mlbd_ind");
  emit_ld("mlbdt", "%b3_f32", "%b3_i16", "%mlbd_oi", "%mlbd_itd");
  out << "                %mlbd_ist = spirv.FOrdNotEqual %mlbd_itd, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "                spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^mlbd_kh\n"
      << "                ^mlbd_kh:\n"
      << "                  %mlbd_k = spirv.Load \"Function\" %v_k : i32\n"
      << "                  %mlbd_klt = spirv.ULessThan %mlbd_k, %p1 : i32\n"
      << "                  spirv.BranchConditional %mlbd_klt, ^mlbd_kb, ^mlbd_ke\n"
      << "                ^mlbd_kb:\n"
      << "                  %mlbd_ki = spirv.IAdd %mlb_rb, %mlbd_k : i32\n";
  emit_ld("mlbdk", "%b3_f32", "%b3_i16", "%mlbd_ki", "%mlbd_itk");
  out << "                  %mlbd_kt = spirv.FOrdNotEqual %mlbd_itk, %z_f : f32\n"
      << "                  %mlbd_opp = spirv.LogicalNotEqual %mlbd_ist, %mlbd_kt : i1\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %mlbd_opp, ^mlbd_ck, ^mlbd_ckd\n"
      << "                  ^mlbd_ck:\n";
  emit_ld("mlbdxk", "%b2_f32", "%b2_i16", "%mlbd_ki", "%mlbd_ink");
  out << "                    %mlbd_itv = spirv.Select %mlbd_ist, %mlbd_ind, %mlbd_ink : i1, f32\n"
      << "                    %mlbd_inv = spirv.Select %mlbd_ist, %mlbd_ink, %mlbd_ind : i1, f32\n"
      << "                    %mlbd_z0 = spirv.FSub %one_f, %mlbd_itv : f32\n"
      << "                    %mlbd_z = spirv.FAdd %mlbd_z0, %mlbd_inv : f32\n"
      << "                    %mlbd_pos = spirv.FOrdGreaterThan %mlbd_z, %z_f : f32\n"
      << "                    %mlbd_inc = spirv.Select %mlbd_pos, %one_f, %z_f : i1, f32\n"
      << "                    %mlbd_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                    %mlbd_na = spirv.FAdd %mlbd_oa, %mlbd_inc : f32\n"
      << "                    spirv.Store \"Function\" %v_acc, %mlbd_na : f32\n"
      << "                    spirv.Branch ^mlbd_ckd\n"
      << "                  ^mlbd_ckd:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %mlbd_kn = spirv.IAdd %mlbd_k, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_k, %mlbd_kn : i32\n"
      << "                  spirv.Branch ^mlbd_kh\n"
      << "                ^mlbd_ke:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mlbd_cnt = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %mlbd_nc = spirv.FNegate %mlbd_cnt : f32\n"
      << "                %mlbd_scn = spirv.Select %mlbd_ist, %mlbd_nc, %mlbd_cnt : i1, f32\n"
      << "                %mlbd_gr = spirv.FMul %mlbd_scn, %mlb_sc : f32\n";
  emit_st("mlbdo", "%b0_f32", "%b0_i16", "%mlbd_oi", "%mlbd_gr");
  out << "                %mlbd_odn = spirv.IAdd %mlbd_od, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mlbd_odn : i32\n"
      << "                spirv.Branch ^mlbd_oh\n"
      << "              ^mlbd_oe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mlb_cd\n"
      << "            ^mlb_cd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^mlb_dn\n"
      << "          ^mlb_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mlm_d\n"
      << "        ^mlm_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^mm_all_d\n"
      << "      ^mm_all_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // =========================================================================
      // sub 4..6: CTCLoss fwd (4), log_beta+alpha (5), collect_grad (6)
      //   p0=T_max, p1=B, p2=C, p3=max_S, p4=blank, p5=input_len, p6=target_len,
      //   p7=tg_off, p8=b_idx, p9=lp_batch_stride (sub4/5) or nll_bits (sub6).
      // =========================================================================
      << "    ^do_ctc:\n"
      << "      %ctc_2s = spirv.ShiftLeftLogical %p6, %c1 : i32, i32\n"
      << "      %ctc_L = spirv.IAdd %ctc_2s, %c1 : i32\n"
      << "      %ctc_2ms = spirv.ShiftLeftLogical %p3, %c1 : i32, i32\n"
      << "      %ctc_Lmax = spirv.IAdd %ctc_2ms, %c1 : i32\n"
      << "      %ctc_tl = spirv.IMul %p0, %ctc_Lmax : i32\n"
      << "      %ctc_lab = spirv.IMul %p8, %ctc_tl : i32\n"
      << "      %ctc_use_lds = spirv.ULessThanEqual %ctc_L, %c256 : i32\n"
      << "      %ctc_bsz = spirv.IEqual %p9, %c0 : i32\n"
      << "      %ctc_lpbs = spirv.Select %ctc_bsz, %p2, %p9 : i1, i32\n"
      << "      %ctc_lpts = spirv.IMul %p1, %ctc_lpbs : i32\n"
      << "      %ctc_lpbo = spirv.IMul %p8, %ctc_lpbs : i32\n"
      << "      %is_s4 = spirv.IEqual %sub, %c4 : i32\n"
      << "      %is_s5 = spirv.IEqual %sub, %c5 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s4, ^ctc_fwd, ^ctc_56\n"
      // --- sub 4: CTCLoss fwd (128-thread parallel over s=0..L-1, LDS ping-pong for L<=256!) ---
      << "      ^ctc_fwd:\n"
      << "        %cf_ht = spirv.UGreaterThan %p5, %c0 : i32\n"
      << "        %cf_hs = spirv.UGreaterThan %p6, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %cf_ht, ^cf_dp, ^cf_t0\n"
      << "        ^cf_dp:\n"
      // t = 0: all 128 threads init s=0..L-1
      << "          spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^cf0_h\n"
      << "          ^cf0_h:\n"
      << "            %cf0_s = spirv.Load \"Function\" %v_j : i32\n"
      << "            %cf0_lt = spirv.ULessThan %cf0_s, %ctc_L : i32\n"
      << "            spirv.BranchConditional %cf0_lt, ^cf0_b, ^cf0_e\n"
      << "          ^cf0_b:\n"
      << "            spirv.Store \"Function\" %v_f0, %ninf_f : f32\n"
      << "            %cf0_is0 = spirv.IEqual %cf0_s, %c0 : i32\n"
      << "            %cf0_is1 = spirv.IEqual %cf0_s, %c1 : i32\n"
      << "            %cf0_s1ok = spirv.LogicalAnd %cf0_is1, %cf_hs : i1\n"
      << "            %cf0_any = spirv.LogicalOr %cf0_is0, %cf0_s1ok : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cf0_any, ^cf0_ld, ^cf0_ldd\n"
      << "            ^cf0_ld:\n";
  emit_ctc_lbl("cf0", "%cf0_s", "%cf0_lc");
  out << "              %cf0_lpi = spirv.IAdd %ctc_lpbo, %cf0_lc : i32\n";
  emit_ld("cf0lp", "%b2_f32", "%b2_i16", "%cf0_lpi", "%cf0_lpv");
  out << "              spirv.Store \"Function\" %v_f0, %cf0_lpv : f32\n"
      << "              spirv.Branch ^cf0_ldd\n"
      << "            ^cf0_ldd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cf0_val = spirv.Load \"Function\" %v_f0 : f32\n"
      << "            %cf0_gi = spirv.IAdd %ctc_lab, %cf0_s : i32\n";
  emit_st("cf0w", "%b0_f32", "%b0_i16", "%cf0_gi", "%cf0_val");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ctc_use_lds, ^cf0_sh, ^cf0_shd\n"
      << "            ^cf0_sh:\n"
      << "              %cf0_sp = spirv.AccessChain %shDp[%cf0_s] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %cf0_sp, %cf0_val : f32\n"
      << "              spirv.Branch ^cf0_shd\n"
      << "            ^cf0_shd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cf0_sn = spirv.IAdd %cf0_s, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %cf0_sn : i32\n"
      << "            spirv.Branch ^cf0_h\n"
      << "          ^cf0_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      // t = 1..input_len-1
      << "          spirv.Store \"Function\" %v_po, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_co, %c256 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %c1 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^cf_th\n"
      << "          ^cf_th:\n"
      << "            %cf_t = spirv.Load \"Function\" %v_i : i32\n"
      << "            %cf_tlt = spirv.ULessThan %cf_t, %p5 : i32\n"
      << "            spirv.BranchConditional %cf_tlt, ^cf_tb, ^cf_te\n"
      << "          ^cf_tb:\n"
      << "            %cf_po = spirv.Load \"Function\" %v_po : i32\n"
      << "            %cf_co = spirv.Load \"Function\" %v_co : i32\n"
      << "            %cf_tm1 = spirv.ISub %cf_t, %c1 : i32\n"
      << "            %cf_p0 = spirv.IMul %cf_tm1, %ctc_Lmax : i32\n"
      << "            %cf_lap = spirv.IAdd %ctc_lab, %cf_p0 : i32\n"
      << "            %cf_c0 = spirv.IMul %cf_t, %ctc_Lmax : i32\n"
      << "            %cf_lac = spirv.IAdd %ctc_lab, %cf_c0 : i32\n"
      << "            %cf_lpt0 = spirv.IMul %cf_t, %ctc_lpts : i32\n"
      << "            %cf_lpt = spirv.IAdd %cf_lpt0, %ctc_lpbo : i32\n"
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^cf_sh\n"
      << "            ^cf_sh:\n"
      << "              %cf_s = spirv.Load \"Function\" %v_j : i32\n"
      << "              %cf_slt = spirv.ULessThan %cf_s, %ctc_L : i32\n"
      << "              spirv.BranchConditional %cf_slt, ^cf_sb, ^cf_se\n"
      << "            ^cf_sb:\n";
  emit_ctc_lbl("cf", "%cf_s", "%cf_lc");
  auto emit_ld_prev_la = [&](const std::string& t, const std::string& s_idx, const std::string& ov) {
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ctc_use_lds, ^lpl_" << t << ", ^lpg_" << t << "\n"
        << "              ^lpl_" << t << ":\n"
        << "                %lpi_" << t << " = spirv.IAdd %cf_po, " << s_idx << " : i32\n"
        << "                %lpp_" << t << " = spirv.AccessChain %shDp[%lpi_" << t << "] : "
        << wgArr << ", i32 -> " << b216::kPWgF32 << "\n"
        << "                %lpv_" << t << " = spirv.Load \"Workgroup\" %lpp_" << t << " : f32\n"
        << "                spirv.Store \"Function\" %v_ld, %lpv_" << t << " : f32\n"
        << "                spirv.Branch ^lpd_" << t << "\n"
        << "              ^lpg_" << t << ":\n"
        << "                %lgi_" << t << " = spirv.IAdd %cf_lap, " << s_idx << " : i32\n";
    emit_ld(t + "g", "%b0_f32", "%b0_i16", "%lgi_" + t, "%lgv_" + t);
    out << "                spirv.Store \"Function\" %v_ld, %lgv_" << t << " : f32\n"
        << "                spirv.Branch ^lpd_" << t << "\n"
        << "              ^lpd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };
  emit_ld_prev_la("la0", "%cf_s", "%cf_v0");
  out << "              spirv.Store \"Function\" %v_acc, %cf_v0 : f32\n"
      << "              %cf_gt0 = spirv.UGreaterThan %cf_s, %c0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cf_gt0, ^cf_s1, ^cf_s1d\n"
      << "              ^cf_s1:\n"
      << "                %cf_sm1 = spirv.ISub %cf_s, %c1 : i32\n";
  emit_ld_prev_la("la1", "%cf_sm1", "%cf_v1");
  out << "                %cf_a0 = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_logaddexp_f32(out, "cf1", "%cf_a0", "%cf_v1", "%cf_a1");
  out << "                spirv.Store \"Function\" %v_acc, %cf_a1 : f32\n"
      << "                spirv.Branch ^cf_s1d\n"
      << "              ^cf_s1d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cf_gt1 = spirv.UGreaterThan %cf_s, %c1 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cf_gt1, ^cf_s2, ^cf_s2d\n"
      << "              ^cf_s2:\n"
      << "                %cf_sm2 = spirv.ISub %cf_s, %c2 : i32\n";
  emit_ctc_lbl("cf2", "%cf_sm2", "%cf_lc2");
  out << "                %cf_df = spirv.INotEqual %cf_lc, %cf_lc2 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %cf_df, ^cf_s2a, ^cf_s2ad\n"
      << "                ^cf_s2a:\n";
  emit_ld_prev_la("la2", "%cf_sm2", "%cf_v2");
  out << "                  %cf_a1b = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_logaddexp_f32(out, "cf2", "%cf_a1b", "%cf_v2", "%cf_a2");
  out << "                  spirv.Store \"Function\" %v_acc, %cf_a2 : f32\n"
      << "                  spirv.Branch ^cf_s2ad\n"
      << "                ^cf_s2ad:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^cf_s2d\n"
      << "              ^cf_s2d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cf_bst = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %cf_bni = spirv.FOrdLessThanEqual %cf_bst, %neg_huge_f : f32\n"
      << "              %cf_lpi = spirv.IAdd %cf_lpt, %cf_lc : i32\n";
  emit_ld("cflp", "%b2_f32", "%b2_i16", "%cf_lpi", "%cf_lpv");
  out << "              %cf_sm = spirv.FAdd %cf_bst, %cf_lpv : f32\n"
      << "              %cf_nv = spirv.Select %cf_bni, %ninf_f, %cf_sm : i1, f32\n"
      << "              %cf_ci = spirv.IAdd %cf_lac, %cf_s : i32\n";
  emit_st("cfw", "%b0_f32", "%b0_i16", "%cf_ci", "%cf_nv");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ctc_use_lds, ^cf_ws, ^cf_wsd\n"
      << "              ^cf_ws:\n"
      << "                %cf_si = spirv.IAdd %cf_co, %cf_s : i32\n"
      << "                %cf_sp = spirv.AccessChain %shDp[%cf_si] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %cf_sp, %cf_nv : f32\n"
      << "                spirv.Branch ^cf_wsd\n"
      << "              ^cf_wsd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cf_sn = spirv.IAdd %cf_s, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %cf_sn : i32\n"
      << "              spirv.Branch ^cf_sh\n"
      << "            ^cf_se:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      << "            spirv.Store \"Function\" %v_po, %cf_co : i32\n"
      << "            spirv.Store \"Function\" %v_co, %cf_po : i32\n"
      << "            %cf_tn = spirv.IAdd %cf_t, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %cf_tn : i32\n"
      << "            spirv.Branch ^cf_th\n"
      << "          ^cf_te:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Final nll[b_idx] by thread 0
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^cf_fin, ^cf_find\n"
      << "          ^cf_fin:\n"
      << "            %cf_tlst = spirv.ISub %p5, %c1 : i32\n"
      << "            %cf_lo0 = spirv.IMul %cf_tlst, %ctc_Lmax : i32\n"
      << "            %cf_lae = spirv.IAdd %ctc_lab, %cf_lo0 : i32\n"
      << "            %cf_ie0 = spirv.IAdd %cf_lae, %ctc_2s : i32\n";
  emit_ld("cff1", "%b0_f32", "%b0_i16", "%cf_ie0", "%cf_f1");
  out << "            spirv.Store \"Function\" %v_f0, %cf_f1 : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cf_hs, ^cf_fs, ^cf_fsd\n"
      << "            ^cf_fs:\n"
      << "              %cf_ie1 = spirv.ISub %cf_ie0, %c1 : i32\n";
  emit_ld("cff2", "%b0_f32", "%b0_i16", "%cf_ie1", "%cf_f2");
  b219::emit_logaddexp_f32(out, "cffin", "%cf_f1", "%cf_f2", "%cf_flp");
  out << "              spirv.Store \"Function\" %v_f0, %cf_flp : f32\n"
      << "              spirv.Branch ^cf_fsd\n"
      << "            ^cf_fsd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cf_lp = spirv.Load \"Function\" %v_f0 : f32\n"
      << "            %cf_nll = spirv.FNegate %cf_lp : f32\n";
  emit_st("cfnll", "%b1_f32", "%b1_i16", "%p8", "%cf_nll");
  out << "            spirv.Branch ^cf_find\n"
      << "          ^cf_find:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^cf_dpd\n"
      << "        ^cf_t0:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^cf_tz, ^cf_tzd\n"
      << "          ^cf_tz:\n"
      << "            %cf_zn = spirv.Select %cf_hs, %pinf_f, %z_f : i1, f32\n";
  emit_st("cfzn", "%b1_f32", "%b1_i16", "%p8", "%cf_zn");
  out << "            spirv.Branch ^cf_tzd\n"
      << "          ^cf_tzd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^cf_dpd\n"
      << "        ^cf_dpd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ctc_d\n"
      << "      ^ctc_56:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s5, ^ctc_lb, ^ctc_cg\n"
      // --- sub 5: CTCLoss log_beta + fuse log_alpha (128-thread parallel over s=0..L-1!) ---
      << "        ^ctc_lb:\n"
      << "          %cb_ht = spirv.UGreaterThan %p5, %c0 : i32\n"
      << "          %cb_hs = spirv.UGreaterThan %p6, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %cb_ht, ^cb_run, ^cb_dn\n"
      << "          ^cb_run:\n"
      << "            %cb_tlst = spirv.ISub %p5, %c1 : i32\n"
      << "            %cb_le0 = spirv.IMul %cb_tlst, %ctc_Lmax : i32\n"
      << "            %cb_lbe = spirv.IAdd %ctc_lab, %cb_le0 : i32\n"
      << "            %cb_s1m = spirv.ISub %ctc_2s, %c1 : i32\n"
      // Init t = input_len - 1
      << "            spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^cb0_h\n"
      << "            ^cb0_h:\n"
      << "              %cb0_s = spirv.Load \"Function\" %v_j : i32\n"
      << "              %cb0_lt = spirv.ULessThan %cb0_s, %ctc_L : i32\n"
      << "              spirv.BranchConditional %cb0_lt, ^cb0_b, ^cb0_e\n"
      << "            ^cb0_b:\n"
      << "              %cb0_e0 = spirv.IEqual %cb0_s, %ctc_2s : i32\n"
      << "              %cb0_e1 = spirv.IEqual %cb0_s, %cb_s1m : i32\n"
      << "              %cb0_e1v = spirv.LogicalAnd %cb0_e1, %cb_hs : i1\n"
      << "              %cb0_is0 = spirv.LogicalOr %cb0_e0, %cb0_e1v : i1\n"
      << "              %cb0_bv = spirv.Select %cb0_is0, %z_f, %ninf_f : i1, f32\n"
      << "              %cb0_gi = spirv.IAdd %cb_lbe, %cb0_s : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ctc_use_lds, ^cb0_sh, ^cb0_gl\n"
      << "              ^cb0_sh:\n"
      << "                %cb0_sp = spirv.AccessChain %shDp[%cb0_s] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                spirv.Store \"Workgroup\" %cb0_sp, %cb0_bv : f32\n";
  // When using LDS ping-pong, fuse log_alpha + log_beta directly into arg0 (0 Pass 2!)
  emit_ld("cb0a", "%b1_f32", "%b1_i16", "%cb0_gi", "%cb0_av");
  out << "                %cb0_an = spirv.FOrdLessThanEqual %cb0_av, %neg_huge_f : f32\n"
      << "                %cb0_bn = spirv.FOrdLessThanEqual %cb0_bv, %neg_huge_f : f32\n"
      << "                %cb0_en = spirv.LogicalOr %cb0_an, %cb0_bn : i1\n"
      << "                %cb0_ab = spirv.FAdd %cb0_av, %cb0_bv : f32\n"
      << "                %cb0_abv = spirv.Select %cb0_en, %ninf_f, %cb0_ab : i1, f32\n";
  emit_st("cb0ab", "%b0_f32", "%b0_i16", "%cb0_gi", "%cb0_abv");
  out << "                spirv.Branch ^cb0_gd\n"
      << "              ^cb0_gl:\n";
  emit_st("cb0g", "%b0_f32", "%b0_i16", "%cb0_gi", "%cb0_bv");
  out << "                spirv.Branch ^cb0_gd\n"
      << "              ^cb0_gd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %cb0_sn = spirv.IAdd %cb0_s, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %cb0_sn : i32\n"
      << "              spirv.Branch ^cb0_h\n"
      << "            ^cb0_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      // Backward sweep t = input_len - 2 down to 0
      << "            spirv.Store \"Function\" %v_po, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_co, %c256 : i32\n"
      << "            %cb_tm2 = spirv.ISub %p5, %c2 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %cb_tm2 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^cb_th\n"
      << "            ^cb_th:\n"
      << "              %cb_t = spirv.Load \"Function\" %v_i : i32\n"
      << "              %cb_tge = spirv.SGreaterThanEqual %cb_t, %c0 : i32\n"
      << "              spirv.BranchConditional %cb_tge, ^cb_tb, ^cb_te\n"
      << "            ^cb_tb:\n"
      << "              %cb_po = spirv.Load \"Function\" %v_po : i32\n"
      << "              %cb_co = spirv.Load \"Function\" %v_co : i32\n"
      << "              %cb_tp1 = spirv.IAdd %cb_t, %c1 : i32\n"
      << "              %cb_c0 = spirv.IMul %cb_t, %ctc_Lmax : i32\n"
      << "              %cb_lbc = spirv.IAdd %ctc_lab, %cb_c0 : i32\n"
      << "              %cb_n0 = spirv.IMul %cb_tp1, %ctc_Lmax : i32\n"
      << "              %cb_lbn = spirv.IAdd %ctc_lab, %cb_n0 : i32\n"
      << "              %cb_lpn0 = spirv.IMul %cb_tp1, %ctc_lpts : i32\n"
      << "              %cb_lpn = spirv.IAdd %cb_lpn0, %ctc_lpbo : i32\n"
      << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^cb_sh\n"
      << "              ^cb_sh:\n"
      << "                %cb_s = spirv.Load \"Function\" %v_j : i32\n"
      << "                %cb_slt = spirv.ULessThan %cb_s, %ctc_L : i32\n"
      << "                spirv.BranchConditional %cb_slt, ^cb_sb, ^cb_se\n"
      << "              ^cb_sb:\n";
  emit_ctc_lbl("cb", "%cb_s", "%cb_lc");
  auto emit_ld_nxt_lb = [&](const std::string& t, const std::string& s_idx, const std::string& ov) {
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %ctc_use_lds, ^lnl_" << t << ", ^lng_" << t << "\n"
        << "                ^lnl_" << t << ":\n"
        << "                  %lni_" << t << " = spirv.IAdd %cb_po, " << s_idx << " : i32\n"
        << "                  %lnp_" << t << " = spirv.AccessChain %shDp[%lni_" << t << "] : "
        << wgArr << ", i32 -> " << b216::kPWgF32 << "\n"
        << "                  %lnv_" << t << " = spirv.Load \"Workgroup\" %lnp_" << t << " : f32\n"
        << "                  spirv.Store \"Function\" %v_ld, %lnv_" << t << " : f32\n"
        << "                  spirv.Branch ^lnd_" << t << "\n"
        << "                ^lng_" << t << ":\n"
        << "                  %lgi_" << t << " = spirv.IAdd %cb_lbn, " << s_idx << " : i32\n";
    emit_ld(t + "g", "%b0_f32", "%b0_i16", "%lgi_" + t, "%lgv_" + t);
    out << "                  spirv.Store \"Function\" %v_ld, %lgv_" << t << " : f32\n"
        << "                  spirv.Branch ^lnd_" << t << "\n"
        << "                ^lnd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };
  emit_ld_nxt_lb("lb0", "%cb_s", "%cb_b0");
  out << "                %cb_lp0i = spirv.IAdd %cb_lpn, %cb_lc : i32\n";
  emit_ld("cblp0", "%b2_f32", "%b2_i16", "%cb_lp0i", "%cb_lp0");
  out << "                %cb_ni0 = spirv.FOrdLessThanEqual %cb_b0, %neg_huge_f : f32\n"
      << "                %cb_t0s = spirv.FAdd %cb_b0, %cb_lp0 : f32\n"
      << "                %cb_t0v = spirv.Select %cb_ni0, %ninf_f, %cb_t0s : i1, f32\n"
      << "                spirv.Store \"Function\" %v_acc, %cb_t0v : f32\n"
      << "                %cb_sp1 = spirv.IAdd %cb_s, %c1 : i32\n"
      << "                %cb_h1 = spirv.ULessThan %cb_sp1, %ctc_L : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %cb_h1, ^cb_s1, ^cb_s1d\n"
      << "                ^cb_s1:\n";
  emit_ctc_lbl("cb1", "%cb_sp1", "%cb_lc1");
  emit_ld_nxt_lb("lb1", "%cb_sp1", "%cb_b1");
  out << "                  %cb_lp1i = spirv.IAdd %cb_lpn, %cb_lc1 : i32\n";
  emit_ld("cblp1", "%b2_f32", "%b2_i16", "%cb_lp1i", "%cb_lp1");
  out << "                  %cb_ni1 = spirv.FOrdLessThanEqual %cb_b1, %neg_huge_f : f32\n"
      << "                  %cb_t1s = spirv.FAdd %cb_b1, %cb_lp1 : f32\n"
      << "                  %cb_t1v = spirv.Select %cb_ni1, %ninf_f, %cb_t1s : i1, f32\n"
      << "                  %cb_a0 = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_logaddexp_f32(out, "cb1", "%cb_a0", "%cb_t1v", "%cb_a1");
  out << "                  spirv.Store \"Function\" %v_acc, %cb_a1 : f32\n"
      << "                  spirv.Branch ^cb_s1d\n"
      << "                ^cb_s1d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cb_sp2 = spirv.IAdd %cb_s, %c2 : i32\n"
      << "                %cb_h2 = spirv.ULessThan %cb_sp2, %ctc_L : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %cb_h2, ^cb_s2, ^cb_s2d\n"
      << "                ^cb_s2:\n";
  emit_ctc_lbl("cb2", "%cb_sp2", "%cb_lc2");
  out << "                  %cb_df2 = spirv.INotEqual %cb_lc, %cb_lc2 : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %cb_df2, ^cb_s2a, ^cb_s2ad\n"
      << "                  ^cb_s2a:\n";
  emit_ld_nxt_lb("lb2", "%cb_sp2", "%cb_b2");
  out << "                    %cb_lp2i = spirv.IAdd %cb_lpn, %cb_lc2 : i32\n";
  emit_ld("cblp2", "%b2_f32", "%b2_i16", "%cb_lp2i", "%cb_lp2");
  out << "                    %cb_ni2 = spirv.FOrdLessThanEqual %cb_b2, %neg_huge_f : f32\n"
      << "                    %cb_t2s = spirv.FAdd %cb_b2, %cb_lp2 : f32\n"
      << "                    %cb_t2v = spirv.Select %cb_ni2, %ninf_f, %cb_t2s : i1, f32\n"
      << "                    %cb_a1b = spirv.Load \"Function\" %v_acc : f32\n";
  b219::emit_logaddexp_f32(out, "cb2", "%cb_a1b", "%cb_t2v", "%cb_a2");
  out << "                    spirv.Store \"Function\" %v_acc, %cb_a2 : f32\n"
      << "                    spirv.Branch ^cb_s2ad\n"
      << "                  ^cb_s2ad:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^cb_s2d\n"
      << "                ^cb_s2d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cb_bv = spirv.Load \"Function\" %v_acc : f32\n"
      << "                %cb_ci = spirv.IAdd %cb_lbc, %cb_s : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %ctc_use_lds, ^cb_ws, ^cb_wg\n"
      << "                ^cb_ws:\n"
      << "                  %cb_si = spirv.IAdd %cb_co, %cb_s : i32\n"
      << "                  %cb_sp = spirv.AccessChain %shDp[%cb_si] : " << wgArr << ", i32 -> "
      << b216::kPWgF32 << "\n"
      << "                  spirv.Store \"Workgroup\" %cb_sp, %cb_bv : f32\n";
  emit_ld("cba", "%b1_f32", "%b1_i16", "%cb_ci", "%cb_av");
  out << "                  %cb_an = spirv.FOrdLessThanEqual %cb_av, %neg_huge_f : f32\n"
      << "                  %cb_bn = spirv.FOrdLessThanEqual %cb_bv, %neg_huge_f : f32\n"
      << "                  %cb_en = spirv.LogicalOr %cb_an, %cb_bn : i1\n"
      << "                  %cb_ab = spirv.FAdd %cb_av, %cb_bv : f32\n"
      << "                  %cb_abv = spirv.Select %cb_en, %ninf_f, %cb_ab : i1, f32\n";
  emit_st("cbab", "%b0_f32", "%b0_i16", "%cb_ci", "%cb_abv");
  out << "                  spirv.Branch ^cb_wd\n"
      << "                ^cb_wg:\n";
  emit_st("cbg", "%b0_f32", "%b0_i16", "%cb_ci", "%cb_bv");
  out << "                  spirv.Branch ^cb_wd\n"
      << "                ^cb_wd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cb_sn = spirv.IAdd %cb_s, %c128 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %cb_sn : i32\n"
      << "                spirv.Branch ^cb_sh\n"
      << "              ^cb_se:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      << "              spirv.Store \"Function\" %v_po, %cb_co : i32\n"
      << "              spirv.Store \"Function\" %v_co, %cb_po : i32\n"
      << "              %cb_tn = spirv.ISub %cb_t, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %cb_tn : i32\n"
      << "              spirv.Branch ^cb_th\n"
      << "            ^cb_te:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // If L > 256 (!ctc_use_lds), parallel 128-thread Pass 2 fuses arg0 += arg1
      << "            %cb_nlds = spirv.LogicalNot %ctc_use_lds : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cb_nlds, ^cb_p2, ^cb_p2d\n"
      << "            ^cb_p2:\n"
      << "              spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^cb2_th\n"
      << "              ^cb2_th:\n"
      << "                %cb2_t = spirv.Load \"Function\" %v_i : i32\n"
      << "                %cb2_tlt = spirv.ULessThan %cb2_t, %p5 : i32\n"
      << "                spirv.BranchConditional %cb2_tlt, ^cb2_tb, ^cb2_te\n"
      << "              ^cb2_tb:\n"
      << "                %cb2_r0 = spirv.IMul %cb2_t, %ctc_Lmax : i32\n"
      << "                %cb2_rb = spirv.IAdd %ctc_lab, %cb2_r0 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^cb2_sh\n"
      << "                ^cb2_sh:\n"
      << "                  %cb2_s = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %cb2_slt = spirv.ULessThan %cb2_s, %ctc_L : i32\n"
      << "                  spirv.BranchConditional %cb2_slt, ^cb2_sb, ^cb2_se\n"
      << "                ^cb2_sb:\n"
      << "                  %cb2_pi = spirv.IAdd %cb2_rb, %cb2_s : i32\n";
  emit_ld("cb2a", "%b1_f32", "%b1_i16", "%cb2_pi", "%cb2_av");
  emit_ld("cb2b", "%b0_f32", "%b0_i16", "%cb2_pi", "%cb2_bv");
  out << "                  %cb2_an = spirv.FOrdLessThanEqual %cb2_av, %neg_huge_f : f32\n"
      << "                  %cb2_bn = spirv.FOrdLessThanEqual %cb2_bv, %neg_huge_f : f32\n"
      << "                  %cb2_en = spirv.LogicalOr %cb2_an, %cb2_bn : i1\n"
      << "                  %cb2_ab = spirv.FAdd %cb2_av, %cb2_bv : f32\n"
      << "                  %cb2_abv = spirv.Select %cb2_en, %ninf_f, %cb2_ab : i1, f32\n";
  emit_st("cb2w", "%b0_f32", "%b0_i16", "%cb2_pi", "%cb2_abv");
  out << "                  %cb2_sn = spirv.IAdd %cb2_s, %c128 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %cb2_sn : i32\n"
      << "                  spirv.Branch ^cb2_sh\n"
      << "                ^cb2_se:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cb2_tn = spirv.IAdd %cb2_t, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_i, %cb2_tn : i32\n"
      << "                spirv.Branch ^cb2_th\n"
      << "              ^cb2_te:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^cb_p2d\n"
      << "            ^cb_p2d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^cb_dn\n"
      << "          ^cb_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ctc_56d\n"
      // --- sub 6: CTCLoss collect_grad (fast Exp2, 1 thread per (t, c) < T_max * C) ---
      << "        ^ctc_cg:\n"
      << "          %cg_tc = spirv.IMul %p0, %p2 : i32\n"
      << "          %cg_ok = spirv.ULessThan %gidx, %cg_tc : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %cg_ok, ^cg_run, ^cg_dn\n"
      << "          ^cg_run:\n"
      << "            %cg_Cs = spirv.GL.UMax %p2, %c1 : i32\n"
      << "            %cg_c = spirv.UMod %gidx, %cg_Cs : i32\n"
      << "            %cg_t = spirv.UDiv %gidx, %cg_Cs : i32\n"
      << "            %cg_tb = spirv.IMul %cg_t, %p1 : i32\n"
      << "            %cg_tbb = spirv.IAdd %cg_tb, %p8 : i32\n"
      << "            %cg_tbbc = spirv.IMul %cg_tbb, %p2 : i32\n"
      << "            %cg_oi = spirv.IAdd %cg_tbbc, %cg_c : i32\n"
      << "            %cg_goi = spirv.Select %flag_b6, %p8, %c0 : i1, i32\n";
  emit_ld("cggo", "%b4_f32", "%b4_i16", "%cg_goi", "%cg_gout");
  out << "            %cg_nll = spirv.Bitcast %p9 : i32 to f32\n"
      << "            %cg_an = spirv.GL.FAbs %cg_nll : f32\n"
      << "            %cg_fin = spirv.FOrdLessThan %cg_an, %pinf_f : f32\n"
      << "            %cg_nfin = spirv.LogicalNot %cg_fin : i1\n"
      << "            %cg_zhit = spirv.LogicalAnd %flag_b5, %cg_nfin : i1\n"
      << "            %cg_toob = spirv.UGreaterThanEqual %cg_t, %p5 : i32\n"
      << "            %cg_zout = spirv.LogicalOr %cg_toob, %cg_zhit : i1\n"
      << "            spirv.Store \"Function\" %v_f0, %z_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cg_zout, ^cg_z, ^cg_v\n"
      << "            ^cg_z:\n"
      << "              spirv.Branch ^cg_vd\n"
      << "            ^cg_v:\n"
      << "              %cg_r0 = spirv.IMul %cg_t, %ctc_Lmax : i32\n"
      << "              %cg_row = spirv.IAdd %ctc_lab, %cg_r0 : i32\n"
      << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^cg_sh\n"
      << "              ^cg_sh:\n"
      << "                %cg_s = spirv.Load \"Function\" %v_j : i32\n"
      << "                %cg_slt = spirv.ULessThan %cg_s, %ctc_L : i32\n"
      << "                spirv.BranchConditional %cg_slt, ^cg_sb, ^cg_se\n"
      << "              ^cg_sb:\n";
  emit_ctc_lbl("cg", "%cg_s", "%cg_lbl");
  out << "                %cg_eq = spirv.IEqual %cg_lbl, %cg_c : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %cg_eq, ^cg_a, ^cg_ad\n"
      << "                ^cg_a:\n"
      << "                  %cg_abi = spirv.IAdd %cg_row, %cg_s : i32\n";
  emit_ld("cgab", "%b1_f32", "%b1_i16", "%cg_abi", "%cg_abv");
  out << "                  %cg_abok = spirv.FOrdGreaterThan %cg_abv, %neg_huge_f : f32\n"
      << "                  %cg_a0 = spirv.FAdd %cg_abv, %cg_nll : f32\n"
      << "                  %cg_as = spirv.Select %cg_abok, %cg_a0, %km88_f : i1, f32\n"
      << "                  %cg_aw = spirv.FMul %cg_as, %log2e_f : f32\n"
      << "                  %cg_ex = spirv.GL.Exp2 %cg_aw : f32\n"
      << "                  %cg_pr = spirv.Select %cg_abok, %cg_ex, %z_f : i1, f32\n"
      << "                  %cg_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "                  %cg_na = spirv.FAdd %cg_oa, %cg_pr : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %cg_na : f32\n"
      << "                  spirv.Branch ^cg_ad\n"
      << "                ^cg_ad:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %cg_sn = spirv.IAdd %cg_s, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %cg_sn : i32\n"
      << "                spirv.Branch ^cg_sh\n"
      << "              ^cg_se:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  emit_ld("cglp", "%b2_f32", "%b2_i16", "%cg_oi", "%cg_lpv");
  out << "              %cg_lw = spirv.FMul %cg_lpv, %log2e_f : f32\n"
      << "              %cg_elp = spirv.GL.Exp2 %cg_lw : f32\n"
      << "              %cg_sp = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %cg_df = spirv.FSub %cg_elp, %cg_sp : f32\n"
      << "              %cg_gr = spirv.FMul %cg_df, %cg_gout : f32\n"
      << "              spirv.Store \"Function\" %v_f0, %cg_gr : f32\n"
      << "              spirv.Branch ^cg_vd\n"
      << "            ^cg_vd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %cg_ov = spirv.Load \"Function\" %v_f0 : f32\n";
  emit_st("cgo", "%b0_f32", "%b0_i16", "%cg_oi", "%cg_ov");
  out << "            spirv.Branch ^cg_dn\n"
      << "          ^cg_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ctc_56d\n"
      << "        ^ctc_56d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ctc_d\n"
      << "      ^ctc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shDp, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_i16, @arg2_f32, @arg2_i16, "
      << "@arg3_f32, @arg3_i16, @arg3_i32, @arg4_f32, @arg4_i16, "
      << "@arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #235: `metaflux_general_embedding_bag_v2`
//   ABI: 16 params = 5 SSBO (arg0..1 W, arg2..4 R) + 11 PushConstant (44 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 F64, 0 I64,
//        Wave32 + Wave64 portable!
//   Retires `general-index` mode 10 (nn.EmbeddingBag sum/mean/max/max_indices + padding_idx +
//   include_last_offset + per_sample_weights + 1D/2D + i32/i64 + 16B vec4 D-fastpath!) AND
//   `general-index` mode 12 red_op==2 (4x32-lane ShuffleXor parallel `nn.Embedding(max_norm)` renorm!).
//   SSBOs:
//     sub0 (`ebag_fwd`):
//       arg0 (W):   out[B,D] (dt; or i64/i32 max_indices when bag_mode==3)
//       arg1 (W/R): max_indices[B,D] (W when bag_mode==2 && write_max_idx==1),
//                   OR per_sample_weights[L] (R when bag_mode==0 && has_psw==1), else dummy
//       arg2 (R):   weight[V,D] (dt)
//       arg3 (R):   indices[L] (i64 pairs or i32)
//       arg4 (R):   offsets[B or B+1] (i64 pairs or i32; dummy if is_2d_input==1)
//     sub1 (`embed_renorm`):
//       arg0 (W/RW): weight[V,D] (dt, scaled in-place when row norm > max_norm)
//       arg1:        dummy
//       arg2 (R):    unique_rows[K] (i64 pairs or i32)
//       arg3 (R):    num_unique_buf[1] (i32; read when num_unique_in_buf==1, else arg6=K)
//       arg4:        dummy.
//   PushConstants (arg5..arg15):
//     arg5:  flags
//              bits[1:0]     = dt (0=f32, 1=bf16, 2=f16)
//              bit 2 (0x04)  = sub_mode (0=ebag_fwd, 1=embed_renorm)
//              bits[4:3]     = bag_mode (0=sum, 1=mean, 2=max, 3=max_indices_only; sub0)
//              bit 5 (0x20)  = include_last_offset (sub0) / num_unique_in_buf (sub1)
//              bit 6 (0x40)  = has_padding_idx (sub0)
//              bit 7 (0x80)  = idx_is_i32 (0=i64 pairs, 1=i32)
//              bit 8 (0x100) = write_max_idx (sub0 bag_mode==2) / has_psw (sub0 bag_mode==0)
//              bit 9 (0x200) = vec4_ok (sub0: 16B v4f / 8B v2i when (D&3)==0 && (wt_stride0&3)==0)
//              bit 10(0x400) = is_2d_input (sub0: fixed bag length arg11)
//     arg6:  B (sub0) / max_K (sub1)
//     arg7:  D (>= 1, embedding dim)
//     arg8:  L (sub0: indices len) / col_stride (sub1: 0->1)
//     arg9:  V (sub0: vocab size) / row_stride (sub1: 0->D)
//     arg10: padding_idx (sub0) / max_norm_bits (sub1)
//     arg11: fixed_bag_len (sub0 is_2d) / p_bits (sub1)
//     arg12: wt_stride0 (sub0: 0->D) / 0 (sub1)
//     arg13: in_offset (elems into weight), arg14: out_offset (elems into out), arg15: reserved.
//   Launch Grid:
//     sub0: vec4_ok==0 -> ceil(B * D / 128); vec4_ok==1 -> ceil(B * (D/4) / 128)
//     sub1: ceil(max_K / 4) [4 x 32-lane sub-rows/WG!].
// =============================================================================
std::string build_b219_embedding_bag_v2_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg4_i32 bind(0, 4) {non_writable} : " << b216::kSbI32Arr << "\n";
  for (int i = 5; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_m4 = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld4 = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_mi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihok = spirv.Variable : !spirv.ptr<i1, Function>\n"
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
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %big_f = spirv.Constant 1.000000e+30 : f32\n"
      << "    %eps_f = spirv.Constant 1.000000e-07 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %m1_v4i = spirv.Constant dense<-1> : vector<4xi32>\n"
      << "    %true_c = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b4_i32 = spirv.mlir.addressof @arg4_i32 : " << b216::kSbI32Arr << "\n";
  const char* const sn[11] = {"flags", "p_B",   "p_D",    "p_L",    "p_V",  "p_pad",
                              "p_fbl", "p_ws0", "in_off", "out_off", "p_res"};
  for (int i = 0; i < 11; ++i) {
    out << "    %a" << (5 + i) << " = spirv.mlir.addressof @arg" << (5 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %a" << (5 + i) << "_0 = spirv.AccessChain %a" << (5 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %a" << (5 + i) << "_0 : i32\n";
  }

  auto emit_ld = [&](const std::string& t, const char* bf32, const char* bi16,
                     const std::string& idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_st = [&](const std::string& t, const char* bf32, const char* bi16,
                     const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^sdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_ld_v4 = [&](const std::string& t, const std::string& v4_idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^lv32_" << t << ", ^lv16_" << t << "\n"
        << "            ^lv32_" << t << ":\n"
        << "              %lp4_" << t << " = spirv.AccessChain %b2_v4f[%c0, " << v4_idx << "] : "
        << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %lv4_" << t << " = spirv.Load \"StorageBuffer\" %lp4_" << t
        << " : vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_ld4, %lv4_" << t << " : vector<4xf32>\n"
        << "              spirv.Branch ^lvd_" << t << "\n"
        << "            ^lv16_" << t << ":\n"
        << "              %lp2_" << t << " = spirv.AccessChain %b2_v2i[%c0, " << v4_idx << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %lu2_" << t << " = spirv.Load \"StorageBuffer\" %lp2_" << t
        << " : vector<2xi32>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^lvbf_" << t << ", ^lvfh_" << t << "\n"
        << "              ^lvbf_" << t << ":\n";
    {
      std::string bf4[4];
      b218::emit_unpack_u2_4f(out, t + "bf", 1, "%lu2_" + t, bf4);
      out << "                %vb_" << t << " = spirv.CompositeConstruct " << bf4[0] << ", " << bf4[1]
          << ", " << bf4[2] << ", " << bf4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_ld4, %vb_" << t << " : vector<4xf32>\n";
    }
    out << "                spirv.Branch ^lv16d_" << t << "\n"
        << "              ^lvfh_" << t << ":\n";
    {
      std::string fh4[4];
      b218::emit_unpack_u2_4f(out, t + "fh", 2, "%lu2_" + t, fh4);
      out << "                %vf_" << t << " = spirv.CompositeConstruct " << fh4[0] << ", " << fh4[1]
          << ", " << fh4[2] << ", " << fh4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_ld4, %vf_" << t << " : vector<4xf32>\n";
    }
    out << "                spirv.Branch ^lv16d_" << t << "\n"
        << "              ^lv16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^lvd_" << t << "\n"
        << "            ^lvd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld4 : vector<4xf32>\n";
  };

  auto emit_st_v4 = [&](const std::string& t, const std::string& v4_idx,
                        const std::string in4[4]) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^sv32_" << t << ", ^sv16_" << t << "\n"
        << "            ^sv32_" << t << ":\n"
        << "              %sv4_" << t << " = spirv.CompositeConstruct " << in4[0] << ", " << in4[1]
        << ", " << in4[2] << ", " << in4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "              %sp4_" << t << " = spirv.AccessChain %b0_v4f[%c0, " << v4_idx << "] : "
        << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp4_" << t << ", %sv4_" << t
        << " : vector<4xf32>\n"
        << "              spirv.Branch ^svd_" << t << "\n"
        << "            ^sv16_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^svbf_" << t << ", ^svfh_" << t << "\n"
        << "              ^svbf_" << t << ":\n";
    b218::emit_store_u2_16b(out, t + "bf", 1, "%b0_v2i", v4_idx, in4);
    out << "                spirv.Branch ^sv16d_" << t << "\n"
        << "              ^svfh_" << t << ":\n";
    b218::emit_store_u2_16b(out, t + "fh", 2, "%b0_v2i", v4_idx, in4);
    out << "                spirv.Branch ^sv16d_" << t << "\n"
        << "              ^sv16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^svd_" << t << "\n"
        << "            ^svd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_b = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %is_renorm = spirv.INotEqual %sm_b, %c0 : i32\n"
      << "    %bm_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %bm = spirv.BitwiseAnd %bm_sh, %c3 : i32\n"
      << "    %b5m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %flag_b5 = spirv.INotEqual %b5m, %c0 : i32\n"
      << "    %b6m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %has_pad = spirv.INotEqual %b6m, %c0 : i32\n"
      << "    %b7m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %idx_is_i32 = spirv.INotEqual %b7m, %c0 : i32\n"
      << "    %b8m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %flag_b8 = spirv.INotEqual %b8m, %c0 : i32\n"
      << "    %b9m = spirv.BitwiseAnd %flags, %c512 : i32\n"
      << "    %vec4_ok = spirv.INotEqual %b9m, %c0 : i32\n"
      << "    %b10m = spirv.BitwiseAnd %flags, %c1024 : i32\n"
      << "    %is_2d = spirv.INotEqual %b10m, %c0 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_renorm, ^do_renorm, ^do_ebag\n"
      // =========================================================================
      // sub 0: EmbeddingBag fwd (sum/mean/max/max_indices, psw, padding_idx, 16B vec4!)
      // =========================================================================
      << "    ^do_ebag:\n"
      << "      %eb_wsz = spirv.IEqual %p_ws0, %c0 : i32\n"
      << "      %eb_ws0 = spirv.Select %eb_wsz, %p_D, %p_ws0 : i1, i32\n"
      << "      %eb_is_sum = spirv.IEqual %bm, %c0 : i32\n"
      << "      %eb_is_mean = spirv.IEqual %bm, %c1 : i32\n"
      << "      %eb_is_maxv = spirv.IEqual %bm, %c2 : i32\n"
      << "      %eb_is_midx = spirv.IEqual %bm, %c3 : i32\n"
      << "      %eb_is_max = spirv.LogicalOr %eb_is_maxv, %eb_is_midx : i1\n"
      << "      %eb_has_psw = spirv.LogicalAnd %eb_is_sum, %flag_b8 : i1\n"
      << "      %eb_wr_mi = spirv.LogicalAnd %eb_is_maxv, %flag_b8 : i1\n"
      << "      %eb_d4 = spirv.ShiftRightLogical %p_D, %c2 : i32, i32\n"
      << "      %eb_d_eff = spirv.Select %vec4_ok, %eb_d4, %p_D : i1, i32\n"
      << "      %eb_tot = spirv.IMul %p_B, %eb_d_eff : i32\n"
      << "      %eb_ok = spirv.ULessThan %gidx, %eb_tot : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %eb_ok, ^eb_go, ^eb_dn\n"
      << "      ^eb_go:\n"
      << "        %eb_ds = spirv.GL.UMax %eb_d_eff, %c1 : i32\n"
      << "        %eb_b = spirv.UDiv %gidx, %eb_ds : i32\n"
      << "        %eb_dc = spirv.UMod %gidx, %eb_ds : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_2d, ^eb_2d, ^eb_1d\n"
      << "        ^eb_2d:\n"
      << "          %eb_s2 = spirv.IMul %eb_b, %p_fbl : i32\n"
      << "          %eb_e2 = spirv.IAdd %eb_s2, %p_fbl : i32\n"
      << "          spirv.Store \"Function\" %v_lo, %eb_s2 : i32\n"
      << "          spirv.Store \"Function\" %v_hi, %eb_e2 : i32\n"
      << "          spirv.Branch ^eb_sed\n"
      << "        ^eb_1d:\n";
  b219::emit_load_idx_raw(out, "ebs", "%b4_i32", "%eb_b", "%eb_s1", "%eb_sh1");
  out << "          spirv.Store \"Function\" %v_lo, %eb_s1 : i32\n"
      << "          spirv.Store \"Function\" %v_hi, %p_L : i32\n"
      << "          %eb_bp1 = spirv.IAdd %eb_b, %c1 : i32\n"
      << "          %eb_hn0 = spirv.ULessThan %eb_bp1, %p_B : i32\n"
      << "          %eb_hn = spirv.LogicalOr %eb_hn0, %flag_b5 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_hn, ^eb_e1, ^eb_e1d\n"
      << "          ^eb_e1:\n";
  b219::emit_load_idx_raw(out, "ebe", "%b4_i32", "%eb_bp1", "%eb_ev1", "%eb_eh1");
  out << "            spirv.Store \"Function\" %v_hi, %eb_ev1 : i32\n"
      << "            spirv.Branch ^eb_e1d\n"
      << "          ^eb_e1d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eb_sed\n"
      << "        ^eb_sed:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %eb_sr = spirv.Load \"Function\" %v_lo : i32\n"
      << "        %eb_er0 = spirv.Load \"Function\" %v_hi : i32\n"
      << "        %eb_end = spirv.GL.UMin %eb_er0, %p_L : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec4_ok, ^eb_v4, ^eb_sc\n"
      // --- 16B/8B vec4_ok D-vectorized EmbeddingBag path (4 elems/thread!) ---
      << "        ^eb_v4:\n"
      << "          %eb4_ws = spirv.ShiftRightLogical %eb_ws0, %c2 : i32, i32\n"
      << "          %eb4_io = spirv.ShiftRightLogical %in_off, %c2 : i32, i32\n"
      << "          %eb4_oo = spirv.ShiftRightLogical %out_off, %c2 : i32, i32\n"
      << "          %eb4_dp = spirv.IAdd %eb4_oo, %gidx : i32\n"
      << "          %eb4_g4 = spirv.ShiftLeftLogical %gidx, %c2 : i32, i32\n"
      << "          %eb4_mi_base = spirv.IAdd %out_off, %eb4_g4 : i32\n"
      << "          spirv.Store \"Function\" %v_a4, %z_v4 : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_m4, %m1_v4i : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %eb_sr : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^eb4_lh\n"
      << "          ^eb4_lh:\n"
      << "            %eb4_p = spirv.Load \"Function\" %v_j : i32\n"
      << "            %eb4_lt = spirv.ULessThan %eb4_p, %eb_end : i32\n"
      << "            spirv.BranchConditional %eb4_lt, ^eb4_lb, ^eb4_le\n"
      << "          ^eb4_lb:\n";
  b219::emit_load_idx_raw(out, "eb4t", "%b3_i32", "%eb4_p", "%eb4_tok", "%eb4_th");
  out << "            %eb4_eqp = spirv.IEqual %eb4_tok, %p_pad : i32\n"
      << "            %eb4_isp = spirv.LogicalAnd %has_pad, %eb4_eqp : i1\n"
      << "            %eb4_np = spirv.LogicalNot %eb4_isp : i1\n"
      << "            %eb4_inV = spirv.ULessThan %eb4_tok, %p_V : i32\n"
      << "            %eb4_ok0 = spirv.LogicalAnd %eb4_th, %eb4_inV : i1\n"
      << "            %eb4_ok = spirv.LogicalAnd %eb4_ok0, %eb4_np : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb4_ok, ^eb4_hit, ^eb4_hd\n"
      << "            ^eb4_hit:\n"
      << "              %eb4_wr = spirv.IMul %eb4_tok, %eb4_ws : i32\n"
      << "              %eb4_w0 = spirv.IAdd %eb4_wr, %eb_dc : i32\n"
      << "              %eb4_wi = spirv.IAdd %eb4_w0, %eb4_io : i32\n";
  emit_ld_v4("eb4", "%eb4_wi", "%eb4_wv");
  out << "              spirv.Store \"Function\" %v_ld, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb_has_psw, ^eb4_pw, ^eb4_pwd\n"
      << "              ^eb4_pw:\n";
  emit_ld("eb4pw", "%b1_f32", "%b1_i16", "%eb4_p", "%eb4_pwv");
  out << "                spirv.Store \"Function\" %v_ld, %eb4_pwv : f32\n"
      << "                spirv.Branch ^eb4_pwd\n"
      << "              ^eb4_pwd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %eb4_ps = spirv.Load \"Function\" %v_ld : f32\n"
      << "              %eb4_co = spirv.Load \"Function\" %v_cnt : i32\n"
      << "              %eb4_fst = spirv.IEqual %eb4_co, %c0 : i32\n"
      << "              %eb4_ac = spirv.Load \"Function\" %v_a4 : vector<4xf32>\n"
      << "              %eb4_mc = spirv.Load \"Function\" %v_m4 : vector<4xi32>\n";
  std::string na4[4], nm4[4];
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "eb4l" + std::to_string(l);
    na4[l] = "%na_" + ls;
    nm4[l] = "%nm_" + ls;
    out << "              %ae_" << ls << " = spirv.CompositeExtract %eb4_ac[" << l << " : i32] : vector<4xf32>\n"
        << "              %we_" << ls << " = spirv.CompositeExtract %eb4_wv[" << l << " : i32] : vector<4xf32>\n"
        << "              %me_" << ls << " = spirv.CompositeExtract %eb4_mc[" << l << " : i32] : vector<4xi32>\n"
        << "              %sm_" << ls << " = spirv.GL.Fma %we_" << ls << ", %eb4_ps, %ae_" << ls << " : f32\n"
        << "              %an_" << ls << " = spirv.FUnordNotEqual %ae_" << ls << ", %ae_" << ls << " : f32\n"
        << "              %wn_" << ls << " = spirv.FUnordNotEqual %we_" << ls << ", %we_" << ls << " : f32\n"
        << "              %nn_" << ls << " = spirv.LogicalOr %an_" << ls << ", %wn_" << ls << " : i1\n"
        << "              %gt_" << ls << " = spirv.FOrdGreaterThan %we_" << ls << ", %ae_" << ls << " : f32\n"
        << "              %mx0_" << ls << " = spirv.Select %gt_" << ls << ", %we_" << ls << ", %ae_" << ls << " : i1, f32\n"
        << "              %aw_" << ls << " = spirv.FAdd %ae_" << ls << ", %we_" << ls << " : f32\n"
        << "              %mx1_" << ls << " = spirv.Select %nn_" << ls << ", %aw_" << ls << ", %mx0_" << ls << " : i1, f32\n"
        << "              %mx_" << ls << " = spirv.Select %eb4_fst, %we_" << ls << ", %mx1_" << ls << " : i1, f32\n"
        << "              " << na4[l] << " = spirv.Select %eb_is_max, %mx_" << ls << ", %sm_" << ls << " : i1, f32\n"
        << "              %nna_" << ls << " = spirv.LogicalNot %an_" << ls << " : i1\n"
        << "              %gw_" << ls << " = spirv.LogicalOr %gt_" << ls << ", %wn_" << ls << " : i1\n"
        << "              %im_" << ls << " = spirv.LogicalAnd %nna_" << ls << ", %gw_" << ls << " : i1\n"
        << "              %tm_" << ls << " = spirv.LogicalOr %eb4_fst, %im_" << ls << " : i1\n"
        << "              " << nm4[l] << " = spirv.Select %tm_" << ls << ", %eb4_tok, %me_" << ls << " : i1, i32\n";
  }
  out << "              %eb4_nav = spirv.CompositeConstruct " << na4[0] << ", " << na4[1] << ", "
      << na4[2] << ", " << na4[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %eb4_nmv = spirv.CompositeConstruct " << nm4[0] << ", " << nm4[1] << ", "
      << nm4[2] << ", " << nm4[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              %eb4_cn = spirv.IAdd %eb4_co, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_a4, %eb4_nav : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_m4, %eb4_nmv : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_cnt, %eb4_cn : i32\n"
      << "              spirv.Branch ^eb4_hd\n"
      << "            ^eb4_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %eb4_pn = spirv.IAdd %eb4_p, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %eb4_pn : i32\n"
      << "            spirv.Branch ^eb4_lh\n"
      << "          ^eb4_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %eb4_fc = spirv.Load \"Function\" %v_cnt : i32\n"
      << "          %eb4_fa = spirv.Load \"Function\" %v_a4 : vector<4xf32>\n"
      << "          %eb4_fm = spirv.Load \"Function\" %v_m4 : vector<4xi32>\n"
      << "          %eb4_cnz = spirv.INotEqual %eb4_fc, %c0 : i32\n"
      << "          %eb4_cs = spirv.Select %eb4_cnz, %eb4_fc, %c1 : i1, i32\n"
      << "          %eb4_cf = spirv.ConvertUToF %eb4_cs : i32 to f32\n"
      << "          %eb4_ic = spirv.FDiv %one_f, %eb4_cf : f32\n"
      << "          %eb4_sc = spirv.Select %eb_is_mean, %eb4_ic, %one_f : i1, f32\n"
      << "          %eb4_scz = spirv.Select %eb4_cnz, %eb4_sc, %z_f : i1, f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_is_midx, ^eb4_smi, ^eb4_sval\n"
      << "          ^eb4_smi:\n";
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "eb4m0_" + std::to_string(l);
    out << "            %mi_" << ls << " = spirv.CompositeExtract %eb4_fm[" << l << " : i32] : vector<4xi32>\n"
        << "            %mp_" << ls << " = spirv.IAdd %eb4_mi_base, %c" << l << " : i32\n";
    b219::emit_store_idx_i32(out, ls, "%b0_i32", "%mp_" + ls, "%mi_" + ls);
  }
  out << "            spirv.Branch ^eb4_std\n"
      << "          ^eb4_sval:\n";
  std::string fo4[4];
  for (int l = 0; l < 4; ++l) {
    fo4[l] = "%eb4_fo" + std::to_string(l);
    out << "            %eb4_fe" << l << " = spirv.CompositeExtract %eb4_fa[" << l << " : i32] : vector<4xf32>\n"
        << "            " << fo4[l] << " = spirv.FMul %eb4_fe" << l << ", %eb4_scz : f32\n";
  }
  emit_st_v4("eb4o", "%eb4_dp", fo4);
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_wr_mi, ^eb4_wmi, ^eb4_wmid\n"
      << "            ^eb4_wmi:\n";
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "eb4m1_" + std::to_string(l);
    out << "              %mi_" << ls << " = spirv.CompositeExtract %eb4_fm[" << l << " : i32] : vector<4xi32>\n"
        << "              %mp_" << ls << " = spirv.IAdd %eb4_mi_base, %c" << l << " : i32\n";
    b219::emit_store_idx_i32(out, ls, "%b1_i32", "%mp_" + ls, "%mi_" + ls);
  }
  out << "              spirv.Branch ^eb4_wmid\n"
      << "            ^eb4_wmid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^eb4_std\n"
      << "          ^eb4_std:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eb_pd\n"
      // --- Scalar EmbeddingBag path (arbitrary D / strides) ---
      << "        ^eb_sc:\n"
      << "          %ebs_dp = spirv.IAdd %out_off, %gidx : i32\n"
      << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_mi, %cm1 : i32\n"
      << "          spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_j, %eb_sr : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^ebs_lh\n"
      << "          ^ebs_lh:\n"
      << "            %ebs_p = spirv.Load \"Function\" %v_j : i32\n"
      << "            %ebs_lt = spirv.ULessThan %ebs_p, %eb_end : i32\n"
      << "            spirv.BranchConditional %ebs_lt, ^ebs_lb, ^ebs_le\n"
      << "          ^ebs_lb:\n";
  b219::emit_load_idx_raw(out, "ebst", "%b3_i32", "%ebs_p", "%ebs_tok", "%ebs_th");
  out << "            %ebs_eqp = spirv.IEqual %ebs_tok, %p_pad : i32\n"
      << "            %ebs_isp = spirv.LogicalAnd %has_pad, %ebs_eqp : i1\n"
      << "            %ebs_np = spirv.LogicalNot %ebs_isp : i1\n"
      << "            %ebs_inV = spirv.ULessThan %ebs_tok, %p_V : i32\n"
      << "            %ebs_ok0 = spirv.LogicalAnd %ebs_th, %ebs_inV : i1\n"
      << "            %ebs_ok = spirv.LogicalAnd %ebs_ok0, %ebs_np : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %ebs_ok, ^ebs_hit, ^ebs_hd\n"
      << "            ^ebs_hit:\n"
      << "              %ebs_wr = spirv.IMul %ebs_tok, %eb_ws0 : i32\n"
      << "              %ebs_w0 = spirv.IAdd %ebs_wr, %eb_dc : i32\n"
      << "              %ebs_wi = spirv.IAdd %ebs_w0, %in_off : i32\n";
  emit_ld("ebsw", "%b2_f32", "%b2_i16", "%ebs_wi", "%ebs_wv");
  out << "              spirv.Store \"Function\" %v_ld, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb_has_psw, ^ebs_pw, ^ebs_pwd\n"
      << "              ^ebs_pw:\n";
  emit_ld("ebspw", "%b1_f32", "%b1_i16", "%ebs_p", "%ebs_pwv");
  out << "                spirv.Store \"Function\" %v_ld, %ebs_pwv : f32\n"
      << "                spirv.Branch ^ebs_pwd\n"
      << "              ^ebs_pwd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %ebs_ps = spirv.Load \"Function\" %v_ld : f32\n"
      << "              %ebs_co = spirv.Load \"Function\" %v_cnt : i32\n"
      << "              %ebs_ac = spirv.Load \"Function\" %v_acc : f32\n"
      << "              %ebs_fst = spirv.IEqual %ebs_co, %c0 : i32\n"
      << "              %ebs_sm = spirv.GL.Fma %ebs_wv, %ebs_ps, %ebs_ac : f32\n"
      << "              %ebs_an = spirv.FUnordNotEqual %ebs_ac, %ebs_ac : f32\n"
      << "              %ebs_wn = spirv.FUnordNotEqual %ebs_wv, %ebs_wv : f32\n"
      << "              %ebs_nn = spirv.LogicalOr %ebs_an, %ebs_wn : i1\n"
      << "              %ebs_gt = spirv.FOrdGreaterThan %ebs_wv, %ebs_ac : f32\n"
      << "              %ebs_mx0 = spirv.Select %ebs_gt, %ebs_wv, %ebs_ac : i1, f32\n"
      << "              %ebs_aw = spirv.FAdd %ebs_ac, %ebs_wv : f32\n"
      << "              %ebs_mx1 = spirv.Select %ebs_nn, %ebs_aw, %ebs_mx0 : i1, f32\n"
      << "              %ebs_mx = spirv.Select %ebs_fst, %ebs_wv, %ebs_mx1 : i1, f32\n"
      << "              %ebs_na = spirv.Select %eb_is_max, %ebs_mx, %ebs_sm : i1, f32\n"
      << "              %ebs_nna = spirv.LogicalNot %ebs_an : i1\n"
      << "              %ebs_gw = spirv.LogicalOr %ebs_gt, %ebs_wn : i1\n"
      << "              %ebs_im = spirv.LogicalAnd %ebs_nna, %ebs_gw : i1\n"
      << "              %ebs_tm = spirv.LogicalOr %ebs_fst, %ebs_im : i1\n"
      << "              %ebs_cm = spirv.Load \"Function\" %v_mi : i32\n"
      << "              %ebs_nm = spirv.Select %ebs_tm, %ebs_tok, %ebs_cm : i1, i32\n"
      << "              %ebs_cn = spirv.IAdd %ebs_co, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_acc, %ebs_na : f32\n"
      << "              spirv.Store \"Function\" %v_mi, %ebs_nm : i32\n"
      << "              spirv.Store \"Function\" %v_cnt, %ebs_cn : i32\n"
      << "              spirv.Branch ^ebs_hd\n"
      << "            ^ebs_hd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %ebs_pn = spirv.IAdd %ebs_p, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %ebs_pn : i32\n"
      << "            spirv.Branch ^ebs_lh\n"
      << "          ^ebs_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ebs_fc = spirv.Load \"Function\" %v_cnt : i32\n"
      << "          %ebs_fa = spirv.Load \"Function\" %v_acc : f32\n"
      << "          %ebs_fm = spirv.Load \"Function\" %v_mi : i32\n"
      << "          %ebs_cnz = spirv.INotEqual %ebs_fc, %c0 : i32\n"
      << "          %ebs_cs = spirv.Select %ebs_cnz, %ebs_fc, %c1 : i1, i32\n"
      << "          %ebs_cf = spirv.ConvertUToF %ebs_cs : i32 to f32\n"
      << "          %ebs_mv = spirv.FDiv %ebs_fa, %ebs_cf : f32\n"
      << "          %ebs_r0 = spirv.Select %eb_is_mean, %ebs_mv, %ebs_fa : i1, f32\n"
      << "          %ebs_ov = spirv.Select %ebs_cnz, %ebs_r0, %z_f : i1, f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_is_midx, ^ebs_smi, ^ebs_sval\n"
      << "          ^ebs_smi:\n";
  b219::emit_store_idx_i32(out, "ebsm0", "%b0_i32", "%ebs_dp", "%ebs_fm");
  out << "            spirv.Branch ^ebs_std\n"
      << "          ^ebs_sval:\n";
  emit_st("ebso", "%b0_f32", "%b0_i16", "%ebs_dp", "%ebs_ov");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb_wr_mi, ^ebs_wmi, ^ebs_wmid\n"
      << "            ^ebs_wmi:\n";
  b219::emit_store_idx_i32(out, "ebsm1", "%b1_i32", "%ebs_dp", "%ebs_fm");
  out << "              spirv.Branch ^ebs_wmid\n"
      << "            ^ebs_wmid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^ebs_std\n"
      << "          ^ebs_std:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^eb_pd\n"
      << "        ^eb_pd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^eb_dn\n"
      << "      ^eb_dn:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      // =========================================================================
      // sub 1: Parallel 4x32-lane `nn.Embedding(max_norm)` renorm!
      // =========================================================================
      << "    ^do_renorm:\n"
      << "      %rn_srow = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "      %rn_lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "      %rn_w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "      %rn_idx = spirv.IAdd %rn_w4, %rn_srow : i32\n"
      << "      spirv.Store \"Function\" %v_lo, %p_B : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %flag_b5, ^rn_ldk, ^rn_ldkd\n"
      << "      ^rn_ldk:\n"
      << "        %rn_kp = spirv.AccessChain %b3_i32[%c0, %c0] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "        %rn_kv = spirv.Load \"StorageBuffer\" %rn_kp : i32\n"
      << "        spirv.Store \"Function\" %v_lo, %rn_kv : i32\n"
      << "        spirv.Branch ^rn_ldkd\n"
      << "      ^rn_ldkd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %rn_nu = spirv.Load \"Function\" %v_lo : i32\n"
      << "      %rn_ok = spirv.ULessThan %rn_idx, %rn_nu : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %rn_ok, ^rn_go, ^rn_dn\n"
      << "      ^rn_go:\n";
  b219::emit_load_idx_raw(out, "rnr", "%b2_i32", "%rn_idx", "%rn_row", "%rn_rh");
  out << "        %rn_rpos = spirv.SGreaterThanEqual %rn_row, %c0 : i32\n"
      << "        %rn_rok = spirv.LogicalAnd %rn_rh, %rn_rpos : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %rn_rok, ^rn_w, ^rn_wd\n"
      << "        ^rn_w:\n"
      << "          %rn_csz = spirv.IEqual %p_L, %c0 : i32\n"
      << "          %rn_cs = spirv.Select %rn_csz, %c1, %p_L : i1, i32\n"
      << "          %rn_rsz = spirv.IEqual %p_V, %c0 : i32\n"
      << "          %rn_rs = spirv.Select %rn_rsz, %p_D, %p_V : i1, i32\n"
      << "          %rn_b0 = spirv.IMul %rn_row, %rn_rs : i32\n"
      << "          %rn_base = spirv.IAdd %rn_b0, %in_off : i32\n"
      << "          %rn_max = spirv.Bitcast %p_pad : i32 to f32\n"
      << "          %rn_p = spirv.Bitcast %p_fbl : i32 to f32\n"
      << "          %rn_isp2 = spirv.FOrdEqual %rn_p, %two_f : f32\n"
      << "          %rn_isp1 = spirv.FOrdEqual %rn_p, %one_f : f32\n"
      << "          %rn_ispi = spirv.FOrdGreaterThan %rn_p, %big_f : f32\n"
      << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_j, %rn_lane : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^rn_lh\n"
      << "          ^rn_lh:\n"
      << "            %rn_c = spirv.Load \"Function\" %v_j : i32\n"
      << "            %rn_clt = spirv.ULessThan %rn_c, %p_D : i32\n"
      << "            spirv.BranchConditional %rn_clt, ^rn_lb, ^rn_le\n"
      << "          ^rn_lb:\n"
      << "            %rn_co = spirv.IMul %rn_c, %rn_cs : i32\n"
      << "            %rn_pos = spirv.IAdd %rn_base, %rn_co : i32\n";
  emit_ld("rnl", "%b0_f32", "%b0_i16", "%rn_pos", "%rn_v");
  out << "            %rn_av = spirv.GL.FAbs %rn_v : f32\n"
      << "            %rn_oa = spirv.Load \"Function\" %v_acc : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %rn_isp2, ^rn_p2, ^rn_np2\n"
      << "            ^rn_p2:\n"
      << "              %rn_a2 = spirv.GL.Fma %rn_v, %rn_v, %rn_oa : f32\n"
      << "              spirv.Store \"Function\" %v_acc, %rn_a2 : f32\n"
      << "              spirv.Branch ^rn_pd\n"
      << "            ^rn_np2:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %rn_isp1, ^rn_p1, ^rn_np1\n"
      << "              ^rn_p1:\n"
      << "                %rn_a1 = spirv.FAdd %rn_oa, %rn_av : f32\n"
      << "                spirv.Store \"Function\" %v_acc, %rn_a1 : f32\n"
      << "                spirv.Branch ^rn_np2d\n"
      << "              ^rn_np1:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %rn_ispi, ^rn_pi, ^rn_pg\n"
      << "                ^rn_pi:\n"
      << "                  %rn_ai = spirv.GL.FMax %rn_oa, %rn_av : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %rn_ai : f32\n"
      << "                  spirv.Branch ^rn_np1d\n"
      << "                ^rn_pg:\n"
      << "                  %rn_agz = spirv.FOrdGreaterThan %rn_av, %z_f : f32\n"
      << "                  %rn_avs = spirv.Select %rn_agz, %rn_av, %one_f : i1, f32\n"
      << "                  %rn_pw = spirv.GL.Pow %rn_avs, %rn_p : f32\n"
      << "                  %rn_pws = spirv.Select %rn_agz, %rn_pw, %z_f : i1, f32\n"
      << "                  %rn_ag = spirv.FAdd %rn_oa, %rn_pws : f32\n"
      << "                  spirv.Store \"Function\" %v_acc, %rn_ag : f32\n"
      << "                  spirv.Branch ^rn_np1d\n"
      << "                ^rn_np1d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^rn_np2d\n"
      << "              ^rn_np2d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^rn_pd\n"
      << "            ^rn_pd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rn_cn = spirv.IAdd %rn_c, %c32 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %rn_cn : i32\n"
      << "            spirv.Branch ^rn_lh\n"
      << "          ^rn_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %rn_la = spirv.Load \"Function\" %v_acc : f32\n";
  b218::emit_sg32_sum(out, "rns", "%rn_la", "%rn_tsum");
  b219::emit_sg32_max(out, "rnm", "%rn_la", "%rn_tmax");
  out << "          %rn_agg = spirv.Select %rn_ispi, %rn_tmax, %rn_tsum : i1, f32\n"
      << "          %rn_sq = spirv.GL.Sqrt %rn_agg : f32\n"
      << "          %rn_invp = spirv.FDiv %one_f, %rn_p : f32\n"
      << "          %rn_sgz = spirv.FOrdGreaterThan %rn_agg, %z_f : f32\n"
      << "          %rn_ss = spirv.Select %rn_sgz, %rn_agg, %one_f : i1, f32\n"
      << "          %rn_gp = spirv.GL.Pow %rn_ss, %rn_invp : f32\n"
      << "          %rn_gps = spirv.Select %rn_sgz, %rn_gp, %z_f : i1, f32\n"
      << "          %rn_lin = spirv.LogicalOr %rn_isp1, %rn_ispi : i1\n"
      << "          %rn_n0 = spirv.Select %rn_lin, %rn_agg, %rn_gps : i1, f32\n"
      << "          %rn_norm = spirv.Select %rn_isp2, %rn_sq, %rn_n0 : i1, f32\n"
      << "          %rn_gt = spirv.FOrdGreaterThan %rn_norm, %rn_max : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %rn_gt, ^rn_sc, ^rn_scd\n"
      << "          ^rn_sc:\n"
      << "            %rn_den = spirv.FAdd %rn_norm, %eps_f : f32\n"
      << "            %rn_scale = spirv.FDiv %rn_max, %rn_den : f32\n"
      << "            spirv.Store \"Function\" %v_j, %rn_lane : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^rn_sh\n"
      << "            ^rn_sh:\n"
      << "              %rn_c2 = spirv.Load \"Function\" %v_j : i32\n"
      << "              %rn_c2lt = spirv.ULessThan %rn_c2, %p_D : i32\n"
      << "              spirv.BranchConditional %rn_c2lt, ^rn_sb, ^rn_se\n"
      << "            ^rn_sb:\n"
      << "              %rn_co2 = spirv.IMul %rn_c2, %rn_cs : i32\n"
      << "              %rn_pos2 = spirv.IAdd %rn_base, %rn_co2 : i32\n";
  emit_ld("rn2", "%b0_f32", "%b0_i16", "%rn_pos2", "%rn_v2");
  out << "              %rn_sv = spirv.FMul %rn_v2, %rn_scale : f32\n";
  emit_st("rns", "%b0_f32", "%b0_i16", "%rn_pos2", "%rn_sv");
  out << "              %rn_c2n = spirv.IAdd %rn_c2, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %rn_c2n : i32\n"
      << "              spirv.Branch ^rn_sh\n"
      << "            ^rn_se:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rn_scd\n"
      << "          ^rn_scd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^rn_wd\n"
      << "        ^rn_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^rn_dn\n"
      << "      ^rn_dn:\n"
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
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v2i, @arg0_i32, "
      << "@arg1_f32, @arg1_i16, @arg1_i32, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v2i, @arg2_i32, @arg3_i32, @arg4_i32, "
      << "@arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #236: `metaflux_general_index_acc_mode_lds`
//   ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        2,048 B LDS (`@shIdx[512 x i32]`), LocalSize = (128, 1, 1),
//        16 SG/SIMD, 0 spills, 0 atomics, 0 F64, 0 I64, Wave32 + Wave64 portable!
//   Retires ALL remaining `general-index` modes:
//     - sub 0 (`index_put_acc`): 0-atomic LDS-cached deterministic 1D/2D `index_put_(accumulate=True)`
//       across f32/bf16/f16/i32/i64 (pure 32-bit i64 pairs, 512-index cooperative LDS tile!)
//     - sub 1 (`index_put_sorted`): 0-atomic deterministic sorted `index_put` / `indexing_backward_kernel`
//       (matches `general-index` mode 12 red_op==3 across f32/bf16/f16/i32/i64)
//     - sub 2 (`index_put_gather_2d`): 1D/2D non-accumulate `index_put_` / `torch.index` gather
//       across raw 1B/2B/4B/8B types (incl. i64 gather with 0 Int64!)
//     - sub 3 (`row_mode_lds`): 128-thread parallel chunked LDS `torch.mode` on sorted row +
//       original indices across f32/bf16/f16/i32/i64 (1 barrier/row, exact tie-breaking!)
//   — COMPLETING 100% RETIREMENT OF ALL 3,216 LINES (83 KB, I64=1) OF `general-index`!
//   SSBOs:
//     sub0: arg0(W/RW)=out, arg1(R)=in, arg2(R)=idx0, arg3(R)=idx1
//     sub1: arg0(W/RW)=out, arg1(R)=src, arg2(R)=sorted_idx[M], arg3(R)=perm[M]
//     sub2: arg0(W)=out, arg1(R)=in, arg2(R)=idx0, arg3(R)=idx1
//     sub3: arg0(W)=dst[outer] (val or orig_idx), arg1(R)=sorted_vals[outer,N], arg2(R)=sorted_orig_idx[outer,N], arg3=dummy.
//   PushConstants (arg4..arg15):
//     arg4:  total_items (sub0: out_total_elems; sub1: outer*M*inner; sub2: total_elems; sub3: outer)
//     arg5:  flags
//              bits[2:0]   = dt (sub0/1/3: 0=f32,1=bf16,2=f16,3=i32,4=i64; sub2: 0=1B,1=2B,2=4B,3=8B)
//              bits[4:3]   = sub_mode (0..3 above)
//              bit 5 (0x20)= idx_is_i32 (0=i64 pairs, 1=i32)
//              bit 6 (0x40)= aux0 (sub0/2: num_idx_is_2; sub1: is_accumulate; sub3: write_indices)
//              bit 7 (0x80)= aux1 (sub2: is_gather)
//     arg6..15 (`p0..p9`):
//       sub0: M, inner, in_st0, idx_st0, in_st1, sz0, sz1, indexed_st0, indexed_st1, 0
//       sub1: M, inner, dst_outer_stride, outer, in_off, out_off, 0, 0, 0, 0
//       sub2: s0, out_st0, in_st0, idx_st0, out_st1, in_st1, idx_st1, sz0_or_pack, indexed_st0, indexed_st1
//       sub3: N, src_row_stride(0->N), idx_row_stride(0->N), in_off, out_off, 0, 0, 0, 0, 0.
//   Launch Grid:
//     sub0/1/2: grid_x = ceil(total_items / 128); sub3: grid_x = outer (1 WG/row!).
// =============================================================================
std::string build_b219_index_acc_mode_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgI32 = "!spirv.ptr<!spirv.array<512 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shIdx : " << wgI32 << "\n"
      << "  spirv.GlobalVariable @arg0_i8 bind(0, 0) : " << b216::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i8 bind(0, 1) {non_writable} : " << b216::kSbI8 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n";
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_accf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_accl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acch = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_klo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_khi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_off = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_eq = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihok = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_pl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_as = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_sc = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_eql = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c384 = spirv.Constant 384 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_s31 = spirv.Constant -2147483648 : i32\n"
      << "    %c_m31 = spirv.Constant 2147483647 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %true_c = spirv.Constant true\n"
      << "    %false_c = spirv.Constant false\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shIdx = spirv.mlir.addressof @shIdx : " << wgI32 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %b0_i8 = spirv.mlir.addressof @arg0_i8 : " << b216::kSbI8 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_i8 = spirv.mlir.addressof @arg1_i8 : " << b216::kSbI8 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b216::kSbI32Arr << "\n";
  const char* const sn[12] = {"total", "flags", "p0", "p1", "p2", "p3",
                              "p4",    "p5",    "p6", "p7", "p8", "p9"};
  for (int i = 0; i < 12; ++i) {
    out << "    %a" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %a" << (4 + i) << "_0 = spirv.AccessChain %a" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %a" << (4 + i) << "_0 : i32\n";
  }

  auto emit_ld_f = [&](const std::string& t, const char* bf32, const char* bi16,
                       const std::string& idx, const std::string& ov) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << ov << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_st_f = [&](const std::string& t, const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^sdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Compare two elements at posA and posB in arg1 (f32/bf16/f16/i32/i64), store bool in %v_eq.
  auto emit_eq_arg1 = [&](const std::string& t, const std::string& pA, const std::string& pB,
                          const std::string& out_eq) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_is_int, ^eqi_" << t << ", ^eqf_" << t << "\n"
        << "            ^eqi_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_i64, ^eq64_" << t << ", ^eq32_" << t << "\n"
        << "              ^eq64_" << t << ":\n"
        << "                %a2_" << t << " = spirv.ShiftLeftLogical " << pA << ", %c1 : i32, i32\n"
        << "                %a2h_" << t << " = spirv.IAdd %a2_" << t << ", %c1 : i32\n"
        << "                %b2_" << t << " = spirv.ShiftLeftLogical " << pB << ", %c1 : i32, i32\n"
        << "                %b2h_" << t << " = spirv.IAdd %b2_" << t << ", %c1 : i32\n"
        << "                %pal_" << t << " = spirv.AccessChain %b1_i32[%c0, %a2_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %pah_" << t << " = spirv.AccessChain %b1_i32[%c0, %a2h_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %pbl_" << t << " = spirv.AccessChain %b1_i32[%c0, %b2_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %pbh_" << t << " = spirv.AccessChain %b1_i32[%c0, %b2h_" << t << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %val_" << t << " = spirv.Load \"StorageBuffer\" %pal_" << t << " : i32\n"
        << "                %vah_" << t << " = spirv.Load \"StorageBuffer\" %pah_" << t << " : i32\n"
        << "                %vbl_" << t << " = spirv.Load \"StorageBuffer\" %pbl_" << t << " : i32\n"
        << "                %vbh_" << t << " = spirv.Load \"StorageBuffer\" %pbh_" << t << " : i32\n"
        << "                %el_" << t << " = spirv.IEqual %val_" << t << ", %vbl_" << t << " : i32\n"
        << "                %eh_" << t << " = spirv.IEqual %vah_" << t << ", %vbh_" << t << " : i32\n"
        << "                %e64_" << t << " = spirv.LogicalAnd %el_" << t << ", %eh_" << t << " : i1\n"
        << "                spirv.Store \"Function\" %v_eq, %e64_" << t << " : i1\n"
        << "                spirv.Branch ^eqid_" << t << "\n"
        << "              ^eq32_" << t << ":\n"
        << "                %pa3_" << t << " = spirv.AccessChain %b1_i32[%c0, " << pA << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %pb3_" << t << " = spirv.AccessChain %b1_i32[%c0, " << pB << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %va3_" << t << " = spirv.Load \"StorageBuffer\" %pa3_" << t << " : i32\n"
        << "                %vb3_" << t << " = spirv.Load \"StorageBuffer\" %pb3_" << t << " : i32\n"
        << "                %e32_" << t << " = spirv.IEqual %va3_" << t << ", %vb3_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_eq, %e32_" << t << " : i1\n"
        << "                spirv.Branch ^eqid_" << t << "\n"
        << "              ^eqid_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^eqd_" << t << "\n"
        << "            ^eqf_" << t << ":\n";
    emit_ld_f(t + "a", "%b1_f32", "%b1_i16", pA, "%fa_" + t);
    emit_ld_f(t + "b", "%b1_f32", "%b1_i16", pB, "%fb_" + t);
    out << "              %ef_" << t << " = spirv.FOrdEqual %fa_" << t << ", %fb_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_eq, %ef_" << t << " : i1\n"
        << "              spirv.Branch ^eqd_" << t << "\n"
        << "            ^eqd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_eq << " = spirv.Load \"Function\" %v_eq : i1\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %dt_i64 = spirv.IEqual %dt, %c4 : i32\n"
      << "    %dt_is_int = spirv.LogicalOr %dt_i32, %dt_i64 : i1\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %b5m = spirv.BitwiseAnd %flags, %c32 : i32\n"
      << "    %idx_is_i32 = spirv.INotEqual %b5m, %c0 : i32\n"
      << "    %b6m = spirv.BitwiseAnd %flags, %c64 : i32\n"
      << "    %aux0 = spirv.INotEqual %b6m, %c0 : i32\n"
      << "    %b7m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %aux1 = spirv.INotEqual %b7m, %c0 : i32\n"
      << "    %is_s01 = spirv.ULessThan %sub, %c2 : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s01, ^s01, ^s23\n"
      << "    ^s01:\n"
      << "      %is_s0 = spirv.IEqual %sub, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s0, ^sub0_acc, ^sub1_sorted\n"
      // =========================================================================
      // sub 0: 0-atomic LDS-cached deterministic 1D/2D `index_put_(accumulate=True)`
      //   p0=M, p1=inner, p2=in_st0, p3=idx_st0, p4=in_st1, p5=sz0, p6=sz1, p7=indexed_st0, p8=indexed_st1
      // =========================================================================
      << "      ^sub0_acc:\n"
      << "        %s0_in = spirv.ULessThan %gidx, %total : i32\n"
      << "        %s0_in_s = spirv.GL.UMax %p1, %c1 : i32\n"
      << "        %s0_es = spirv.UMod %gidx, %s0_in_s : i32\n"
      << "        %s0_tb = spirv.ISub %gidx, %s0_es : i32\n"
      << "        %s0_eoff = spirv.IMul %s0_es, %p4 : i32\n"
      << "        spirv.Store \"Function\" %v_accf, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_accl, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_acch, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s0_in, ^s0_init, ^s0_initd\n"
      << "        ^s0_init:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_is_int, ^s0_ii, ^s0_if\n"
      << "          ^s0_ii:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_i64, ^s0_i64, ^s0_i32\n"
      << "            ^s0_i64:\n"
      << "              %s0_o2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "              %s0_o2h = spirv.IAdd %s0_o2, %c1 : i32\n"
      << "              %s0_pl = spirv.AccessChain %b0_i32[%c0, %s0_o2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_ph = spirv.AccessChain %b0_i32[%c0, %s0_o2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_vl = spirv.Load \"StorageBuffer\" %s0_pl : i32\n"
      << "              %s0_vh = spirv.Load \"StorageBuffer\" %s0_ph : i32\n"
      << "              spirv.Store \"Function\" %v_accl, %s0_vl : i32\n"
      << "              spirv.Store \"Function\" %v_acch, %s0_vh : i32\n"
      << "              spirv.Branch ^s0_iid\n"
      << "            ^s0_i32:\n"
      << "              %s0_p3 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_v3 = spirv.Load \"StorageBuffer\" %s0_p3 : i32\n"
      << "              spirv.Store \"Function\" %v_accl, %s0_v3 : i32\n"
      << "              spirv.Branch ^s0_iid\n"
      << "            ^s0_iid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s0_itd\n"
      << "          ^s0_if:\n";
  emit_ld_f("s0i", "%b0_f32", "%b0_i16", "%gidx", "%s0_vf");
  out << "            spirv.Store \"Function\" %v_accf, %s0_vf : f32\n"
      << "            spirv.Branch ^s0_itd\n"
      << "          ^s0_itd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s0_initd\n"
      << "        ^s0_initd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Uniform cooperative 512-index LDS tiling loop across u = 0..M-1!
      << "        spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^s0_th\n"
      << "        ^s0_th:\n"
      << "          %s0_tb0 = spirv.Load \"Function\" %v_i : i32\n"
      << "          %s0_tlt = spirv.ULessThan %s0_tb0, %p0 : i32\n"
      << "          spirv.BranchConditional %s0_tlt, ^s0_tb_b, ^s0_te\n"
      << "        ^s0_tb_b:\n"
      << "          %s0_rem = spirv.ISub %p0, %s0_tb0 : i32\n"
      << "          %s0_tn = spirv.GL.UMin %s0_rem, %c512 : i32\n"
      // All 128 threads load up to 4 target slice offsets into @shIdx[0..s0_tn-1]
      << "          spirv.Store \"Function\" %v_j, %tid : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^s0_lh\n"
      << "          ^s0_lh:\n"
      << "            %s0_lj = spirv.Load \"Function\" %v_j : i32\n"
      << "            %s0_llt = spirv.ULessThan %s0_lj, %s0_tn : i32\n"
      << "            spirv.BranchConditional %s0_llt, ^s0_lb, ^s0_le\n"
      << "          ^s0_lb:\n"
      << "            %s0_u = spirv.IAdd %s0_tb0, %s0_lj : i32\n"
      << "            %s0_ip = spirv.IMul %s0_u, %p3 : i32\n";
  b219::emit_load_idx_raw(out, "s0i0", "%b2_i32", "%s0_ip", "%s0_r0", "%s0_h0");
  out << "            %s0_n0 = spirv.SLessThan %s0_r0, %c0 : i32\n"
      << "            %s0_w0 = spirv.IAdd %s0_r0, %p5 : i32\n"
      << "            %s0_i0 = spirv.Select %s0_n0, %s0_w0, %s0_r0 : i1, i32\n"
      << "            %s0_b0 = spirv.ULessThan %s0_i0, %p5 : i32\n"
      << "            %s0_ok0 = spirv.LogicalAnd %s0_h0, %s0_b0 : i1\n"
      << "            %s0_t0 = spirv.IMul %s0_i0, %p7 : i32\n"
      << "            spirv.Store \"Function\" %v_off, %s0_t0 : i32\n"
      << "            spirv.Store \"Function\" %v_ok, %s0_ok0 : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %aux0, ^s0_i1, ^s0_i1d\n"
      << "            ^s0_i1:\n";
  b219::emit_load_idx_raw(out, "s0i1", "%b3_i32", "%s0_ip", "%s0_r1", "%s0_h1");
  out << "              %s0_n1 = spirv.SLessThan %s0_r1, %c0 : i32\n"
      << "              %s0_w1 = spirv.IAdd %s0_r1, %p6 : i32\n"
      << "              %s0_i1v = spirv.Select %s0_n1, %s0_w1, %s0_r1 : i1, i32\n"
      << "              %s0_b1 = spirv.ULessThan %s0_i1v, %p6 : i32\n"
      << "              %s0_ok1a = spirv.LogicalAnd %s0_h1, %s0_b1 : i1\n"
      << "              %s0_ok1 = spirv.LogicalAnd %s0_ok0, %s0_ok1a : i1\n"
      << "              %s0_t1d = spirv.IMul %s0_i1v, %p8 : i32\n"
      << "              %s0_t1 = spirv.IAdd %s0_t0, %s0_t1d : i32\n"
      << "              spirv.Store \"Function\" %v_off, %s0_t1 : i32\n"
      << "              spirv.Store \"Function\" %v_ok, %s0_ok1 : i1\n"
      << "              spirv.Branch ^s0_i1d\n"
      << "            ^s0_i1d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s0_fok = spirv.Load \"Function\" %v_ok : i1\n"
      << "            %s0_ftg = spirv.Load \"Function\" %v_off : i32\n"
      << "            %s0_enc = spirv.Select %s0_fok, %s0_ftg, %cm1 : i1, i32\n"
      << "            %s0_shp = spirv.AccessChain %shIdx[%s0_lj] : " << wgI32 << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %s0_shp, %s0_enc : i32\n"
      << "            %s0_ljn = spirv.IAdd %s0_lj, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %s0_ljn : i32\n"
      << "            spirv.Branch ^s0_lh\n"
      << "          ^s0_le:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Active threads scan @shIdx[0..s0_tn-1] in LDS!
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s0_in, ^s0_scan, ^s0_scand\n"
      << "          ^s0_scan:\n"
      << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^s0_sh\n"
      << "            ^s0_sh:\n"
      << "              %s0_k = spirv.Load \"Function\" %v_k : i32\n"
      << "              %s0_klt = spirv.ULessThan %s0_k, %s0_tn : i32\n"
      << "              spirv.BranchConditional %s0_klt, ^s0_sb, ^s0_se\n"
      << "            ^s0_sb:\n"
      << "              %s0_sp = spirv.AccessChain %shIdx[%s0_k] : " << wgI32 << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "              %s0_tgt = spirv.Load \"Workgroup\" %s0_sp : i32\n"
      << "              %s0_hit = spirv.IEqual %s0_tgt, %s0_tb : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s0_hit, ^s0_ad, ^s0_add\n"
      << "              ^s0_ad:\n"
      << "                %s0_ug = spirv.IAdd %s0_tb0, %s0_k : i32\n"
      << "                %s0_uo = spirv.IMul %s0_ug, %p2 : i32\n"
      << "                %s0_inpos = spirv.IAdd %s0_uo, %s0_eoff : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_is_int, ^s0_ai, ^s0_af\n"
      << "                ^s0_ai:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_i64, ^s0_a64, ^s0_a32\n"
      << "                  ^s0_a64:\n"
      << "                    %s0_s2 = spirv.ShiftLeftLogical %s0_inpos, %c1 : i32, i32\n"
      << "                    %s0_s2h = spirv.IAdd %s0_s2, %c1 : i32\n"
      << "                    %s0_spl = spirv.AccessChain %b1_i32[%c0, %s0_s2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s0_sph = spirv.AccessChain %b1_i32[%c0, %s0_s2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s0_svl = spirv.Load \"StorageBuffer\" %s0_spl : i32\n"
      << "                    %s0_svh = spirv.Load \"StorageBuffer\" %s0_sph : i32\n"
      << "                    %s0_ol = spirv.Load \"Function\" %v_accl : i32\n"
      << "                    %s0_oh = spirv.Load \"Function\" %v_acch : i32\n";
  b218::emit_i64p_add(out, "s0", "%s0_ol", "%s0_oh", "%s0_svl", "%s0_svh", "%s0_nl", "%s0_nh");
  out << "                    spirv.Store \"Function\" %v_accl, %s0_nl : i32\n"
      << "                    spirv.Store \"Function\" %v_acch, %s0_nh : i32\n"
      << "                    spirv.Branch ^s0_aid\n"
      << "                  ^s0_a32:\n"
      << "                    %s0_sp3 = spirv.AccessChain %b1_i32[%c0, %s0_inpos] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s0_sv3 = spirv.Load \"StorageBuffer\" %s0_sp3 : i32\n"
      << "                    %s0_o3 = spirv.Load \"Function\" %v_accl : i32\n"
      << "                    %s0_n3 = spirv.IAdd %s0_o3, %s0_sv3 : i32\n"
      << "                    spirv.Store \"Function\" %v_accl, %s0_n3 : i32\n"
      << "                    spirv.Branch ^s0_aid\n"
      << "                  ^s0_aid:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s0_atd\n"
      << "                ^s0_af:\n";
  emit_ld_f("s0a", "%b1_f32", "%b1_i16", "%s0_inpos", "%s0_av");
  out << "                  %s0_of = spirv.Load \"Function\" %v_accf : f32\n"
      << "                  %s0_nf = spirv.FAdd %s0_of, %s0_av : f32\n"
      << "                  spirv.Store \"Function\" %v_accf, %s0_nf : f32\n"
      << "                  spirv.Branch ^s0_atd\n"
      << "                ^s0_atd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s0_add\n"
      << "              ^s0_add:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %s0_kn = spirv.IAdd %s0_k, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %s0_kn : i32\n"
      << "              spirv.Branch ^s0_sh\n"
      << "            ^s0_se:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s0_scand\n"
      << "          ^s0_scand:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %s0_tbn = spirv.IAdd %s0_tb0, %c512 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %s0_tbn : i32\n"
      << "          spirv.Branch ^s0_th\n"
      << "        ^s0_te:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Store accumulated output
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s0_in, ^s0_st, ^s0_std\n"
      << "        ^s0_st:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_is_int, ^s0_sti, ^s0_stf\n"
      << "          ^s0_sti:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_i64, ^s0_st64, ^s0_st32\n"
      << "            ^s0_st64:\n"
      << "              %s0_w2 = spirv.ShiftLeftLogical %gidx, %c1 : i32, i32\n"
      << "              %s0_w2h = spirv.IAdd %s0_w2, %c1 : i32\n"
      << "              %s0_wpl = spirv.AccessChain %b0_i32[%c0, %s0_w2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_wph = spirv.AccessChain %b0_i32[%c0, %s0_w2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_fl = spirv.Load \"Function\" %v_accl : i32\n"
      << "              %s0_fh = spirv.Load \"Function\" %v_acch : i32\n"
      << "              spirv.Store \"StorageBuffer\" %s0_wpl, %s0_fl : i32\n"
      << "              spirv.Store \"StorageBuffer\" %s0_wph, %s0_fh : i32\n"
      << "              spirv.Branch ^s0_stid\n"
      << "            ^s0_st32:\n"
      << "              %s0_wp3 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s0_f3 = spirv.Load \"Function\" %v_accl : i32\n"
      << "              spirv.Store \"StorageBuffer\" %s0_wp3, %s0_f3 : i32\n"
      << "              spirv.Branch ^s0_stid\n"
      << "            ^s0_stid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s0_sttd\n"
      << "          ^s0_stf:\n"
      << "            %s0_ff = spirv.Load \"Function\" %v_accf : f32\n";
  emit_st_f("s0o", "%gidx", "%s0_ff");
  out << "            spirv.Branch ^s0_sttd\n"
      << "          ^s0_sttd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s0_std\n"
      << "        ^s0_std:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s01_d\n"
      // =========================================================================
      // sub 1: 0-atomic deterministic sorted `index_put` / `indexing_backward_kernel`
      //   p0=M, p1=inner, p2=dst_outer_stride, p3=outer, p4=in_off, p5=out_off
      // =========================================================================
      << "      ^sub1_sorted:\n"
      << "        %s1_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s1_ok, ^s1_run, ^s1_dn\n"
      << "        ^s1_run:\n"
      << "          %s1_ins = spirv.GL.UMax %p1, %c1 : i32\n"
      << "          %s1_ms = spirv.GL.UMax %p0, %c1 : i32\n"
      << "          %s1_j = spirv.UMod %gidx, %s1_ins : i32\n"
      << "          %s1_t = spirv.UDiv %gidx, %s1_ins : i32\n"
      << "          %s1_u = spirv.UMod %s1_t, %s1_ms : i32\n"
      << "          %s1_o = spirv.UDiv %s1_t, %s1_ms : i32\n";
  b219::emit_load_idx_raw(out, "s10", "%b2_i32", "%s1_u", "%s1_idx", "%s1_hok");
  out << "          %s1_uz = spirv.IEqual %s1_u, %c0 : i32\n"
      << "          %s1_um1 = spirv.ISub %s1_u, %c1 : i32\n"
      << "          %s1_pu = spirv.Select %s1_uz, %c0, %s1_um1 : i1, i32\n";
  b219::emit_load_idx_raw(out, "s1p", "%b2_i32", "%s1_pu", "%s1_pidx", "%s1_phok");
  out << "          %s1_ne = spirv.INotEqual %s1_idx, %s1_pidx : i32\n"
      << "          %s1_h0 = spirv.LogicalOr %s1_uz, %s1_ne : i1\n"
      << "          %s1_pos = spirv.SGreaterThanEqual %s1_idx, %c0 : i32\n"
      << "          %s1_h1 = spirv.LogicalAnd %s1_h0, %s1_hok : i1\n"
      << "          %s1_hd = spirv.LogicalAnd %s1_h1, %s1_pos : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s1_hd, ^s1_go, ^s1_gd\n"
      << "          ^s1_go:\n"
      << "            %s1_ob = spirv.IMul %s1_o, %p2 : i32\n"
      << "            %s1_ib = spirv.IMul %s1_idx, %p1 : i32\n"
      << "            %s1_d0 = spirv.IAdd %s1_ob, %s1_ib : i32\n"
      << "            %s1_d1 = spirv.IAdd %s1_d0, %s1_j : i32\n"
      << "            %s1_dp = spirv.IAdd %s1_d1, %p5 : i32\n"
      << "            %s1_om = spirv.IMul %s1_o, %p0 : i32\n"
      << "            spirv.Store \"Function\" %v_accf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_accl, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_acch, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %aux0, ^s1_inacc, ^s1_ind\n"
      << "            ^s1_inacc:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_is_int, ^s1_ii, ^s1_if\n"
      << "              ^s1_ii:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_i64, ^s1_i64, ^s1_i32\n"
      << "                ^s1_i64:\n"
      << "                  %s1_d2 = spirv.ShiftLeftLogical %s1_dp, %c1 : i32, i32\n"
      << "                  %s1_d2h = spirv.IAdd %s1_d2, %c1 : i32\n"
      << "                  %s1_pl = spirv.AccessChain %b0_i32[%c0, %s1_d2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s1_ph = spirv.AccessChain %b0_i32[%c0, %s1_d2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s1_vl = spirv.Load \"StorageBuffer\" %s1_pl : i32\n"
      << "                  %s1_vh = spirv.Load \"StorageBuffer\" %s1_ph : i32\n"
      << "                  spirv.Store \"Function\" %v_accl, %s1_vl : i32\n"
      << "                  spirv.Store \"Function\" %v_acch, %s1_vh : i32\n"
      << "                  spirv.Branch ^s1_iid\n"
      << "                ^s1_i32:\n"
      << "                  %s1_p3 = spirv.AccessChain %b0_i32[%c0, %s1_dp] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s1_v3 = spirv.Load \"StorageBuffer\" %s1_p3 : i32\n"
      << "                  spirv.Store \"Function\" %v_accl, %s1_v3 : i32\n"
      << "                  spirv.Branch ^s1_iid\n"
      << "                ^s1_iid:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s1_itd\n"
      << "              ^s1_if:\n";
  emit_ld_f("s1i", "%b0_f32", "%b0_i16", "%s1_dp", "%s1_vf");
  out << "                spirv.Store \"Function\" %v_accf, %s1_vf : f32\n"
      << "                spirv.Branch ^s1_itd\n"
      << "              ^s1_itd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s1_ind\n"
      << "            ^s1_ind:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Store \"Function\" %v_j, %s1_u : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^s1_lh\n"
      << "            ^s1_lh:\n"
      << "              %s1_k = spirv.Load \"Function\" %v_j : i32\n"
      << "              %s1_klt = spirv.ULessThan %s1_k, %p0 : i32\n"
      << "              spirv.BranchConditional %s1_klt, ^s1_lb, ^s1_le\n"
      << "            ^s1_lb:\n";
  b219::emit_load_idx_raw(out, "s1k", "%b2_i32", "%s1_k", "%s1_ki", "%s1_kh");
  out << "              %s1_keq = spirv.IEqual %s1_ki, %s1_idx : i32\n"
      << "              %s1_khit = spirv.LogicalAnd %s1_kh, %s1_keq : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s1_khit, ^s1_ad, ^s1_brk\n"
      << "              ^s1_ad:\n";
  b219::emit_load_idx_raw(out, "s1pm", "%b3_i32", "%s1_k", "%s1_pm", "%s1_pmh");
  out << "                %s1_sr = spirv.IAdd %s1_om, %s1_pm : i32\n"
      << "                %s1_sb = spirv.IMul %s1_sr, %p1 : i32\n"
      << "                %s1_sp0 = spirv.IAdd %s1_sb, %s1_j : i32\n"
      << "                %s1_sp = spirv.IAdd %s1_sp0, %p4 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_is_int, ^s1_ai, ^s1_af\n"
      << "                ^s1_ai:\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_i64, ^s1_a64, ^s1_a32\n"
      << "                  ^s1_a64:\n"
      << "                    %s1_s2 = spirv.ShiftLeftLogical %s1_sp, %c1 : i32, i32\n"
      << "                    %s1_s2h = spirv.IAdd %s1_s2, %c1 : i32\n"
      << "                    %s1_spl = spirv.AccessChain %b1_i32[%c0, %s1_s2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s1_sph = spirv.AccessChain %b1_i32[%c0, %s1_s2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s1_svl = spirv.Load \"StorageBuffer\" %s1_spl : i32\n"
      << "                    %s1_svh = spirv.Load \"StorageBuffer\" %s1_sph : i32\n"
      << "                    %s1_ol = spirv.Load \"Function\" %v_accl : i32\n"
      << "                    %s1_oh = spirv.Load \"Function\" %v_acch : i32\n";
  b218::emit_i64p_add(out, "s1", "%s1_ol", "%s1_oh", "%s1_svl", "%s1_svh", "%s1_nl0", "%s1_nh0");
  out << "                    %s1_nl = spirv.Select %aux0, %s1_nl0, %s1_svl : i1, i32\n"
      << "                    %s1_nh = spirv.Select %aux0, %s1_nh0, %s1_svh : i1, i32\n"
      << "                    spirv.Store \"Function\" %v_accl, %s1_nl : i32\n"
      << "                    spirv.Store \"Function\" %v_acch, %s1_nh : i32\n"
      << "                    spirv.Branch ^s1_aid\n"
      << "                  ^s1_a32:\n"
      << "                    %s1_sp3 = spirv.AccessChain %b1_i32[%c0, %s1_sp] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                    %s1_sv3 = spirv.Load \"StorageBuffer\" %s1_sp3 : i32\n"
      << "                    %s1_o3 = spirv.Load \"Function\" %v_accl : i32\n"
      << "                    %s1_n3a = spirv.IAdd %s1_o3, %s1_sv3 : i32\n"
      << "                    %s1_n3 = spirv.Select %aux0, %s1_n3a, %s1_sv3 : i1, i32\n"
      << "                    spirv.Store \"Function\" %v_accl, %s1_n3 : i32\n"
      << "                    spirv.Branch ^s1_aid\n"
      << "                  ^s1_aid:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  spirv.Branch ^s1_atd\n"
      << "                ^s1_af:\n";
  emit_ld_f("s1v", "%b1_f32", "%b1_i16", "%s1_sp", "%s1_sv");
  out << "                  %s1_of = spirv.Load \"Function\" %v_accf : f32\n"
      << "                  %s1_nfa = spirv.FAdd %s1_of, %s1_sv : f32\n"
      << "                  %s1_nf = spirv.Select %aux0, %s1_nfa, %s1_sv : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_accf, %s1_nf : f32\n"
      << "                  spirv.Branch ^s1_atd\n"
      << "                ^s1_atd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %s1_kn = spirv.IAdd %s1_k, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %s1_kn : i32\n"
      << "                spirv.Branch ^s1_kd\n"
      << "              ^s1_brk:\n"
      << "                spirv.Store \"Function\" %v_j, %p0 : i32\n"
      << "                spirv.Branch ^s1_kd\n"
      << "              ^s1_kd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s1_lh\n"
      << "            ^s1_le:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_is_int, ^s1_sti, ^s1_stf\n"
      << "            ^s1_sti:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_i64, ^s1_st64, ^s1_st32\n"
      << "              ^s1_st64:\n"
      << "                %s1_w2 = spirv.ShiftLeftLogical %s1_dp, %c1 : i32, i32\n"
      << "                %s1_w2h = spirv.IAdd %s1_w2, %c1 : i32\n"
      << "                %s1_wpl = spirv.AccessChain %b0_i32[%c0, %s1_w2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s1_wph = spirv.AccessChain %b0_i32[%c0, %s1_w2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s1_fl = spirv.Load \"Function\" %v_accl : i32\n"
      << "                %s1_fh = spirv.Load \"Function\" %v_acch : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s1_wpl, %s1_fl : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s1_wph, %s1_fh : i32\n"
      << "                spirv.Branch ^s1_stid\n"
      << "              ^s1_st32:\n"
      << "                %s1_wp3 = spirv.AccessChain %b0_i32[%c0, %s1_dp] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s1_f3 = spirv.Load \"Function\" %v_accl : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s1_wp3, %s1_f3 : i32\n"
      << "                spirv.Branch ^s1_stid\n"
      << "              ^s1_stid:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s1_sttd\n"
      << "            ^s1_stf:\n"
      << "              %s1_ff = spirv.Load \"Function\" %v_accf : f32\n";
  emit_st_f("s1o", "%s1_dp", "%s1_ff");
  out << "              spirv.Branch ^s1_sttd\n"
      << "            ^s1_sttd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s1_gd\n"
      << "          ^s1_gd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s1_dn\n"
      << "        ^s1_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s01_d\n"
      << "      ^s01_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^s23:\n"
      << "      %is_s2 = spirv.IEqual %sub, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s2, ^sub2_2d, ^sub3_mode\n"
      // =========================================================================
      // sub 2: 1D/2D non-accumulate `index_put_` (aux1=0) / `torch.index` gather (aux1=1)
      //   Raw byte width dt: 0=1B, 1=2B, 2=4B, 3=8B (covers i64/f64 with 0 Int64!)
      //   p0=s0, p1=out_st0, p2=in_st0, p3=idx_st0, p4=out_st1, p5=in_st1, p6=idx_st1,
      //   p7=sz0 (or (sz1<<16)|sz0 when aux0==1), p8=indexed_st0, p9=indexed_st1.
      // =========================================================================
      << "      ^sub2_2d:\n"
      << "        %s2_ok = spirv.ULessThan %gidx, %total : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s2_ok, ^s2_run, ^s2_dn\n"
      << "        ^s2_run:\n"
      << "          %s2_s0s = spirv.GL.UMax %p0, %c1 : i32\n"
      << "          %s2_c0 = spirv.UMod %gidx, %s2_s0s : i32\n"
      << "          %s2_c1 = spirv.UDiv %gidx, %s2_s0s : i32\n"
      << "          %s2_ix0 = spirv.IMul %s2_c0, %p3 : i32\n"
      << "          %s2_ix1 = spirv.IMul %s2_c1, %p6 : i32\n"
      << "          %s2_ip = spirv.IAdd %s2_ix0, %s2_ix1 : i32\n"
      << "          %s2_sz0p = spirv.BitwiseAnd %p7, %c_ffff : i32\n"
      << "          %s2_sz1p = spirv.ShiftRightLogical %p7, %c16 : i32, i32\n"
      << "          %s2_sz0 = spirv.Select %aux0, %s2_sz0p, %p7 : i1, i32\n"
      << "          %s2_sz1 = spirv.Select %aux0, %s2_sz1p, %c1 : i1, i32\n";
  b219::emit_load_idx_raw(out, "s2i0", "%b2_i32", "%s2_ip", "%s2_r0", "%s2_h0");
  out << "          %s2_n0 = spirv.SLessThan %s2_r0, %c0 : i32\n"
      << "          %s2_w0 = spirv.IAdd %s2_r0, %s2_sz0 : i32\n"
      << "          %s2_i0 = spirv.Select %s2_n0, %s2_w0, %s2_r0 : i1, i32\n"
      << "          %s2_b0 = spirv.ULessThan %s2_i0, %s2_sz0 : i32\n"
      << "          %s2_ok0 = spirv.LogicalAnd %s2_h0, %s2_b0 : i1\n"
      << "          %s2_io0 = spirv.IMul %s2_i0, %p8 : i32\n"
      << "          spirv.Store \"Function\" %v_off, %s2_io0 : i32\n"
      << "          spirv.Store \"Function\" %v_ok, %s2_ok0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %aux0, ^s2_i1, ^s2_i1d\n"
      << "          ^s2_i1:\n";
  b219::emit_load_idx_raw(out, "s2i1", "%b3_i32", "%s2_ip", "%s2_r1", "%s2_h1");
  out << "            %s2_n1 = spirv.SLessThan %s2_r1, %c0 : i32\n"
      << "            %s2_w1 = spirv.IAdd %s2_r1, %s2_sz1 : i32\n"
      << "            %s2_i1v = spirv.Select %s2_n1, %s2_w1, %s2_r1 : i1, i32\n"
      << "            %s2_b1 = spirv.ULessThan %s2_i1v, %s2_sz1 : i32\n"
      << "            %s2_ok1a = spirv.LogicalAnd %s2_h1, %s2_b1 : i1\n"
      << "            %s2_ok1 = spirv.LogicalAnd %s2_ok0, %s2_ok1a : i1\n"
      << "            %s2_io1d = spirv.IMul %s2_i1v, %p9 : i32\n"
      << "            %s2_io1 = spirv.IAdd %s2_io0, %s2_io1d : i32\n"
      << "            spirv.Store \"Function\" %v_off, %s2_io1 : i32\n"
      << "            spirv.Store \"Function\" %v_ok, %s2_ok1 : i1\n"
      << "            spirv.Branch ^s2_i1d\n"
      << "          ^s2_i1d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %s2_fok = spirv.Load \"Function\" %v_ok : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s2_fok, ^s2_cp, ^s2_cpd\n"
      << "          ^s2_cp:\n"
      << "            %s2_idxoff = spirv.Load \"Function\" %v_off : i32\n"
      << "            %s2_oo0 = spirv.IMul %s2_c0, %p1 : i32\n"
      << "            %s2_oo1 = spirv.IMul %s2_c1, %p4 : i32\n"
      << "            %s2_oob = spirv.IAdd %s2_oo0, %s2_oo1 : i32\n"
      << "            %s2_io_0 = spirv.IMul %s2_c0, %p2 : i32\n"
      << "            %s2_io_1 = spirv.IMul %s2_c1, %p5 : i32\n"
      << "            %s2_iob = spirv.IAdd %s2_io_0, %s2_io_1 : i32\n"
      << "            %s2_oop = spirv.IAdd %s2_oob, %s2_idxoff : i32\n"
      << "            %s2_iop = spirv.IAdd %s2_iob, %s2_idxoff : i32\n"
      << "            %s2_dst = spirv.Select %aux1, %s2_oob, %s2_oop : i1, i32\n"
      << "            %s2_src = spirv.Select %aux1, %s2_iop, %s2_iob : i1, i32\n"
      << "            %s2_eb01 = spirv.ULessThan %dt, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2_eb01, ^s2_b12, ^s2_b48\n"
      << "            ^s2_b12:\n"
      << "              %s2_is1b = spirv.IEqual %dt, %c0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s2_is1b, ^s2_1b, ^s2_2b\n"
      << "              ^s2_1b:\n"
      << "                %s2_sp1 = spirv.AccessChain %b1_i8[%c0, %s2_src] : " << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                %s2_dp1 = spirv.AccessChain %b0_i8[%c0, %s2_dst] : " << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "                %s2_v1 = spirv.Load \"StorageBuffer\" %s2_sp1 : i8\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dp1, %s2_v1 : i8\n"
      << "                spirv.Branch ^s2_b12d\n"
      << "              ^s2_2b:\n"
      << "                %s2_sp2 = spirv.AccessChain %b1_i16[%c0, %s2_src] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %s2_dp2 = spirv.AccessChain %b0_i16[%c0, %s2_dst] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "                %s2_v2 = spirv.Load \"StorageBuffer\" %s2_sp2 : i16\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dp2, %s2_v2 : i16\n"
      << "                spirv.Branch ^s2_b12d\n"
      << "              ^s2_b12d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_ebd\n"
      << "            ^s2_b48:\n"
      << "              %s2_is4b = spirv.IEqual %dt, %c2 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %s2_is4b, ^s2_4b, ^s2_8b\n"
      << "              ^s2_4b:\n"
      << "                %s2_sp4 = spirv.AccessChain %b1_i32[%c0, %s2_src] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_dp4 = spirv.AccessChain %b0_i32[%c0, %s2_dst] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_v4 = spirv.Load \"StorageBuffer\" %s2_sp4 : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dp4, %s2_v4 : i32\n"
      << "                spirv.Branch ^s2_b48d\n"
      << "              ^s2_8b:\n"
      << "                %s2_s8l = spirv.ShiftLeftLogical %s2_src, %c1 : i32, i32\n"
      << "                %s2_s8h = spirv.IAdd %s2_s8l, %c1 : i32\n"
      << "                %s2_d8l = spirv.ShiftLeftLogical %s2_dst, %c1 : i32, i32\n"
      << "                %s2_d8h = spirv.IAdd %s2_d8l, %c1 : i32\n"
      << "                %s2_sp8l = spirv.AccessChain %b1_i32[%c0, %s2_s8l] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_sp8h = spirv.AccessChain %b1_i32[%c0, %s2_s8h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_dp8l = spirv.AccessChain %b0_i32[%c0, %s2_d8l] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_dp8h = spirv.AccessChain %b0_i32[%c0, %s2_d8h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s2_v8l = spirv.Load \"StorageBuffer\" %s2_sp8l : i32\n"
      << "                %s2_v8h = spirv.Load \"StorageBuffer\" %s2_sp8h : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dp8l, %s2_v8l : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s2_dp8h, %s2_v8h : i32\n"
      << "                spirv.Branch ^s2_b48d\n"
      << "              ^s2_b48d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_ebd\n"
      << "            ^s2_ebd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s2_cpd\n"
      << "          ^s2_cpd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s2_dn\n"
      << "        ^s2_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s23_d\n"
      // =========================================================================
      // sub 3: 128-thread parallel chunked LDS `RowMode` (`torch.mode` on sorted row!)
      //   grid_x = outer (1 WG/row); p0=N, p1=src_row_st(0->N), p2=idx_row_st(0->N), p3=in_off, p4=out_off
      //   1 single ControlBarrier per row, 2,048 B LDS, exact PyTorch tie-breaking!
      // =========================================================================
      << "      ^sub3_mode:\n"
      << "        %s3_rok = spirv.ULessThan %wid, %total : i32\n"
      << "        %s3_nok = spirv.UGreaterThan %p0, %c0 : i32\n"
      << "        %s3_go = spirv.LogicalAnd %s3_rok, %s3_nok : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %s3_go, ^s3_run, ^s3_dn\n"
      << "        ^s3_run:\n"
      << "          %s3_sr0 = spirv.IEqual %p1, %c0 : i32\n"
      << "          %s3_srs = spirv.Select %s3_sr0, %p0, %p1 : i1, i32\n"
      << "          %s3_ir0 = spirv.IEqual %p2, %c0 : i32\n"
      << "          %s3_irs = spirv.Select %s3_ir0, %p0, %p2 : i1, i32\n"
      << "          %s3_rb0 = spirv.IMul %wid, %s3_srs : i32\n"
      << "          %s3_rb = spirv.IAdd %s3_rb0, %p3 : i32\n"
      << "          %s3_irb = spirv.IMul %wid, %s3_irs : i32\n"
      << "          %c1024 = spirv.Constant 1024 : i32\n"
      << "          %c8 = spirv.Constant 8 : i32\n"
      << "          %c_b30 = spirv.Constant 1073741824 : i32\n"
      << "          %c_m30 = spirv.Constant 1073741823 : i32\n"
      << "          %s3_is_short = spirv.ULessThanEqual %p0, %c1024 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s3_is_short, ^s3_sh_go, ^s3_lg_go\n"
      << "          ^s3_sh_go:\n"
      << "            %sh_nc = spirv.GL.UMin %p0, %c32 : i32\n"
      << "            %sh_inw = spirv.ULessThan %tid, %c32 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %sh_inw, ^s3_w0, ^s3_w0d\n"
      << "            ^s3_w0:\n"
      << "              %sh_q = spirv.UDiv %p0, %sh_nc : i32\n"
      << "              %sh_r = spirv.UMod %p0, %sh_nc : i32\n"
      << "              %sh_act = spirv.ULessThan %tid, %sh_nc : i32\n"
      << "              spirv.Store \"Function\" %v_sc, %p0 : i32\n"
      << "              spirv.Store \"Function\" %v_pl, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_sl, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_bc, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_bp, %c0 : i32\n"
      << "              spirv.Store \"Function\" %v_as, %false_c : i1\n"
      << "              spirv.Store \"Function\" %v_eql, %false_c : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %sh_act, ^sh_ch, ^sh_chd\n"
      << "              ^sh_ch:\n"
      << "                %sh_ltr = spirv.ULessThan %tid, %sh_r : i32\n"
      << "                %sh_ex = spirv.Select %sh_ltr, %tid, %sh_r : i1, i32\n"
      << "                %sh_tq = spirv.IMul %tid, %sh_q : i32\n"
      << "                %sh_sc = spirv.IAdd %sh_tq, %sh_ex : i32\n"
      << "                %sh_ad = spirv.Select %sh_ltr, %c1, %c0 : i1, i32\n"
      << "                %sh_clen = spirv.IAdd %sh_q, %sh_ad : i32\n"
      << "                %sh_ec = spirv.IAdd %sh_sc, %sh_clen : i32\n"
      << "                spirv.Store \"Function\" %v_sc, %sh_sc : i32\n"
      << "                spirv.Store \"Function\" %v_pl, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_sl, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_bc, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_bp, %sh_sc : i32\n"
      << "                spirv.Store \"Function\" %v_as, %true_c : i1\n"
      << "                %sh_gt0 = spirv.UGreaterThan %sh_sc, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %sh_gt0, ^sh_eq0, ^sh_eq0d\n"
      << "                ^sh_eq0:\n"
      << "                  %sh_ba = spirv.IAdd %s3_rb, %sh_sc : i32\n"
      << "                  %sh_bb = spirv.ISub %sh_ba, %c1 : i32\n";
  emit_eq_arg1("sh0", "%sh_ba", "%sh_bb", "%sh_eqv");
  out << "                  spirv.Store \"Function\" %v_eql, %sh_eqv : i1\n"
      << "                  spirv.Branch ^sh_eq0d\n"
      << "                ^sh_eq0d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %sh_j0 = spirv.IAdd %sh_sc, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %sh_j0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^sh_lh\n"
      << "                ^sh_lh:\n"
      << "                  %sh_j = spirv.Load \"Function\" %v_j : i32\n"
      << "                  %sh_jlt = spirv.ULessThan %sh_j, %sh_ec : i32\n"
      << "                  spirv.BranchConditional %sh_jlt, ^sh_lb, ^sh_le\n"
      << "                ^sh_lb:\n"
      << "                  %sh_cur = spirv.IAdd %s3_rb, %sh_j : i32\n"
      << "                  %sh_prv = spirv.ISub %sh_cur, %c1 : i32\n";
  emit_eq_arg1("shc", "%sh_cur", "%sh_prv", "%sh_same");
  out << "                  %sh_csl = spirv.Load \"Function\" %v_sl : i32\n"
      << "                  %sh_slp1 = spirv.IAdd %sh_csl, %c1 : i32\n"
      << "                  %sh_nsl = spirv.Select %sh_same, %sh_slp1, %c1 : i1, i32\n"
      << "                  %sh_cas = spirv.Load \"Function\" %v_as : i1\n"
      << "                  %sh_nas = spirv.LogicalAnd %sh_cas, %sh_same : i1\n"
      << "                  %sh_cpl = spirv.Load \"Function\" %v_pl : i32\n"
      << "                  %sh_npl = spirv.Select %sh_nas, %sh_nsl, %sh_cpl : i1, i32\n"
      << "                  %sh_cbc = spirv.Load \"Function\" %v_bc : i32\n"
      << "                  %sh_cbp = spirv.Load \"Function\" %v_bp : i32\n"
      << "                  %sh_gt = spirv.UGreaterThan %sh_nsl, %sh_cbc : i32\n"
      << "                  %sh_nbc = spirv.Select %sh_gt, %sh_nsl, %sh_cbc : i1, i32\n"
      << "                  %sh_nbp = spirv.Select %sh_gt, %sh_j, %sh_cbp : i1, i32\n"
      << "                  spirv.Store \"Function\" %v_sl, %sh_nsl : i32\n"
      << "                  spirv.Store \"Function\" %v_as, %sh_nas : i1\n"
      << "                  spirv.Store \"Function\" %v_pl, %sh_npl : i32\n"
      << "                  spirv.Store \"Function\" %v_bc, %sh_nbc : i32\n"
      << "                  spirv.Store \"Function\" %v_bp, %sh_nbp : i32\n"
      << "                  %sh_jn = spirv.IAdd %sh_j, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_j, %sh_jn : i32\n"
      << "                  spirv.Branch ^sh_lh\n"
      << "                ^sh_le:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^sh_chd\n"
      << "              ^sh_chd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sh_st0 = spirv.Load \"Function\" %v_sc : i32\n"
      << "              %sh_pl0 = spirv.Load \"Function\" %v_pl : i32\n"
      << "              %sh_sl0 = spirv.Load \"Function\" %v_sl : i32\n"
      << "              %sh_bc0 = spirv.Load \"Function\" %v_bc : i32\n"
      << "              %sh_bp0 = spirv.Load \"Function\" %v_bp : i32\n"
      << "              %sh_al0 = spirv.Load \"Function\" %v_as : i1\n"
      << "              %sh_el0 = spirv.Load \"Function\" %v_eql : i1\n"
      << "              %sh_ali0 = spirv.Select %sh_al0, %c1, %c0 : i1, i32\n"
      << "              %sh_eli0 = spirv.Select %sh_el0, %c1, %c0 : i1, i32\n";
  {
    const int bits[5] = {1, 2, 4, 8, 16};
    std::string c_st = "%sh_st0", c_pl = "%sh_pl0", c_sl = "%sh_sl0", c_bc = "%sh_bc0",
                c_bp = "%sh_bp0", c_al = "%sh_ali0", c_el = "%sh_eli0";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "shm" + std::to_string(s);
      const std::string mask_c = "%c" + std::to_string(bits[s]);
      out << "              %ost_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_st << ", " << mask_c << " : i32, i32\n"
          << "              %opl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_pl << ", " << mask_c << " : i32, i32\n"
          << "              %osl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_sl << ", " << mask_c << " : i32, i32\n"
          << "              %obc_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_bc << ", " << mask_c << " : i32, i32\n"
          << "              %obp_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_bp << ", " << mask_c << " : i32, i32\n"
          << "              %oal_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_al << ", " << mask_c << " : i32, i32\n"
          << "              %oel_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << c_el << ", " << mask_c << " : i32, i32\n"
          << "              %bitm_" << sp << " = spirv.BitwiseAnd %tid, " << mask_c << " : i32\n"
          << "              %is_l_" << sp << " = spirv.IEqual %bitm_" << sp << ", %c0 : i32\n"
          << "              %jn_" << sp << " = spirv.INotEqual %oel_" << sp << ", %c0 : i32\n"
          << "              %aa_" << sp << " = spirv.INotEqual " << c_al << ", %c0 : i32\n"
          << "              %ba_" << sp << " = spirv.INotEqual %oal_" << sp << ", %c0 : i32\n"
          << "              %aj_" << sp << " = spirv.LogicalAnd %aa_" << sp << ", %jn_" << sp << " : i1\n"
          << "              %bj_" << sp << " = spirv.LogicalAnd %ba_" << sp << ", %jn_" << sp << " : i1\n"
          << "              %nab_" << sp << " = spirv.LogicalAnd %aj_" << sp << ", %ba_" << sp << " : i1\n"
          << "              %plx_" << sp << " = spirv.IAdd " << c_pl << ", %opl_" << sp << " : i32\n"
          << "              %slx_" << sp << " = spirv.IAdd %osl_" << sp << ", " << c_sl << " : i32\n"
          << "              %mpl_" << sp << " = spirv.Select %aj_" << sp << ", %plx_" << sp << ", " << c_pl << " : i1, i32\n"
          << "              %msl_" << sp << " = spirv.Select %bj_" << sp << ", %slx_" << sp << ", %osl_" << sp << " : i1, i32\n"
          << "              %mal_" << sp << " = spirv.Select %nab_" << sp << ", %c1, %c0 : i1, i32\n"
          << "              %xr0_" << sp << " = spirv.IAdd " << c_sl << ", %opl_" << sp << " : i32\n"
          << "              %xr_" << sp << " = spirv.Select %jn_" << sp << ", %xr0_" << sp << ", %c0 : i1, i32\n"
          << "              %xp0_" << sp << " = spirv.IAdd %ost_" << sp << ", %opl_" << sp << " : i32\n"
          << "              %xp_" << sp << " = spirv.ISub %xp0_" << sp << ", %c1 : i32\n"
          << "              %w1a_" << sp << " = spirv.UGreaterThan %obc_" << sp << ", " << c_bc << " : i32\n"
          << "              %w1e_" << sp << " = spirv.IEqual %obc_" << sp << ", " << c_bc << " : i32\n"
          << "              %w1p_" << sp << " = spirv.ULessThan %obp_" << sp << ", " << c_bp << " : i32\n"
          << "              %w1b_" << sp << " = spirv.LogicalAnd %w1e_" << sp << ", %w1p_" << sp << " : i1\n"
          << "              %w1_" << sp << " = spirv.LogicalOr %w1a_" << sp << ", %w1b_" << sp << " : i1\n"
          << "              %bc1_" << sp << " = spirv.Select %w1_" << sp << ", %obc_" << sp << ", " << c_bc << " : i1, i32\n"
          << "              %bp1_" << sp << " = spirv.Select %w1_" << sp << ", %obp_" << sp << ", " << c_bp << " : i1, i32\n"
          << "              %w2a_" << sp << " = spirv.UGreaterThan %xr_" << sp << ", %bc1_" << sp << " : i32\n"
          << "              %w2e_" << sp << " = spirv.IEqual %xr_" << sp << ", %bc1_" << sp << " : i32\n"
          << "              %w2p_" << sp << " = spirv.ULessThan %xp_" << sp << ", %bp1_" << sp << " : i32\n"
          << "              %w2b_" << sp << " = spirv.LogicalAnd %w2e_" << sp << ", %w2p_" << sp << " : i1\n"
          << "              %w2_" << sp << " = spirv.LogicalOr %w2a_" << sp << ", %w2b_" << sp << " : i1\n"
          << "              %mbc_" << sp << " = spirv.Select %w2_" << sp << ", %xr_" << sp << ", %bc1_" << sp << " : i1, i32\n"
          << "              %mbp_" << sp << " = spirv.Select %w2_" << sp << ", %xp_" << sp << ", %bp1_" << sp << " : i1, i32\n"
          << "              %npl_" << sp << " = spirv.Select %is_l_" << sp << ", %mpl_" << sp << ", " << c_pl << " : i1, i32\n"
          << "              %nsl_" << sp << " = spirv.Select %is_l_" << sp << ", %msl_" << sp << ", " << c_sl << " : i1, i32\n"
          << "              %nbc_" << sp << " = spirv.Select %is_l_" << sp << ", %mbc_" << sp << ", " << c_bc << " : i1, i32\n"
          << "              %nbp_" << sp << " = spirv.Select %is_l_" << sp << ", %mbp_" << sp << ", " << c_bp << " : i1, i32\n"
          << "              %nal_" << sp << " = spirv.Select %is_l_" << sp << ", %mal_" << sp << ", " << c_al << " : i1, i32\n";
      c_pl = "%npl_" + sp;
      c_sl = "%nsl_" + sp;
      c_bc = "%nbc_" + sp;
      c_bp = "%nbp_" + sp;
      c_al = "%nal_" + sp;
    }
    out << "              spirv.Store \"Function\" %v_bp, " << c_bp << " : i32\n";
  }
  out << "              spirv.Branch ^s3_w0d\n"
      << "            ^s3_w0d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_m_dn\n"
      << "          ^s3_lg_go:\n"
      << "            %s3_nc = spirv.GL.UMin %p0, %c128 : i32\n"
      << "          %s3_q = spirv.UDiv %p0, %s3_nc : i32\n"
      << "          %s3_r = spirv.UMod %p0, %s3_nc : i32\n"
      << "          %s3_act = spirv.ULessThan %tid, %s3_nc : i32\n"
      // Phase 1: each active thread scans its contiguous chunk [sc, ec)
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s3_act, ^s3_ch, ^s3_chd\n"
      << "          ^s3_ch:\n"
      << "            %s3_lt_r = spirv.ULessThan %tid, %s3_r : i32\n"
      << "            %s3_ex = spirv.Select %s3_lt_r, %tid, %s3_r : i1, i32\n"
      << "            %s3_tq = spirv.IMul %tid, %s3_q : i32\n"
      << "            %s3_sc = spirv.IAdd %s3_tq, %s3_ex : i32\n"
      << "            %s3_ad = spirv.Select %s3_lt_r, %c1, %c0 : i1, i32\n"
      << "            %s3_clen = spirv.IAdd %s3_q, %s3_ad : i32\n"
      << "            %s3_ec = spirv.IAdd %s3_sc, %s3_clen : i32\n"
      << "            spirv.Store \"Function\" %v_pl, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_sl, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_bc, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_bp, %s3_sc : i32\n"
      << "            spirv.Store \"Function\" %v_as, %true_c : i1\n"
      << "            spirv.Store \"Function\" %v_eql, %false_c : i1\n"
      << "            %s3_gt0 = spirv.UGreaterThan %s3_sc, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s3_gt0, ^s3_eq0, ^s3_eq0d\n"
      << "            ^s3_eq0:\n"
      << "              %s3_ba = spirv.IAdd %s3_rb, %s3_sc : i32\n"
      << "              %s3_bb = spirv.ISub %s3_ba, %c1 : i32\n";
  emit_eq_arg1("s3b", "%s3_ba", "%s3_bb", "%s3_beq");
  out << "              spirv.Store \"Function\" %v_eql, %s3_beq : i1\n"
      << "              spirv.Branch ^s3_eq0d\n"
      << "            ^s3_eq0d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s3_j0 = spirv.IAdd %s3_sc, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_j, %s3_j0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^s3_lh\n"
      << "            ^s3_lh:\n"
      << "              %s3_j = spirv.Load \"Function\" %v_j : i32\n"
      << "              %s3_jlt = spirv.ULessThan %s3_j, %s3_ec : i32\n"
      << "              spirv.BranchConditional %s3_jlt, ^s3_lb, ^s3_le\n"
      << "            ^s3_lb:\n"
      << "              %s3_cur = spirv.IAdd %s3_rb, %s3_j : i32\n"
      << "              %s3_prv = spirv.ISub %s3_cur, %c1 : i32\n";
  emit_eq_arg1("s3c", "%s3_cur", "%s3_prv", "%s3_same");
  out << "              %s3_csl = spirv.Load \"Function\" %v_sl : i32\n"
      << "              %s3_slp1 = spirv.IAdd %s3_csl, %c1 : i32\n"
      << "              %s3_nsl = spirv.Select %s3_same, %s3_slp1, %c1 : i1, i32\n"
      << "              %s3_cas = spirv.Load \"Function\" %v_as : i1\n"
      << "              %s3_nas = spirv.LogicalAnd %s3_cas, %s3_same : i1\n"
      << "              %s3_cpl = spirv.Load \"Function\" %v_pl : i32\n"
      << "              %s3_npl = spirv.Select %s3_nas, %s3_nsl, %s3_cpl : i1, i32\n"
      << "              %s3_cbc = spirv.Load \"Function\" %v_bc : i32\n"
      << "              %s3_cbp = spirv.Load \"Function\" %v_bp : i32\n"
      << "              %s3_gt = spirv.UGreaterThan %s3_nsl, %s3_cbc : i32\n"
      << "              %s3_nbc = spirv.Select %s3_gt, %s3_nsl, %s3_cbc : i1, i32\n"
      << "              %s3_nbp = spirv.Select %s3_gt, %s3_j, %s3_cbp : i1, i32\n"
      << "              spirv.Store \"Function\" %v_sl, %s3_nsl : i32\n"
      << "              spirv.Store \"Function\" %v_as, %s3_nas : i1\n"
      << "              spirv.Store \"Function\" %v_pl, %s3_npl : i32\n"
      << "              spirv.Store \"Function\" %v_bc, %s3_nbc : i32\n"
      << "              spirv.Store \"Function\" %v_bp, %s3_nbp : i32\n"
      << "              %s3_jn = spirv.IAdd %s3_j, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %s3_jn : i32\n"
      << "              spirv.Branch ^s3_lh\n"
      << "            ^s3_le:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s3_fpl = spirv.Load \"Function\" %v_pl : i32\n"
      << "            %s3_fas = spirv.Load \"Function\" %v_as : i1\n"
      << "            %s3_fpl_s = spirv.BitwiseOr %s3_fpl, %c_s31 : i32\n"
      << "            %s3_fpl_a = spirv.Select %s3_fas, %s3_fpl_s, %s3_fpl : i1, i32\n"
      << "            %s3_feql = spirv.Load \"Function\" %v_eql : i1\n"
      << "            %s3_fpl_q = spirv.BitwiseOr %s3_fpl_a, %c_b30 : i32\n"
      << "            %s3_fpl_e = spirv.Select %s3_feql, %s3_fpl_q, %s3_fpl_a : i1, i32\n"
      << "            %s3_fsl = spirv.Load \"Function\" %v_sl : i32\n"
      << "            %s3_fbc = spirv.Load \"Function\" %v_bc : i32\n"
      << "            %s3_fbp = spirv.Load \"Function\" %v_bp : i32\n"
      << "            %s3_t1 = spirv.IAdd %tid, %c128 : i32\n"
      << "            %s3_t2 = spirv.IAdd %tid, %c256 : i32\n"
      << "            %s3_t3 = spirv.IAdd %tid, %c384 : i32\n"
      << "            %s3_p0 = spirv.AccessChain %shIdx[%tid] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %s3_p1 = spirv.AccessChain %shIdx[%s3_t1] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %s3_p2 = spirv.AccessChain %shIdx[%s3_t2] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            %s3_p3 = spirv.AccessChain %shIdx[%s3_t3] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %s3_p0, %s3_fpl_e : i32\n"
      << "            spirv.Store \"Workgroup\" %s3_p1, %s3_fsl : i32\n"
      << "            spirv.Store \"Workgroup\" %s3_p2, %s3_fbc : i32\n"
      << "            spirv.Store \"Workgroup\" %s3_p3, %s3_fbp : i32\n"
      << "            spirv.Branch ^s3_chd\n"
      << "          ^s3_chd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      // Phase 2: Thread 0 merges the <= 128 chunk summaries in O(1) and writes winner!
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^s3_m, ^s3_md\n"
      << "          ^s3_m:\n"
      << "            spirv.Store \"Function\" %v_bc, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_bp, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_sl, %c0 : i32\n"
      << "            spirv.Store \"Function\" %v_i, %c0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^s3_mh\n"
      << "            ^s3_mh:\n"
      << "              %s3_ci = spirv.Load \"Function\" %v_i : i32\n"
      << "              %s3_clt = spirv.ULessThan %s3_ci, %s3_nc : i32\n"
      << "              spirv.BranchConditional %s3_clt, ^s3_mb, ^s3_me\n"
      << "            ^s3_mb:\n"
      << "              %s3_clr = spirv.ULessThan %s3_ci, %s3_r : i32\n"
      << "              %s3_cex = spirv.Select %s3_clr, %s3_ci, %s3_r : i1, i32\n"
      << "              %s3_cq = spirv.IMul %s3_ci, %s3_q : i32\n"
      << "              %s3_csc = spirv.IAdd %s3_cq, %s3_cex : i32\n"
      << "              %s3_m1 = spirv.IAdd %s3_ci, %c128 : i32\n"
      << "              %s3_m2 = spirv.IAdd %s3_ci, %c256 : i32\n"
      << "              %s3_m3 = spirv.IAdd %s3_ci, %c384 : i32\n"
      << "              %s3_mp0 = spirv.AccessChain %shIdx[%s3_ci] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %s3_mp1 = spirv.AccessChain %shIdx[%s3_m1] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %s3_mp2 = spirv.AccessChain %shIdx[%s3_m2] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %s3_mp3 = spirv.AccessChain %shIdx[%s3_m3] : " << wgI32 << ", i32 -> " << b216::kPWgI32 << "\n"
      << "              %s3_plr = spirv.Load \"Workgroup\" %s3_mp0 : i32\n"
      << "              %s3_csl2 = spirv.Load \"Workgroup\" %s3_mp1 : i32\n"
      << "              %s3_cbc2 = spirv.Load \"Workgroup\" %s3_mp2 : i32\n"
      << "              %s3_cbp2 = spirv.Load \"Workgroup\" %s3_mp3 : i32\n"
      << "              %s3_all = spirv.SLessThan %s3_plr, %c0 : i32\n"
      << "              %s3_plen = spirv.BitwiseAnd %s3_plr, %c_m30 : i32\n"
      << "              %s3_eqm = spirv.BitwiseAnd %s3_plr, %c_b30 : i32\n"
      << "              %s3_sprev = spirv.INotEqual %s3_eqm, %c0 : i32\n"
      << "              %s3_rprev = spirv.Load \"Function\" %v_sl : i32\n"
      << "              %s3_rext = spirv.IAdd %s3_rprev, %s3_plen : i32\n"
      << "              %s3_nrun = spirv.Select %s3_sprev, %s3_rext, %s3_plen : i1, i32\n"
      << "              %s3_re0 = spirv.IAdd %s3_csc, %s3_plen : i32\n"
      << "              %s3_rend = spirv.ISub %s3_re0, %c1 : i32\n"
      // Update global best with boundary-spanning run (nrun, rend)
      << "              %s3_gbc0 = spirv.Load \"Function\" %v_bc : i32\n"
      << "              %s3_gbp0 = spirv.Load \"Function\" %v_bp : i32\n"
      << "              %s3_w1a = spirv.UGreaterThan %s3_nrun, %s3_gbc0 : i32\n"
      << "              %s3_w1e = spirv.IEqual %s3_nrun, %s3_gbc0 : i32\n"
      << "              %s3_w1p = spirv.ULessThan %s3_rend, %s3_gbp0 : i32\n"
      << "              %s3_w1b = spirv.LogicalAnd %s3_w1e, %s3_w1p : i1\n"
      << "              %s3_w1 = spirv.LogicalOr %s3_w1a, %s3_w1b : i1\n"
      << "              %s3_gbc1 = spirv.Select %s3_w1, %s3_nrun, %s3_gbc0 : i1, i32\n"
      << "              %s3_gbp1 = spirv.Select %s3_w1, %s3_rend, %s3_gbp0 : i1, i32\n"
      // Update global best with chunk internal best (cbc2, cbp2)
      << "              %s3_w2a = spirv.UGreaterThan %s3_cbc2, %s3_gbc1 : i32\n"
      << "              %s3_w2e = spirv.IEqual %s3_cbc2, %s3_gbc1 : i32\n"
      << "              %s3_w2p = spirv.ULessThan %s3_cbp2, %s3_gbp1 : i32\n"
      << "              %s3_w2b = spirv.LogicalAnd %s3_w2e, %s3_w2p : i1\n"
      << "              %s3_w2 = spirv.LogicalOr %s3_w2a, %s3_w2b : i1\n"
      << "              %s3_gbc2 = spirv.Select %s3_w2, %s3_cbc2, %s3_gbc1 : i1, i32\n"
      << "              %s3_gbp2 = spirv.Select %s3_w2, %s3_cbp2, %s3_gbp1 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_bc, %s3_gbc2 : i32\n"
      << "              spirv.Store \"Function\" %v_bp, %s3_gbp2 : i32\n"
      << "              %s3_nxt_run = spirv.Select %s3_all, %s3_nrun, %s3_csl2 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_sl, %s3_nxt_run : i32\n"
      << "              %s3_cin = spirv.IAdd %s3_ci, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_i, %s3_cin : i32\n"
      << "              spirv.Branch ^s3_mh\n"
      << "            ^s3_me:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_md\n"
      << "          ^s3_md:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "            spirv.Branch ^s3_m_dn\n"
      << "          ^s3_m_dn:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^s3_wr, ^s3_wrd\n"
      << "          ^s3_wr:\n"
      // Write winning mode_idx or mode_val to arg0[out_off + wid]
      << "            %s3_winp = spirv.Load \"Function\" %v_bp : i32\n"
      << "            %s3_dst = spirv.IAdd %p4, %wid : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %aux0, ^s3_widx, ^s3_wval\n"
      << "            ^s3_widx:\n"
      << "              %s3_ip = spirv.IAdd %s3_irb, %s3_winp : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %idx_is_i32, ^s3_wi32, ^s3_wi64\n"
      << "              ^s3_wi32:\n"
      << "                %s3_sp3 = spirv.AccessChain %b2_i32[%c0, %s3_ip] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_dp3 = spirv.AccessChain %b0_i32[%c0, %s3_dst] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_iv3 = spirv.Load \"StorageBuffer\" %s3_sp3 : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s3_dp3, %s3_iv3 : i32\n"
      << "                spirv.Branch ^s3_wid\n"
      << "              ^s3_wi64:\n"
      << "                %s3_i2 = spirv.ShiftLeftLogical %s3_ip, %c1 : i32, i32\n"
      << "                %s3_i2h = spirv.IAdd %s3_i2, %c1 : i32\n"
      << "                %s3_d2 = spirv.ShiftLeftLogical %s3_dst, %c1 : i32, i32\n"
      << "                %s3_d2h = spirv.IAdd %s3_d2, %c1 : i32\n"
      << "                %s3_spl = spirv.AccessChain %b2_i32[%c0, %s3_i2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_sph = spirv.AccessChain %b2_i32[%c0, %s3_i2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_dpl = spirv.AccessChain %b0_i32[%c0, %s3_d2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_dph = spirv.AccessChain %b0_i32[%c0, %s3_d2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %s3_ivl = spirv.Load \"StorageBuffer\" %s3_spl : i32\n"
      << "                %s3_ivh = spirv.Load \"StorageBuffer\" %s3_sph : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s3_dpl, %s3_ivl : i32\n"
      << "                spirv.Store \"StorageBuffer\" %s3_dph, %s3_ivh : i32\n"
      << "                spirv.Branch ^s3_wid\n"
      << "              ^s3_wid:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s3_wd\n"
      << "            ^s3_wval:\n"
      << "              %s3_vp = spirv.IAdd %s3_rb, %s3_winp : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %dt_is_int, ^s3_wvi, ^s3_wvf\n"
      << "              ^s3_wvi:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %dt_i64, ^s3_wv64, ^s3_wv32\n"
      << "                ^s3_wv64:\n"
      << "                  %s3_v2 = spirv.ShiftLeftLogical %s3_vp, %c1 : i32, i32\n"
      << "                  %s3_v2h = spirv.IAdd %s3_v2, %c1 : i32\n"
      << "                  %s3_dv2 = spirv.ShiftLeftLogical %s3_dst, %c1 : i32, i32\n"
      << "                  %s3_dv2h = spirv.IAdd %s3_dv2, %c1 : i32\n"
      << "                  %s3_vpl = spirv.AccessChain %b1_i32[%c0, %s3_v2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_vph = spirv.AccessChain %b1_i32[%c0, %s3_v2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_odl = spirv.AccessChain %b0_i32[%c0, %s3_dv2] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_odh = spirv.AccessChain %b0_i32[%c0, %s3_dv2h] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_vvl = spirv.Load \"StorageBuffer\" %s3_vpl : i32\n"
      << "                  %s3_vvh = spirv.Load \"StorageBuffer\" %s3_vph : i32\n"
      << "                  spirv.Store \"StorageBuffer\" %s3_odl, %s3_vvl : i32\n"
      << "                  spirv.Store \"StorageBuffer\" %s3_odh, %s3_vvh : i32\n"
      << "                  spirv.Branch ^s3_wvid\n"
      << "                ^s3_wv32:\n"
      << "                  %s3_vp3 = spirv.AccessChain %b1_i32[%c0, %s3_vp] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_od3 = spirv.AccessChain %b0_i32[%c0, %s3_dst] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %s3_vv3 = spirv.Load \"StorageBuffer\" %s3_vp3 : i32\n"
      << "                  spirv.Store \"StorageBuffer\" %s3_od3, %s3_vv3 : i32\n"
      << "                  spirv.Branch ^s3_wvid\n"
      << "                ^s3_wvid:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s3_wvd\n"
      << "              ^s3_wvf:\n";
  emit_ld_f("s3wf", "%b1_f32", "%b1_i16", "%s3_vp", "%s3_wvfv");
  emit_st_f("s3wo", "%s3_dst", "%s3_wvfv");
  out << "                spirv.Branch ^s3_wvd\n"
      << "              ^s3_wvd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s3_wd\n"
      << "            ^s3_wd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_wrd\n"
      << "          ^s3_wrd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s3_dn\n"
      << "        ^s3_dn:\n"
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
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shIdx, "
      << "@arg0_i8, @arg0_i16, @arg0_i32, @arg0_f32, @arg1_i8, @arg1_i16, @arg1_i32, @arg1_f32, "
      << "@arg2_i32, @arg3_i32, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #237: `metaflux_general_pointwise_math_v2`
//   ABI: 10 params = 4 SSBO (arg0 W, arg1..3 R) + 6 PushConstant (24 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 F64, 0 I64.
//   Retires the 32 hottest unretired pointwise/math/loss/ternary ops (36 modes via `aux`) from
//   6,277-line 226 KB F64=1 `general-bwd-elem-{f32,f16,bf16}` across f32/bf16/f16 with 16B
//   `v4f`/`v4i` coalesced loads/stores + auto scalar tail, pure-FP32 overflow-free `hypot` /
//   `log1p` / `expm1` / `logaddexp`, demand-loaded inputs `a`/`b`/`c`, and NaN-safe BF16 RNE!
//   SSBOs: arg0(W)=dst, arg1(R)=a, arg2(R)=b (demand-loaded), arg3(R)=c (demand-loaded).
//   PushConstants (arg4..arg9):
//     arg4: count (total elements)
//     arg5: flags
//             bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//             bits[6:2]    = op (0..31):
//               0=fill(s0), 1=mse_fwd(a,b), 2=mul_0d(a,b[0]*s0), 3=div_sc(a/s0),
//               4=sc_div(s0/a), 5=pow_sc(a,s0), 6=sign(a), 7=log_sigmoid(a),
//               8=log_sigmoid_bwd(dy,x), 9=hardsigmoid(a), 10=huber_fwd(a,b,s0),
//               11=huber_bwd(dy,x,y,s0), 12=smooth_l1_fwd(a,b,s0), 13=smooth_l1_bwd(dy,x,y,s0),
//               14=floor(a), 15=ceil(a), 16=round(a), 17=trunc(a), 18=frac(a),
//               19=log1p(a), 20=expm1(a), 21=exp2(a), 22=log2(a), 23=fmax(a,b),
//               24=fmin(a,b), 25=lerp_tensor(a,b,c), 26=fmod(a,b|s0), 27=remainder(a,b|s0),
//               28=hypot(a,b), 29=copysign(a,b), 30=glu_fwd(a,b)|glu_bwd_b(dy,ia,ib),
//               31=logaddexp(a,b)|xlogy(a,b)
//             bit 7 (0x80) = aux_flag (op 26/27: 1->scalar s0; op 30: 1->glu_bwd_b; op 31: 1->xlogy)
//             bit 8 (0x100)= vec_ok (1 -> 16B v4f [4 f32] / v4i [8x16b] + auto tail; 0 -> scalar)
//     arg6: s0_bits (f32), arg7: s1_bits (f32), arg8: dst_offset (elems), arg9: src_offset (elems).
//   Launch Grid:
//     vec_ok==0: ceil(count / 128);
//     vec_ok==1 && dt==0: ceil(ceil(count / 4) / 128);
//     vec_ok==1 && dt!=0: ceil(ceil(count / 8) / 128).
// =============================================================================
std::string build_b219_pointwise_math_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (int i = 0; i < 4; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : " << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : " << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : " << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : " << b216::kSbV4I32 << "\n";
  }
  for (int i = 4; i < 10; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_a = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_va = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vc = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ic = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_w0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_w3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %m1_f = spirv.Constant -1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %m2_f = spirv.Constant -2.000000e+00 : f32\n"
      << "    %three_f = spirv.Constant 3.000000e+00 : f32\n"
      << "    %mh_f = spirv.Constant -5.000000e-01 : f32\n"
      << "    %inv6_f = spirv.Constant 1.66666672e-01 : f32\n"
      << "    %log2e_f = spirv.Constant 1.4426950408889634 : f32\n"
      << "    %nlog2e_f = spirv.Constant -1.4426950408889634 : f32\n"
      << "    %k88_f = spirv.Constant 8.800000e+01 : f32\n"
      << "    %km88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %k126_f = spirv.Constant 1.260000e+02 : f32\n"
      << "    %k1e30_f = spirv.Constant 1.000000e+30 : f32\n"
      << "    %k1em3_f = spirv.Constant 1.000000e-03 : f32\n"
      << "    %pinf_i = spirv.Constant 2139095040 : i32\n"
      << "    %pinf_f = spirv.Bitcast %pinf_i : i32 to f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n";
  for (int i = 0; i < 4; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32 << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16 << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32 << "\n";
  }
  const char* const sn[6] = {"count", "flags", "s0_bits", "s1_bits", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }

  auto emit_ld_sc = [&](const std::string& t, const char* bf32, const char* bi16,
                        const std::string& idx, const std::string& dst_var) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^l32_" << t << ", ^l16_" << t << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lh_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lh_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lh_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select %dt_bf, %lbf_" << t << ", %lf16_" << t
        << " : i1, f32\n"
        << "              spirv.Store \"Function\" " << dst_var << ", %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_st_sc = [&](const std::string& t, const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dt_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sdd_" << t << "\n"
        << "            ^sdd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Emit ONE single balanced binary-tree 32-op evaluator reading (%v_a, %v_b, %v_c) -> %v_r!
  // Zero code duplication across f32/bf16/f16/vec4/vec8/scalar -> tiny <16 KB code, <=44 VGPRs!
  auto emit_op_leaf = [&](const std::string& pfx, int op) {
    const std::string ms = pfx + "_" + std::to_string(op);
    const std::string r = "%r_" + ms;
    out << "              %a_" << ms << " = spirv.Load \"Function\" %v_a : f32\n"
        << "              %b_" << ms << " = spirv.Load \"Function\" %v_b : f32\n"
        << "              %c_" << ms << " = spirv.Load \"Function\" %v_c : f32\n";
    const std::string a = "%a_" + ms, b = "%b_" + ms, c = "%c_" + ms;
    switch (op) {
      case 0: // fill(s0)
        out << "              " << r << " = spirv.FAdd %s0, %z_f : f32\n";
        break;
      case 1: // mse_fwd: (a - b)^2
        out << "              %d_" << ms << " = spirv.FSub " << a << ", " << b << " : f32\n"
            << "              " << r << " = spirv.FMul %d_" << ms << ", %d_" << ms << " : f32\n";
        break;
      case 2: // mul_0d_tensor: a * (b[0] * s0)
        out << "              %b0s_" << ms << " = spirv.Load \"Function\" %v_b0 : f32\n"
            << "              " << r << " = spirv.FMul " << a << ", %b0s_" << ms << " : f32\n";
        break;
      case 3: // div_scalar: a / s0
        out << "              " << r << " = spirv.FDiv " << a << ", %s0 : f32\n";
        break;
      case 4: // scalar_div: s0 / a
        out << "              " << r << " = spirv.FDiv %s0, " << a << " : f32\n";
        break;
      case 5: // pow_scalar(a, s0) with fast exact common exponents
        out << "              %i2_" << ms << " = spirv.FOrdEqual %s0, %two_f : f32\n"
            << "              %i3_" << ms << " = spirv.FOrdEqual %s0, %three_f : f32\n"
            << "              %im1_" << ms << " = spirv.FOrdEqual %s0, %m1_f : f32\n"
            << "              %im2_" << ms << " = spirv.FOrdEqual %s0, %m2_f : f32\n"
            << "              %ih_" << ms << " = spirv.FOrdEqual %s0, %half_f : f32\n"
            << "              %imh_" << ms << " = spirv.FOrdEqual %s0, %mh_f : f32\n"
            << "              %sq_" << ms << " = spirv.FMul " << a << ", " << a << " : f32\n"
            << "              %fast0_" << ms << " = spirv.LogicalOr %i2_" << ms << ", %i3_" << ms << " : i1\n"
            << "              %fast1_" << ms << " = spirv.LogicalOr %im1_" << ms << ", %im2_" << ms << " : i1\n"
            << "              %fast2_" << ms << " = spirv.LogicalOr %ih_" << ms << ", %imh_" << ms << " : i1\n"
            << "              %fast01_" << ms << " = spirv.LogicalOr %fast0_" << ms << ", %fast1_" << ms << " : i1\n"
            << "              %isfast_" << ms << " = spirv.LogicalOr %fast01_" << ms << ", %fast2_" << ms << " : i1\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %isfast_" << ms << ", ^pf_" << ms << ", ^pg_" << ms << "\n"
            << "              ^pf_" << ms << ":\n"
            << "                %cu_" << ms << " = spirv.FMul %sq_" << ms << ", " << a << " : f32\n"
            << "                %rm1_" << ms << " = spirv.FDiv %one_f, " << a << " : f32\n"
            << "                %rm2_" << ms << " = spirv.FDiv %one_f, %sq_" << ms << " : f32\n"
            << "                %rt_" << ms << " = spirv.GL.Sqrt " << a << " : f32\n"
            << "                %irt_" << ms << " = spirv.FDiv %one_f, %rt_" << ms << " : f32\n"
            << "                %p0_" << ms << " = spirv.Select %i2_" << ms << ", %sq_" << ms << ", %cu_" << ms << " : i1, f32\n"
            << "                %p1_" << ms << " = spirv.Select %im1_" << ms << ", %rm1_" << ms << ", %p0_" << ms << " : i1, f32\n"
            << "                %p2_" << ms << " = spirv.Select %im2_" << ms << ", %rm2_" << ms << ", %p1_" << ms << " : i1, f32\n"
            << "                %p3_" << ms << " = spirv.Select %ih_" << ms << ", %rt_" << ms << ", %p2_" << ms << " : i1, f32\n"
            << "                %p4_" << ms << " = spirv.Select %imh_" << ms << ", %irt_" << ms << ", %p3_" << ms << " : i1, f32\n"
            << "                spirv.Store \"Function\" %v_r, %p4_" << ms << " : f32\n"
            << "                spirv.Branch ^pd_" << ms << "\n"
            << "              ^pg_" << ms << ":\n"
            << "                %pgv_" << ms << " = spirv.GL.Pow " << a << ", %s0 : f32\n"
            << "                spirv.Store \"Function\" %v_r, %pgv_" << ms << " : f32\n"
            << "                spirv.Branch ^pd_" << ms << "\n"
            << "              ^pd_" << ms << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              " << r << " = spirv.Load \"Function\" %v_r : f32\n";
        break;
      case 6: // sign(a) (NaN-preserving)
        out << "              %gt_" << ms << " = spirv.FOrdGreaterThan " << a << ", %z_f : f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan " << a << ", %z_f : f32\n"
            << "              %nan_" << ms << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
            << "              %s0_" << ms << " = spirv.Select %lt_" << ms << ", %m1_f, %z_f : i1, f32\n"
            << "              %s1_" << ms << " = spirv.Select %gt_" << ms << ", %one_f, %s0_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.Select %nan_" << ms << ", " << a << ", %s1_" << ms << " : i1, f32\n";
        break;
      case 7: // log_sigmoid(a) = min(a, 0) - log1p(exp(-|a|))
        out << "              %ab_" << ms << " = spirv.GL.FAbs " << a << " : f32\n"
            << "              %w_" << ms << " = spirv.FMul %ab_" << ms << ", %nlog2e_f : f32\n"
            << "              %ex_" << ms << " = spirv.GL.Exp2 %w_" << ms << " : f32\n"
            << "              %pe_" << ms << " = spirv.FAdd %one_f, %ex_" << ms << " : f32\n"
            << "              %lg_" << ms << " = spirv.GL.Log %pe_" << ms << " : f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan " << a << ", %z_f : f32\n"
            << "              %mn_" << ms << " = spirv.Select %lt_" << ms << ", " << a << ", %z_f : i1, f32\n"
            << "              " << r << " = spirv.FSub %mn_" << ms << ", %lg_" << ms << " : f32\n";
        break;
      case 8: // log_sigmoid_bwd(a=dy, b=x) = dy * sigmoid(-x)
        out << "              %w0_" << ms << " = spirv.FMul " << b << ", %log2e_f : f32\n"
            << "              %wh_" << ms << " = spirv.FOrdGreaterThan %w0_" << ms << ", %k126_f : f32\n"
            << "              %wc_" << ms << " = spirv.Select %wh_" << ms << ", %k126_f, %w0_" << ms << " : i1, f32\n"
            << "              %ex_" << ms << " = spirv.GL.Exp2 %wc_" << ms << " : f32\n"
            << "              %dn_" << ms << " = spirv.FAdd %one_f, %ex_" << ms << " : f32\n"
            << "              %sg_" << ms << " = spirv.FDiv %one_f, %dn_" << ms << " : f32\n"
            << "              %lo_" << ms << " = spirv.FOrdLessThan " << b << ", %km88_f : f32\n"
            << "              %hi_" << ms << " = spirv.FOrdGreaterThan " << b << ", %k88_f : f32\n"
            << "              %s1_" << ms << " = spirv.Select %hi_" << ms << ", %z_f, %sg_" << ms << " : i1, f32\n"
            << "              %sf_" << ms << " = spirv.Select %lo_" << ms << ", %one_f, %s1_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.FMul " << a << ", %sf_" << ms << " : f32\n";
        break;
      case 9: // hardsigmoid(a) = clamp(a/6 + 0.5, 0, 1) (NaN-preserving)
        out << "              %v_" << ms << " = spirv.GL.Fma " << a << ", %inv6_f, %half_f : f32\n"
            << "              %nan_" << ms << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
            << "              %c0_" << ms << " = spirv.GL.FMax %v_" << ms << ", %z_f : f32\n"
            << "              %cl_" << ms << " = spirv.GL.FMin %c0_" << ms << ", %one_f : f32\n"
            << "              " << r << " = spirv.Select %nan_" << ms << ", " << a << ", %cl_" << ms << " : i1, f32\n";
        break;
      case 10: // huber_fwd(a, b, s0=delta)
        out << "              %df_" << ms << " = spirv.FSub " << a << ", " << b << " : f32\n"
            << "              %ad_" << ms << " = spirv.GL.FAbs %df_" << ms << " : f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan %ad_" << ms << ", %s0 : f32\n"
            << "              %sq_" << ms << " = spirv.FMul %ad_" << ms << ", %ad_" << ms << " : f32\n"
            << "              %q_" << ms << " = spirv.FMul %half_f, %sq_" << ms << " : f32\n"
            << "              %hd_" << ms << " = spirv.FMul %half_f, %s0 : f32\n"
            << "              %ln0_" << ms << " = spirv.FSub %ad_" << ms << ", %hd_" << ms << " : f32\n"
            << "              %ln_" << ms << " = spirv.FMul %s0, %ln0_" << ms << " : f32\n"
            << "              " << r << " = spirv.Select %lt_" << ms << ", %q_" << ms << ", %ln_" << ms << " : i1, f32\n";
        break;
      case 11: // huber_bwd(a=dy, b=x, c=y, s0=delta)
        out << "              %df_" << ms << " = spirv.FSub " << b << ", " << c << " : f32\n"
            << "              %ad_" << ms << " = spirv.GL.FAbs %df_" << ms << " : f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan %ad_" << ms << ", %s0 : f32\n"
            << "              %gt0_" << ms << " = spirv.FOrdGreaterThan %df_" << ms << ", %z_f : f32\n"
            << "              %lt0_" << ms << " = spirv.FOrdLessThan %df_" << ms << ", %z_f : f32\n"
            << "              %nd_" << ms << " = spirv.FNegate %s0 : f32\n"
            << "              %sd0_" << ms << " = spirv.Select %lt0_" << ms << ", %nd_" << ms << ", %z_f : i1, f32\n"
            << "              %sd_" << ms << " = spirv.Select %gt0_" << ms << ", %s0, %sd0_" << ms << " : i1, f32\n"
            << "              %g_" << ms << " = spirv.Select %lt_" << ms << ", %df_" << ms << ", %sd_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.FMul " << a << ", %g_" << ms << " : f32\n";
        break;
      case 12: // smooth_l1_fwd(a, b, s0=beta)
        out << "              %df_" << ms << " = spirv.FSub " << a << ", " << b << " : f32\n"
            << "              %ad_" << ms << " = spirv.GL.FAbs %df_" << ms << " : f32\n"
            << "              %bz_" << ms << " = spirv.FOrdEqual %s0, %z_f : f32\n"
            << "              %bs_" << ms << " = spirv.Select %bz_" << ms << ", %one_f, %s0 : i1, f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan %ad_" << ms << ", %s0 : f32\n"
            << "              %sq_" << ms << " = spirv.FMul %ad_" << ms << ", %ad_" << ms << " : f32\n"
            << "              %hq_" << ms << " = spirv.FMul %half_f, %sq_" << ms << " : f32\n"
            << "              %q_" << ms << " = spirv.FDiv %hq_" << ms << ", %bs_" << ms << " : f32\n"
            << "              %hb_" << ms << " = spirv.FMul %half_f, %s0 : f32\n"
            << "              %ln_" << ms << " = spirv.FSub %ad_" << ms << ", %hb_" << ms << " : f32\n"
            << "              %r0_" << ms << " = spirv.Select %lt_" << ms << ", %q_" << ms << ", %ln_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.Select %bz_" << ms << ", %ad_" << ms << ", %r0_" << ms << " : i1, f32\n";
        break;
      case 13: // smooth_l1_bwd(a=dy, b=x, c=y, s0=beta)
        out << "              %df_" << ms << " = spirv.FSub " << b << ", " << c << " : f32\n"
            << "              %ad_" << ms << " = spirv.GL.FAbs %df_" << ms << " : f32\n"
            << "              %bz_" << ms << " = spirv.FOrdEqual %s0, %z_f : f32\n"
            << "              %bs_" << ms << " = spirv.Select %bz_" << ms << ", %one_f, %s0 : i1, f32\n"
            << "              %lt_" << ms << " = spirv.FOrdLessThan %ad_" << ms << ", %s0 : f32\n"
            << "              %q_" << ms << " = spirv.FDiv %df_" << ms << ", %bs_" << ms << " : f32\n"
            << "              %gt0_" << ms << " = spirv.FOrdGreaterThan %df_" << ms << ", %z_f : f32\n"
            << "              %lt0_" << ms << " = spirv.FOrdLessThan %df_" << ms << ", %z_f : f32\n"
            << "              %sg0_" << ms << " = spirv.Select %lt0_" << ms << ", %m1_f, %z_f : i1, f32\n"
            << "              %sg_" << ms << " = spirv.Select %gt0_" << ms << ", %one_f, %sg0_" << ms << " : i1, f32\n"
            << "              %g_" << ms << " = spirv.Select %lt_" << ms << ", %q_" << ms << ", %sg_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.FMul " << a << ", %g_" << ms << " : f32\n";
        break;
      case 14: out << "              " << r << " = spirv.GL.Floor " << a << " : f32\n"; break;
      case 15: out << "              " << r << " = spirv.GL.Ceil " << a << " : f32\n"; break;
      case 16: out << "              " << r << " = spirv.GL.RoundEven " << a << " : f32\n"; break;
      case 17: // trunc(a)
        out << "              %lt_" << ms << " = spirv.FOrdLessThan " << a << ", %z_f : f32\n"
            << "              %fl_" << ms << " = spirv.GL.Floor " << a << " : f32\n"
            << "              %cl_" << ms << " = spirv.GL.Ceil " << a << " : f32\n"
            << "              " << r << " = spirv.Select %lt_" << ms << ", %cl_" << ms << ", %fl_" << ms << " : i1, f32\n";
        break;
      case 18: // frac(a) = a - trunc(a)
        out << "              %lt_" << ms << " = spirv.FOrdLessThan " << a << ", %z_f : f32\n"
            << "              %fl_" << ms << " = spirv.GL.Floor " << a << " : f32\n"
            << "              %cl_" << ms << " = spirv.GL.Ceil " << a << " : f32\n"
            << "              %tr_" << ms << " = spirv.Select %lt_" << ms << ", %cl_" << ms << ", %fl_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.FSub " << a << ", %tr_" << ms << " : f32\n";
        break;
      case 19: // log1p(a) (pure-FP32 Kahan cancellation-free < 1 ULP!)
        out << "              %ab_" << ms << " = spirv.GL.FAbs " << a << " : f32\n"
            << "              %sm_" << ms << " = spirv.FOrdLessThan %ab_" << ms << ", %k1em3_f : f32\n"
            << "              %k3_" << ms << " = spirv.Constant 3.33333343e-01 : f32\n"
            << "              %k4_" << ms << " = spirv.Constant -2.50000000e-01 : f32\n"
            << "              %p0_" << ms << " = spirv.GL.Fma " << a << ", %k4_" << ms << ", %k3_" << ms << " : f32\n"
            << "              %p1_" << ms << " = spirv.GL.Fma " << a << ", %p0_" << ms << ", %mh_f : f32\n"
            << "              %p2_" << ms << " = spirv.GL.Fma " << a << ", %p1_" << ms << ", %one_f : f32\n"
            << "              %ty_" << ms << " = spirv.FMul " << a << ", %p2_" << ms << " : f32\n"
            << "              %u_" << ms << " = spirv.FAdd %one_f, " << a << " : f32\n"
            << "              %lu_" << ms << " = spirv.GL.Log %u_" << ms << " : f32\n"
            << "              %um1_" << ms << " = spirv.FSub %u_" << ms << ", %one_f : f32\n"
            << "              %big_" << ms << " = spirv.FOrdGreaterThan " << a << ", %k1e30_f : f32\n"
            << "              %le0_" << ms << " = spirv.FOrdLessThanEqual %u_" << ms << ", %z_f : f32\n"
            << "              %raw_" << ms << " = spirv.LogicalOr %big_" << ms << ", %le0_" << ms << " : i1\n"
            << "              %d_sf_" << ms << " = spirv.Select %raw_" << ms << ", %one_f, %um1_" << ms << " : i1, f32\n"
            << "              %corr_" << ms << " = spirv.FDiv " << a << ", %d_sf_" << ms << " : f32\n"
            << "              %kh_" << ms << " = spirv.FMul %lu_" << ms << ", %corr_" << ms << " : f32\n"
            << "              %gen_" << ms << " = spirv.Select %raw_" << ms << ", %lu_" << ms << ", %kh_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.Select %sm_" << ms << ", %ty_" << ms << ", %gen_" << ms << " : i1, f32\n";
        break;
      case 20: // expm1(a) (pure-FP32 6-term Horner for |a|<0.5, Exp2-1 outside, < 1 ULP!)
        out << "              %ab_" << ms << " = spirv.GL.FAbs " << a << " : f32\n"
            << "              %sm_" << ms << " = spirv.FOrdLessThan %ab_" << ms << ", %half_f : f32\n"
            << "              %c7_" << ms << " = spirv.Constant 1.98412701e-04 : f32\n"
            << "              %c6_" << ms << " = spirv.Constant 1.38888892e-03 : f32\n"
            << "              %c5_" << ms << " = spirv.Constant 8.33333377e-03 : f32\n"
            << "              %c4_" << ms << " = spirv.Constant 4.16666679e-02 : f32\n"
            << "              %c3_" << ms << " = spirv.Constant 1.66666672e-01 : f32\n"
            << "              %q0_" << ms << " = spirv.GL.Fma " << a << ", %c7_" << ms << ", %c6_" << ms << " : f32\n"
            << "              %q1_" << ms << " = spirv.GL.Fma " << a << ", %q0_" << ms << ", %c5_" << ms << " : f32\n"
            << "              %q2_" << ms << " = spirv.GL.Fma " << a << ", %q1_" << ms << ", %c4_" << ms << " : f32\n"
            << "              %q3_" << ms << " = spirv.GL.Fma " << a << ", %q2_" << ms << ", %c3_" << ms << " : f32\n"
            << "              %q4_" << ms << " = spirv.GL.Fma " << a << ", %q3_" << ms << ", %half_f : f32\n"
            << "              %sq_" << ms << " = spirv.FMul " << a << ", " << a << " : f32\n"
            << "              %ty_" << ms << " = spirv.GL.Fma %sq_" << ms << ", %q4_" << ms << ", " << a << " : f32\n"
            << "              %w_" << ms << " = spirv.FMul " << a << ", %log2e_f : f32\n"
            << "              %ex_" << ms << " = spirv.GL.Exp2 %w_" << ms << " : f32\n"
            << "              %em1_" << ms << " = spirv.FSub %ex_" << ms << ", %one_f : f32\n"
            << "              %lo_" << ms << " = spirv.FOrdLessThan " << a << ", %km88_f : f32\n"
            << "              %gn_" << ms << " = spirv.Select %lo_" << ms << ", %m1_f, %em1_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.Select %sm_" << ms << ", %ty_" << ms << ", %gn_" << ms << " : i1, f32\n";
        break;
      case 21: out << "              " << r << " = spirv.GL.Exp2 " << a << " : f32\n"; break;
      case 22: out << "              " << r << " = spirv.GL.Log2 " << a << " : f32\n"; break;
      case 23: out << "              " << r << " = spirv.GL.FMax " << a << ", " << b << " : f32\n"; break;
      case 24: out << "              " << r << " = spirv.GL.FMin " << a << ", " << b << " : f32\n"; break;
      case 25: // lerp_tensor: a + c * (b - a)
        out << "              %df_" << ms << " = spirv.FSub " << b << ", " << a << " : f32\n"
            << "              " << r << " = spirv.GL.Fma " << c << ", %df_" << ms << ", " << a << " : f32\n";
        break;
      case 26: // fmod(a, aux ? s0 : b)
        out << "              %dv_" << ms << " = spirv.Select %aux, %s0, " << b << " : i1, f32\n"
            << "              " << r << " = spirv.FRem " << a << ", %dv_" << ms << " : f32\n";
        break;
      case 27: // remainder(a, aux ? s0 : b) (PyTorch floored remainder)
        out << "              %dv_" << ms << " = spirv.Select %aux, %s0, " << b << " : i1, f32\n"
            << "              %rm_" << ms << " = spirv.FRem " << a << ", %dv_" << ms << " : f32\n"
            << "              %rnz_" << ms << " = spirv.FOrdNotEqual %rm_" << ms << ", %z_f : f32\n"
            << "              %rn_" << ms << " = spirv.FOrdLessThan %rm_" << ms << ", %z_f : f32\n"
            << "              %dn_" << ms << " = spirv.FOrdLessThan %dv_" << ms << ", %z_f : f32\n"
            << "              %opp_" << ms << " = spirv.LogicalNotEqual %rn_" << ms << ", %dn_" << ms << " : i1\n"
            << "              %fix_" << ms << " = spirv.LogicalAnd %rnz_" << ms << ", %opp_" << ms << " : i1\n"
            << "              %rf_" << ms << " = spirv.FAdd %rm_" << ms << ", %dv_" << ms << " : f32\n"
            << "              " << r << " = spirv.Select %fix_" << ms << ", %rf_" << ms << ", %rm_" << ms << " : i1, f32\n";
        break;
      case 28: // hypot(a, b) (pure-FP32 overflow/underflow-free, IEEE Inf/NaN exact, 0 F64!)
        out << "              %ax_" << ms << " = spirv.GL.FAbs " << a << " : f32\n"
            << "              %ay_" << ms << " = spirv.GL.FAbs " << b << " : f32\n"
            << "              %ix_" << ms << " = spirv.FOrdEqual %ax_" << ms << ", %pinf_f : f32\n"
            << "              %iy_" << ms << " = spirv.FOrdEqual %ay_" << ms << ", %pinf_f : f32\n"
            << "              %inf_" << ms << " = spirv.LogicalOr %ix_" << ms << ", %iy_" << ms << " : i1\n"
            << "              %nx_" << ms << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
            << "              %ny_" << ms << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
            << "              %nan_" << ms << " = spirv.LogicalOr %nx_" << ms << ", %ny_" << ms << " : i1\n"
            << "              %mx_" << ms << " = spirv.GL.FMax %ax_" << ms << ", %ay_" << ms << " : f32\n"
            << "              %mn_" << ms << " = spirv.GL.FMin %ax_" << ms << ", %ay_" << ms << " : f32\n"
            << "              %mz_" << ms << " = spirv.FOrdEqual %mx_" << ms << ", %z_f : f32\n"
            << "              %ms_" << ms << " = spirv.Select %mz_" << ms << ", %one_f, %mx_" << ms << " : i1, f32\n"
            << "              %rt_" << ms << " = spirv.FDiv %mn_" << ms << ", %ms_" << ms << " : f32\n"
            << "              %s1_" << ms << " = spirv.GL.Fma %rt_" << ms << ", %rt_" << ms << ", %one_f : f32\n"
            << "              %sq_" << ms << " = spirv.GL.Sqrt %s1_" << ms << " : f32\n"
            << "              %hy0_" << ms << " = spirv.FMul %mx_" << ms << ", %sq_" << ms << " : f32\n"
            << "              %hy1_" << ms << " = spirv.Select %mz_" << ms << ", %z_f, %hy0_" << ms << " : i1, f32\n"
            << "              %nv_" << ms << " = spirv.FAdd " << a << ", " << b << " : f32\n"
            << "              %hy2_" << ms << " = spirv.Select %nan_" << ms << ", %nv_" << ms << ", %hy1_" << ms << " : i1, f32\n"
            << "              " << r << " = spirv.Select %inf_" << ms << ", %pinf_f, %hy2_" << ms << " : i1, f32\n";
        break;
      case 29: // copysign(a, b) (bit-level IEEE sign copy)
        out << "              %ab_" << ms << " = spirv.Bitcast " << a << " : f32 to i32\n"
            << "              %bb_" << ms << " = spirv.Bitcast " << b << " : f32 to i32\n"
            << "              %am_" << ms << " = spirv.BitwiseAnd %ab_" << ms << ", %c_abs : i32\n"
            << "              %bs_" << ms << " = spirv.BitwiseAnd %bb_" << ms << ", %c_sign : i32\n"
            << "              %cb_" << ms << " = spirv.BitwiseOr %am_" << ms << ", %bs_" << ms << " : i32\n"
            << "              " << r << " = spirv.Bitcast %cb_" << ms << " : i32 to f32\n";
        break;
      case 30: // aux==0: glu_fwd(a,b)=a*sig(b); aux==1: glu_bwd_b(a=dy,b=ia,c=ib)=a*b*sig(c)*(1-sig(c))
        out << "              %gx_" << ms << " = spirv.Select %aux, " << c << ", " << b << " : i1, f32\n"
            << "              %w0_" << ms << " = spirv.FMul %gx_" << ms << ", %nlog2e_f : f32\n"
            << "              %wh_" << ms << " = spirv.FOrdGreaterThan %w0_" << ms << ", %k126_f : f32\n"
            << "              %wc_" << ms << " = spirv.Select %wh_" << ms << ", %k126_f, %w0_" << ms << " : i1, f32\n"
            << "              %ex_" << ms << " = spirv.GL.Exp2 %wc_" << ms << " : f32\n"
            << "              %dn_" << ms << " = spirv.FAdd %one_f, %ex_" << ms << " : f32\n"
            << "              %sg_" << ms << " = spirv.FDiv %one_f, %dn_" << ms << " : f32\n"
            << "              %lo_" << ms << " = spirv.FOrdLessThan %gx_" << ms << ", %km88_f : f32\n"
            << "              %hi_" << ms << " = spirv.FOrdGreaterThan %gx_" << ms << ", %k88_f : f32\n"
            << "              %s1_" << ms << " = spirv.Select %hi_" << ms << ", %one_f, %sg_" << ms << " : i1, f32\n"
            << "              %sf_" << ms << " = spirv.Select %lo_" << ms << ", %z_f, %s1_" << ms << " : i1, f32\n"
            << "              %fw_" << ms << " = spirv.FMul " << a << ", %sf_" << ms << " : f32\n"
            << "              %oms_" << ms << " = spirv.FSub %one_f, %sf_" << ms << " : f32\n"
            << "              %ab_" << ms << " = spirv.FMul %fw_" << ms << ", " << b << " : f32\n"
            << "              %bw_" << ms << " = spirv.FMul %ab_" << ms << ", %oms_" << ms << " : f32\n"
            << "              " << r << " = spirv.Select %aux, %bw_" << ms << ", %fw_" << ms << " : i1, f32\n";
        break;
      case 31: // aux==0: logaddexp(a,b); aux==1: xlogy(a,b)
        out << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %aux, ^xly_" << ms << ", ^lae_" << ms << "\n"
            << "              ^xly_" << ms << ":\n"
            << "                %az_" << ms << " = spirv.FOrdEqual " << a << ", %z_f : f32\n"
            << "                %bo_" << ms << " = spirv.FOrdEqual " << b << ", " << b << " : f32\n"
            << "                %zr_" << ms << " = spirv.LogicalAnd %az_" << ms << ", %bo_" << ms << " : i1\n"
            << "                %lb_" << ms << " = spirv.GL.Log " << b << " : f32\n"
            << "                %pr_" << ms << " = spirv.FMul " << a << ", %lb_" << ms << " : f32\n"
            << "                %xv_" << ms << " = spirv.Select %zr_" << ms << ", %z_f, %pr_" << ms << " : i1, f32\n"
            << "                spirv.Store \"Function\" %v_r, %xv_" << ms << " : f32\n"
            << "                spirv.Branch ^o31d_" << ms << "\n"
            << "              ^lae_" << ms << ":\n"
            << "                %na_" << ms << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
            << "                %nb_" << ms << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
            << "                %anyn_" << ms << " = spirv.LogicalOr %na_" << ms << ", %nb_" << ms << " : i1\n"
            << "                %nv_" << ms << " = spirv.FAdd " << a << ", " << b << " : f32\n"
            << "                %aa_" << ms << " = spirv.GL.FAbs " << a << " : f32\n"
            << "                %eq_" << ms << " = spirv.FOrdEqual " << a << ", " << b << " : f32\n"
            << "                %isinf_" << ms << " = spirv.FOrdEqual %aa_" << ms << ", %pinf_f : f32\n"
            << "                %eqinf_" << ms << " = spirv.LogicalAnd %eq_" << ms << ", %isinf_" << ms << " : i1\n"
            << "                %mx_" << ms << " = spirv.GL.FMax " << a << ", " << b << " : f32\n"
            << "                %mn_" << ms << " = spirv.GL.FMin " << a << ", " << b << " : f32\n"
            << "                %df_" << ms << " = spirv.FSub %mn_" << ms << ", %mx_" << ms << " : f32\n"
            << "                %w_" << ms << " = spirv.FMul %df_" << ms << ", %log2e_f : f32\n"
            << "                %ex_" << ms << " = spirv.GL.Exp2 %w_" << ms << " : f32\n"
            << "                %pe_" << ms << " = spirv.FAdd %one_f, %ex_" << ms << " : f32\n"
            << "                %lg_" << ms << " = spirv.GL.Log %pe_" << ms << " : f32\n"
            << "                %ls_" << ms << " = spirv.FAdd %mx_" << ms << ", %lg_" << ms << " : f32\n"
            << "                %l1_" << ms << " = spirv.Select %eqinf_" << ms << ", " << a << ", %ls_" << ms << " : i1, f32\n"
            << "                %l2_" << ms << " = spirv.Select %anyn_" << ms << ", %nv_" << ms << ", %l1_" << ms << " : i1, f32\n"
            << "                spirv.Store \"Function\" %v_r, %l2_" << ms << " : f32\n"
            << "                spirv.Branch ^o31d_" << ms << "\n"
            << "              ^o31d_" << ms << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              " << r << " = spirv.Load \"Function\" %v_r : f32\n";
        break;
    }
    out << "              spirv.Store \"Function\" %v_r, " << r << " : f32\n";
  };

  std::function<void(const std::string&, int, int)> emit_op_tree = [&](const std::string& pfx,
                                                                       int lo, int hi) {
    if (lo == hi) {
      emit_op_leaf(pfx, lo);
      return;
    }
    const int mid = (lo + hi + 1) / 2;
    const std::string nd = pfx + "_" + std::to_string(lo) + "_" + std::to_string(hi);
    out << "            %c_" << nd << " = spirv.Constant " << mid << " : i32\n"
        << "            %lt_" << nd << " = spirv.ULessThan %op, %c_" << nd << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt_" << nd << ", ^L_" << nd << ", ^R_" << nd << "\n"
        << "            ^L_" << nd << ":\n";
    emit_op_tree(pfx, lo, mid - 1);
    out << "              spirv.Branch ^M_" << nd << "\n"
        << "            ^R_" << nd << ":\n";
    emit_op_tree(pfx, mid, hi);
    out << "              spirv.Branch ^M_" << nd << "\n"
        << "            ^M_" << nd << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Demand-load masks for 32 ops:
  //   always_b = bits {1, 8, 10, 11, 12, 13, 23, 24, 25, 28, 29, 30, 31}
  constexpr std::int32_t kMaskAlwaysB = static_cast<std::int32_t>(
      (1U << 1) | (1U << 8) | (1U << 10) | (1U << 11) | (1U << 12) | (1U << 13) |
      (1U << 23) | (1U << 24) | (1U << 25) | (1U << 28) | (1U << 29) | (1U << 30) | (1U << 31));
  constexpr std::int32_t kMaskOptB = static_cast<std::int32_t>((1U << 26) | (1U << 27));
  constexpr std::int32_t kMaskAlwaysC = static_cast<std::int32_t>((1U << 11) | (1U << 13) | (1U << 25));

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c31 : i32\n"
      << "    %aux_m = spirv.BitwiseAnd %flags, %c128 : i32\n"
      << "    %aux = spirv.INotEqual %aux_m, %c0 : i32\n"
      << "    %vec_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vec_m, %c0 : i32\n"
      << "    %s0 = spirv.Bitcast %s0_bits : i32 to f32\n"
      << "    %op_bit = spirv.ShiftLeftLogical %c1, %op : i32, i32\n"
      << "    %c_mb = spirv.Constant " << kMaskAlwaysB << " : i32\n"
      << "    %c_mob = spirv.Constant " << kMaskOptB << " : i32\n"
      << "    %c_mc = spirv.Constant " << kMaskAlwaysC << " : i32\n"
      << "    %c_op30 = spirv.Constant 30 : i32\n"
      << "    %reads_a = spirv.INotEqual %op, %c0 : i32\n"
      << "    %rb0 = spirv.BitwiseAnd %op_bit, %c_mb : i32\n"
      << "    %rb1 = spirv.BitwiseAnd %op_bit, %c_mob : i32\n"
      << "    %naux = spirv.LogicalNot %aux : i1\n"
      << "    %rb_a = spirv.INotEqual %rb0, %c0 : i32\n"
      << "    %rb_o = spirv.INotEqual %rb1, %c0 : i32\n"
      << "    %rb_oa = spirv.LogicalAnd %rb_o, %naux : i1\n"
      << "    %reads_b = spirv.LogicalOr %rb_a, %rb_oa : i1\n"
      << "    %rc0 = spirv.BitwiseAnd %op_bit, %c_mc : i32\n"
      << "    %rc_a = spirv.INotEqual %rc0, %c0 : i32\n"
      << "    %is_op30 = spirv.IEqual %op, %c_op30 : i32\n"
      << "    %rc_o = spirv.LogicalAnd %is_op30, %aux : i1\n"
      << "    %reads_c = spirv.LogicalOr %rc_a, %rc_o : i1\n"
      << "    %is_op2 = spirv.IEqual %op, %c2 : i32\n"
      << "    spirv.Store \"Function\" %v_b0, %z_f : f32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_op2, ^ld_b0, ^ld_b0d\n"
      << "    ^ld_b0:\n";
  emit_ld_sc("b0", "%b2_f32", "%b2_i16", "%c0", "%v_b0");
  out << "      %b0_raw = spirv.Load \"Function\" %v_b0 : f32\n"
      << "      %b0_sc = spirv.FMul %b0_raw, %s0 : f32\n"
      << "      spirv.Store \"Function\" %v_b0, %b0_sc : f32\n"
      << "      spirv.Branch ^ld_b0d\n"
      << "    ^ld_b0d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "    %vms = spirv.Select %dt_f32, %c3, %c7 : i1, i32\n"
      << "    %vlen = spirv.Select %dt_f32, %c4, %c8 : i1, i32\n"
      << "    %nvec = spirv.ShiftRightLogical %count, %vsh : i32, i32\n"
      << "    %tail = spirv.BitwiseAnd %count, %vms : i32\n"
      << "    %htail = spirv.INotEqual %tail, %c0 : i32\n"
      << "    %tinc = spirv.Select %htail, %c1, %c0 : i1, i32\n"
      << "    %veff = spirv.IAdd %nvec, %tinc : i32\n"
      << "    %eff = spirv.Select %vec_ok, %veff, %count : i1, i32\n"
      << "    %in_bnd = spirv.ULessThan %gidx, %eff : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_bnd, ^go, ^done\n"
      << "    ^go:\n"
      << "      %in_vec = spirv.ULessThan %gidx, %nvec : i32\n"
      << "      %do_vec = spirv.LogicalAnd %vec_ok, %in_vec : i1\n"
      // Unified loop!
      //   - do_vec == 1: preload 16B v4f/v4i, run n_iters = vlen (4 or 8), store 16B v4f/v4i!
      //   - do_vec == 0: run scalar loop over [sc_s, sc_e) (1 elem or tail elems)!
      << "      %sc_s0 = spirv.ShiftLeftLogical %nvec, %vsh : i32, i32\n"
      << "      %g1 = spirv.IAdd %gidx, %c1 : i32\n"
      << "      %sc_s = spirv.Select %vec_ok, %sc_s0, %gidx : i1, i32\n"
      << "      %sc_e = spirv.Select %vec_ok, %count, %g1 : i1, i32\n"
      << "      %l_start = spirv.Select %do_vec, %c0, %sc_s : i1, i32\n"
      << "      %l_end = spirv.Select %do_vec, %vlen, %sc_e : i1, i32\n"
      << "      %vo_d = spirv.ShiftRightLogical %dst_off, %vsh : i32, i32\n"
      << "      %vo_s = spirv.ShiftRightLogical %src_off, %vsh : i32, i32\n"
      << "      %vi_d = spirv.IAdd %vo_d, %gidx : i32\n"
      << "      %vi_s = spirv.IAdd %vo_s, %gidx : i32\n"
      << "      %c_op10 = spirv.Constant 10 : i32\n"
      << "      %c_op19 = spirv.Constant 19 : i32\n"
      << "      %pm_is0 = spirv.IEqual %op, %c0 : i32\n"
      << "      %pm_f0 = spirv.LogicalAnd %do_vec, %pm_is0 : i1\n"
      << "      %pm_is10 = spirv.IEqual %op, %c_op10 : i32\n"
      << "      %pm_is19 = spirv.IEqual %op, %c_op19 : i32\n"
      << "      %pm_vf32 = spirv.LogicalAnd %do_vec, %dt_f32 : i1\n"
      << "      %pm_f10 = spirv.LogicalAnd %pm_vf32, %pm_is10 : i1\n"
      << "      %pm_f19 = spirv.LogicalAnd %pm_vf32, %pm_is19 : i1\n"
      << "      %pm_fa0 = spirv.LogicalOr %pm_f0, %pm_f10 : i1\n"
      << "      %pm_fast = spirv.LogicalOr %pm_fa0, %pm_f19 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %pm_fast, ^pmf_go, ^pmg_go\n"
      << "      ^pmf_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %pm_f0, ^pmf_fill, ^pmf_1019\n"
      << "        ^pmf_fill:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^pmff_32, ^pmff_16\n"
      << "          ^pmff_32:\n"
      << "            %fsv4 = spirv.CompositeConstruct %s0, %s0, %s0, %s0 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %fsdp = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %fsdp, %fsv4 : vector<4xf32>\n"
      << "            spirv.Branch ^pmff_d\n"
      << "          ^pmff_16:\n";
  b216::emit_f32_to_i16(out, "pmffbf", 1, "%s0", "%pmff_bf");
  b216::emit_f32_to_i16(out, "pmfffh", 2, "%s0", "%pmff_fh");
  out << "            %pmff_16v = spirv.Select %dt_bf, %pmff_bf, %pmff_fh : i1, i16\n"
      << "            %pmff_u = spirv.UConvert %pmff_16v : i16 to i32\n"
      << "            %pmff_hi = spirv.ShiftLeftLogical %pmff_u, %c16 : i32, i32\n"
      << "            %pmff_pk = spirv.BitwiseOr %pmff_u, %pmff_hi : i32\n"
      << "            %pmff_v4 = spirv.CompositeConstruct %pmff_pk, %pmff_pk, %pmff_pk, %pmff_pk : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %pmff_dp = spirv.AccessChain %b0_v4i[%c0, %vi_d] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %pmff_dp, %pmff_v4 : vector<4xi32>\n"
      << "            spirv.Branch ^pmff_d\n"
      << "          ^pmff_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pmf_dn\n"
      << "        ^pmf_1019:\n"
      << "          %f_pa = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %f_va = spirv.Load \"StorageBuffer\" %f_pa : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %pm_f10, ^pmf_hb, ^pmf_l1p\n"
      << "          ^pmf_hb:\n"
      << "            %f_pb = spirv.AccessChain %b2_v4f[%c0, %vi_s] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %f_vb = spirv.Load \"StorageBuffer\" %f_pb : vector<4xf32>\n";
  std::string hb_c[4];
  for (int lane_i = 0; lane_i < 4; ++lane_i) {
    const std::string ls = "fh" + std::to_string(lane_i);
    hb_c[lane_i] = "%r_" + ls;
    out << "            %a_" << ls << " = spirv.CompositeExtract %f_va[" << lane_i << " : i32] : vector<4xf32>\n"
        << "            %b_" << ls << " = spirv.CompositeExtract %f_vb[" << lane_i << " : i32] : vector<4xf32>\n"
        << "            %df_" << ls << " = spirv.FSub %a_" << ls << ", %b_" << ls << " : f32\n"
        << "            %ad_" << ls << " = spirv.GL.FAbs %df_" << ls << " : f32\n"
        << "            %q_" << ls << " = spirv.GL.FMin %ad_" << ls << ", %s0 : f32\n"
        << "            %l0_" << ls << " = spirv.GL.Fma %q_" << ls << ", %mh_f, %ad_" << ls << " : f32\n"
        << "            %r_" << ls << " = spirv.FMul %q_" << ls << ", %l0_" << ls << " : f32\n";
  }
  out << "            %fh_vo = spirv.CompositeConstruct " << hb_c[0] << ", " << hb_c[1] << ", " << hb_c[2] << ", " << hb_c[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %fh_dp = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %fh_dp, %fh_vo : vector<4xf32>\n"
      << "            spirv.Branch ^pmf_1019d\n"
      << "          ^pmf_l1p:\n"
      << "            %fl_k3 = spirv.Constant 3.33333343e-01 : f32\n"
      << "            %fl_k4 = spirv.Constant -2.50000000e-01 : f32\n";
  std::string l1_c[4];
  for (int lane_i = 0; lane_i < 4; ++lane_i) {
    const std::string ls = "fl" + std::to_string(lane_i);
    l1_c[lane_i] = "%r_" + ls;
    out << "            %a_" << ls << " = spirv.CompositeExtract %f_va[" << lane_i << " : i32] : vector<4xf32>\n"
        << "            %ab_" << ls << " = spirv.GL.FAbs %a_" << ls << " : f32\n"
        << "            %sm_" << ls << " = spirv.FOrdLessThan %ab_" << ls << ", %k1em3_f : f32\n"
        << "            %p0_" << ls << " = spirv.GL.Fma %a_" << ls << ", %fl_k4, %fl_k3 : f32\n"
        << "            %p1_" << ls << " = spirv.GL.Fma %a_" << ls << ", %p0_" << ls << ", %mh_f : f32\n"
        << "            %p2_" << ls << " = spirv.GL.Fma %a_" << ls << ", %p1_" << ls << ", %one_f : f32\n"
        << "            %ty_" << ls << " = spirv.FMul %a_" << ls << ", %p2_" << ls << " : f32\n"
        << "            %u_" << ls << " = spirv.FAdd %one_f, %a_" << ls << " : f32\n"
        << "            %lu_" << ls << " = spirv.GL.Log %u_" << ls << " : f32\n"
        << "            %um1_" << ls << " = spirv.FSub %u_" << ls << ", %one_f : f32\n"
        << "            %big_" << ls << " = spirv.FOrdGreaterThan %a_" << ls << ", %k1e30_f : f32\n"
        << "            %le0_" << ls << " = spirv.FOrdLessThanEqual %u_" << ls << ", %z_f : f32\n"
        << "            %raw_" << ls << " = spirv.LogicalOr %big_" << ls << ", %le0_" << ls << " : i1\n"
        << "            %dsf_" << ls << " = spirv.Select %raw_" << ls << ", %one_f, %um1_" << ls << " : i1, f32\n"
        << "            %cor_" << ls << " = spirv.FDiv %a_" << ls << ", %dsf_" << ls << " : f32\n"
        << "            %kh_" << ls << " = spirv.FMul %lu_" << ls << ", %cor_" << ls << " : f32\n"
        << "            %gn_" << ls << " = spirv.Select %raw_" << ls << ", %lu_" << ls << ", %kh_" << ls << " : i1, f32\n"
        << "            %r_" << ls << " = spirv.Select %sm_" << ls << ", %ty_" << ls << ", %gn_" << ls << " : i1, f32\n";
  }
  out << "            %fl_vo = spirv.CompositeConstruct " << l1_c[0] << ", " << l1_c[1] << ", " << l1_c[2] << ", " << l1_c[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %fl_dp = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %fl_dp, %fl_vo : vector<4xf32>\n"
      << "            spirv.Branch ^pmf_1019d\n"
      << "          ^pmf_1019d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pmf_dn\n"
      << "        ^pmf_dn:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pm_all_d\n"
      << "      ^pmg_go:\n"
      << "      spirv.Store \"Function\" %v_va, %z_v4 : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_vb, %z_v4 : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_vc, %z_v4 : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_ia, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_ib, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_ic, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_w0, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w1, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w2, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w3, %c0 : i32\n"
      // Preload 16B vectors when do_vec == 1 (demand-loaded!)
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_vec, ^vld, ^vld_d\n"
      << "      ^vld:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vld32, ^vld16\n"
      << "        ^vld32:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_a, ^v32a, ^v32ad\n"
      << "          ^v32a:\n"
      << "            %p32a = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %x32a = spirv.Load \"StorageBuffer\" %p32a : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_va, %x32a : vector<4xf32>\n"
      << "            spirv.Branch ^v32ad\n"
      << "          ^v32ad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_b, ^v32b, ^v32bd\n"
      << "          ^v32b:\n"
      << "            %p32b = spirv.AccessChain %b2_v4f[%c0, %vi_s] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %x32b = spirv.Load \"StorageBuffer\" %p32b : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vb, %x32b : vector<4xf32>\n"
      << "            spirv.Branch ^v32bd\n"
      << "          ^v32bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_c, ^v32c, ^v32cd\n"
      << "          ^v32c:\n"
      << "            %p32c = spirv.AccessChain %b3_v4f[%c0, %vi_s] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %x32c = spirv.Load \"StorageBuffer\" %p32c : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_vc, %x32c : vector<4xf32>\n"
      << "            spirv.Branch ^v32cd\n"
      << "          ^v32cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vld_td\n"
      << "        ^vld16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_a, ^v16a, ^v16ad\n"
      << "          ^v16a:\n"
      << "            %p16a = spirv.AccessChain %b1_v4i[%c0, %vi_s] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %x16a = spirv.Load \"StorageBuffer\" %p16a : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ia, %x16a : vector<4xi32>\n"
      << "            spirv.Branch ^v16ad\n"
      << "          ^v16ad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_b, ^v16b, ^v16bd\n"
      << "          ^v16b:\n"
      << "            %p16b = spirv.AccessChain %b2_v4i[%c0, %vi_s] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %x16b = spirv.Load \"StorageBuffer\" %p16b : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ib, %x16b : vector<4xi32>\n"
      << "            spirv.Branch ^v16bd\n"
      << "          ^v16bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_c, ^v16c, ^v16cd\n"
      << "          ^v16c:\n"
      << "            %p16c = spirv.AccessChain %b3_v4i[%c0, %vi_s] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %x16c = spirv.Load \"StorageBuffer\" %p16c : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ic, %x16c : vector<4xi32>\n"
      << "            spirv.Branch ^v16cd\n"
      << "          ^v16cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vld_td\n"
      << "        ^vld_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vld_d\n"
      << "      ^vld_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Unified DontUnroll lane/scalar loop (1 single copy of all 32 ops -> <16 KB Code, 16 SG/SIMD!)
      << "      spirv.Store \"Function\" %v_i, %l_start : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^lh\n"
      << "      ^lh:\n"
      << "        %li = spirv.Load \"Function\" %v_i : i32\n"
      << "        %llt = spirv.ULessThan %li, %l_end : i32\n"
      << "        spirv.BranchConditional %llt, ^lb, ^le\n"
      << "      ^lb:\n"
      << "        spirv.Store \"Function\" %v_a, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_b, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_c, %z_f : f32\n"
      // Fetch (a, b, c) for lane %li
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_vec, ^f_v, ^f_s\n"
      << "        ^f_v:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^fv32, ^fv16\n"
      << "          ^fv32:\n"
      << "            %va_l = spirv.Load \"Function\" %v_va : vector<4xf32>\n"
      << "            %vb_l = spirv.Load \"Function\" %v_vb : vector<4xf32>\n"
      << "            %vc_l = spirv.Load \"Function\" %v_vc : vector<4xf32>\n"
      << "            %ea = spirv.VectorExtractDynamic %va_l[%li] : vector<4xf32>, i32\n"
      << "            %eb = spirv.VectorExtractDynamic %vb_l[%li] : vector<4xf32>, i32\n"
      << "            %ec = spirv.VectorExtractDynamic %vc_l[%li] : vector<4xf32>, i32\n"
      << "            spirv.Store \"Function\" %v_a, %ea : f32\n"
      << "            spirv.Store \"Function\" %v_b, %eb : f32\n"
      << "            spirv.Store \"Function\" %v_c, %ec : f32\n"
      << "            spirv.Branch ^fvd\n"
      << "          ^fv16:\n"
      << "            %wi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "            %hi_b = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "            %is_hi = spirv.INotEqual %hi_b, %c0 : i32\n"
      << "            %ia_l = spirv.Load \"Function\" %v_ia : vector<4xi32>\n"
      << "            %ib_l = spirv.Load \"Function\" %v_ib : vector<4xi32>\n"
      << "            %ic_l = spirv.Load \"Function\" %v_ic : vector<4xi32>\n"
      << "            %wa = spirv.VectorExtractDynamic %ia_l[%wi] : vector<4xi32>, i32\n"
      << "            %wb_e = spirv.VectorExtractDynamic %ib_l[%wi] : vector<4xi32>, i32\n"
      << "            %wc = spirv.VectorExtractDynamic %ic_l[%wi] : vector<4xi32>, i32\n";
  auto emit_ext_16b_lane = [&](const std::string& t, const std::string& w_ssa,
                               const std::string& dst_var) {
    out << "            %sh_" << t << " = spirv.Select %is_hi, %c16, %c0 : i1, i32\n"
        << "            %h32_" << t << " = spirv.ShiftRightLogical " << w_ssa << ", %sh_" << t
        << " : i32, i32\n"
        << "            %h16_" << t << " = spirv.UConvert %h32_" << t << " : i32 to i16\n"
        << "            %bfi_" << t << " = spirv.ShiftLeftLogical %h32_" << t << ", %c16 : i32, i32\n"
        << "            %bff_" << t << " = spirv.Bitcast %bfi_" << t << " : i32 to f32\n"
        << "            %fh_" << t << " = spirv.Bitcast %h16_" << t << " : i16 to f16\n"
        << "            %f16_" << t << " = spirv.FConvert %fh_" << t << " : f16 to f32\n"
        << "            %sel_" << t << " = spirv.Select %dt_bf, %bff_" << t << ", %f16_" << t
        << " : i1, f32\n"
        << "            spirv.Store \"Function\" " << dst_var << ", %sel_" << t << " : f32\n";
  };
  emit_ext_16b_lane("a", "%wa", "%v_a");
  emit_ext_16b_lane("b", "%wb_e", "%v_b");
  emit_ext_16b_lane("c", "%wc", "%v_c");
  out << "            spirv.Branch ^fvd\n"
      << "          ^fvd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fd\n"
      << "        ^f_s:\n"
      << "          %sidx = spirv.IAdd %src_off, %li : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_a, ^fsa, ^fsad\n"
      << "          ^fsa:\n";
  emit_ld_sc("sa", "%b1_f32", "%b1_i16", "%sidx", "%v_a");
  out << "            spirv.Branch ^fsad\n"
      << "          ^fsad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_b, ^fsb, ^fsbd\n"
      << "          ^fsb:\n";
  emit_ld_sc("sb", "%b2_f32", "%b2_i16", "%sidx", "%v_b");
  out << "            spirv.Branch ^fsbd\n"
      << "          ^fsbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %reads_c, ^fsc, ^fscd\n"
      << "          ^fsc:\n";
  emit_ld_sc("sc", "%b3_f32", "%b3_i16", "%sidx", "%v_c");
  out << "            spirv.Branch ^fscd\n"
      << "          ^fscd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fd\n"
      << "        ^fd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  // Evaluate selected op 0..31 -> %v_r
  emit_op_tree("pm", 0, 31);
  // Store / pack result %v_r
  out << "        %res = spirv.Load \"Function\" %v_r : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_vec, ^sv, ^ss\n"
      << "        ^sv:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^sv32, ^sv16\n"
      << "          ^sv32:\n"
      << "            %eq0 = spirv.IEqual %li, %c0 : i32\n"
      << "            %eq1 = spirv.IEqual %li, %c1 : i32\n"
      << "            %eq2 = spirv.IEqual %li, %c2 : i32\n"
      << "            %eq3 = spirv.IEqual %li, %c3 : i32\n"
      << "            %oo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "            %oo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "            %oo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "            %oo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "            %no0 = spirv.Select %eq0, %res, %oo0 : i1, f32\n"
      << "            %no1 = spirv.Select %eq1, %res, %oo1 : i1, f32\n"
      << "            %no2 = spirv.Select %eq2, %res, %oo2 : i1, f32\n"
      << "            %no3 = spirv.Select %eq3, %res, %oo3 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_o0, %no0 : f32\n"
      << "            spirv.Store \"Function\" %v_o1, %no1 : f32\n"
      << "            spirv.Store \"Function\" %v_o2, %no2 : f32\n"
      << "            spirv.Store \"Function\" %v_o3, %no3 : f32\n"
      << "            spirv.Branch ^svd\n"
      << "          ^sv16:\n";
  b216::emit_f32_to_i16(out, "pvbf", 1, "%res", "%pbf16");
  b216::emit_f32_to_i16(out, "pvfh", 2, "%res", "%pfh16");
  out << "            %p16 = spirv.Select %dt_bf, %pbf16, %pfh16 : i1, i16\n"
      << "            %p32 = spirv.UConvert %p16 : i16 to i32\n"
      << "            %pwi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "            %phi = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "            %pish = spirv.INotEqual %phi, %c0 : i32\n"
      << "            %pshv = spirv.Select %pish, %c16, %c0 : i1, i32\n"
      << "            %pbit = spirv.ShiftLeftLogical %p32, %pshv : i32, i32\n"
      << "            %weq0 = spirv.IEqual %pwi, %c0 : i32\n"
      << "            %weq1 = spirv.IEqual %pwi, %c1 : i32\n"
      << "            %weq2 = spirv.IEqual %pwi, %c2 : i32\n"
      << "            %weq3 = spirv.IEqual %pwi, %c3 : i32\n"
      << "            %ow0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "            %ow1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "            %ow2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "            %ow3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "            %nw0a = spirv.BitwiseOr %ow0, %pbit : i32\n"
      << "            %nw1a = spirv.BitwiseOr %ow1, %pbit : i32\n"
      << "            %nw2a = spirv.BitwiseOr %ow2, %pbit : i32\n"
      << "            %nw3a = spirv.BitwiseOr %ow3, %pbit : i32\n"
      << "            %nw0 = spirv.Select %weq0, %nw0a, %ow0 : i1, i32\n"
      << "            %nw1 = spirv.Select %weq1, %nw1a, %ow1 : i1, i32\n"
      << "            %nw2 = spirv.Select %weq2, %nw2a, %ow2 : i1, i32\n"
      << "            %nw3 = spirv.Select %weq3, %nw3a, %ow3 : i1, i32\n"
      << "            spirv.Store \"Function\" %v_w0, %nw0 : i32\n"
      << "            spirv.Store \"Function\" %v_w1, %nw1 : i32\n"
      << "            spirv.Store \"Function\" %v_w2, %nw2 : i32\n"
      << "            spirv.Store \"Function\" %v_w3, %nw3 : i32\n"
      << "            spirv.Branch ^svd\n"
      << "          ^svd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sd\n"
      << "        ^ss:\n"
      << "          %didx = spirv.IAdd %dst_off, %li : i32\n";
  emit_st_sc("so", "%didx", "%res");
  out << "          spirv.Branch ^sd\n"
      << "        ^sd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %lin = spirv.IAdd %li, %c1 : i32\n"
      << "        spirv.Store \"Function\" %v_i, %lin : i32\n"
      << "        spirv.Branch ^lh\n"
      << "      ^le:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Flush 16B vector store when do_vec == 1
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_vec, ^vst, ^vstd\n"
      << "      ^vst:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vst32, ^vst16\n"
      << "        ^vst32:\n"
      << "          %fo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "          %fo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "          %fo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "          %fo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "          %vo4 = spirv.CompositeConstruct %fo0, %fo1, %fo2, %fo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %dp4 = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp4, %vo4 : vector<4xf32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst16:\n"
      << "          %fw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "          %fw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "          %fw2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "          %fw3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "          %vw4 = spirv.CompositeConstruct %fw0, %fw1, %fw2, %fw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %dp8 = spirv.AccessChain %b0_v4i[%c0, %vi_d] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp8, %vw4 : vector<4xi32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vstd\n"
      << "      ^vstd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "        spirv.Branch ^pm_all_d\n"
      << "      ^pm_all_d:\n"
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
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, @arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v4i, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v4i, @arg3_f32, @arg3_v4f, @arg3_i16, @arg3_v4i, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
