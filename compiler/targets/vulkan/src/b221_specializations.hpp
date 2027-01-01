// Batch 221 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// 6 NEW COMPACT ZERO-SPILL SPLIT / LDS / COOPMAT KERNELS FOR BATCH 222 W3 (`243 -> 249` SPIR-V!):
// ALL 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// 100% PushConstant (`core=139/139`, `corpus=20/20 = 100%`), Wave32+Wave64 portable
// (CoopMat `#244/#245` target RDNA3 Wave32 `16x16x16` WMMA)!
// =============================================================================
//   #244: `metaflux_general_conv2d_3x3_wgrad_f16_coopmat` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B)
//         Direct Implicit-GEMM 3x3 Conv2d WGRAD (`dw`), FP16/BF16 RNE, 64x64x32 double-buffered WMMA,
//         22,784 B LDS (<= 32 KiB), K-contiguous loads for BOTH `dy` and `x`, optional `WorkgroupId.z`
//         0-atomic split-K (`arg15 = k_splits`). Completes the full 3x3 CoopMat Conv2d triad!
//   #245: `metaflux_general_conv2d_1x1_f16_coopmat` (4 SSBO [arg0 W, arg1..3 R] + 12 PC = 48 B)
//         Direct Implicit-GEMM 1x1 Conv2d FWD + DGRAD + WGRAD (FP16/BF16 RNE, 64x64x32 double-buffered
//         WMMA, 22,784 B LDS, arbitrary sH/sW/pH/pW, bias + ReLU/SiLU on FWD, split-K on WGRAD,
//         zero im2col/col2im buffers!).
//   #246: `metaflux_general_bwd_trig_erf_v2` (4 SSBO [arg0 W, arg1..3 R] + 6 PC = 24 B)
//         Pure-FP32 16B v4f/v4i + straight-line vec4 fast paths (`erf`, `atan`, `log10`) retiring
//         16 unretired F64 trig/hyperbolic/erf/shrink ops from `general-bwd-elem-{f32,f16,bf16}`.
//   #247: `metaflux_general_bwd_bessel_gamma_v2` (4 SSBO [arg0 W, arg1..3 R] + 6 PC = 24 B)
//         Pure-FP32 16B v4f/v4i retiring 12 heavy F64 special functions (`lgamma`, `digamma`,
//         `i0/i0e/i1/i1e`, `j0/j1/sph_j0`, `ndtri`, `log_ndtr`, `k0`) from `general-bwd-elem`.
//   #248: `metaflux_general_layernorm_fwd_stats_v2_d4096` (6 SSBO [arg0..2 W, arg3..5 R] + 5 PC = 20 B)
//         Unified LayerNorm + RMSNorm FWD + saved `(mean, rstd)` for `1 <= cols <= 4096`
//         (Llama-3 8B 4096, Qwen-2.5 7B 3584, GPT-2 XL 1600), single DRAM read via LDS/reg cache!
//   #249: `metaflux_general_norm_bwd_v2_d4096` (6 SSBO [arg0 W, arg1..5 R] + 5 PC = 20 B)
//         Paired LayerNorm + RMSNorm BWD (`dx`, `stats_only`, `has_saved_stats=1` consuming `#248`)
//         for `1 <= cols <= 4096`, single DRAM read, 0 spills, 0 F64/I64, 0 atomics!

namespace b221 {

// Helper: 4-warp (128-thread) workgroup Chan/Welford parallel reduction via tiny @shRed[16 x f32].
// First reduces inside each 32-lane sub-row, then lane 0 of each warp writes to @shRed and
// broadcasts back after 1 WG barrier. Wave32 & Wave64 portable!
// Requires %c0, %c1, %c2, %c3, %c4, %c8, %c12, %c16, %z_f, %one_f, %warp, %lane.
inline void emit_wg128_chan_reduce(std::ostringstream& out, const std::string& t,
                                   const char* wg_red_ty, const std::string& sh_red,
                                   const std::string& in_n, const std::string& in_m,
                                   const std::string& in_v, const std::string& out_n,
                                   const std::string& out_m, const std::string& out_v) {
  const char* const pWgF = "!spirv.ptr<f32, Workgroup>";
  b220::emit_subrow32_chan_reduce(out, t + "_w", in_n, in_m, in_v, "%wn_" + t, "%wm_" + t,
                                  "%wv_" + t);
  out << "      %rl0_" << t << " = spirv.IEqual %lane, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %rl0_" << t << ", ^rws_" << t << ", ^rwd_" << t << "\n"
      << "      ^rws_" << t << ":\n"
      << "        %rw1_" << t << " = spirv.IAdd %warp, %c4 : i32\n"
      << "        %rw2_" << t << " = spirv.IAdd %warp, %c8 : i32\n"
      << "        %rp0_" << t << " = spirv.AccessChain " << sh_red << "[%warp] : " << wg_red_ty
      << ", i32 -> " << pWgF << "\n"
      << "        %rp1_" << t << " = spirv.AccessChain " << sh_red << "[%rw1_" << t
      << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
      << "        %rp2_" << t << " = spirv.AccessChain " << sh_red << "[%rw2_" << t
      << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
      << "        spirv.Store \"Workgroup\" %rp0_" << t << ", %wn_" << t << " : f32\n"
      << "        spirv.Store \"Workgroup\" %rp1_" << t << ", %wm_" << t << " : f32\n"
      << "        spirv.Store \"Workgroup\" %rp2_" << t << ", %wv_" << t << " : f32\n"
      << "        spirv.Branch ^rwd_" << t << "\n"
      << "      ^rwd_" << t << ":\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    const std::string ws = t + "_r" + std::to_string(w);
    out << "      %np_" << ws << " = spirv.AccessChain " << sh_red << "[%c" << w
        << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
        << "      %mp_" << ws << " = spirv.AccessChain " << sh_red << "[%c" << (4 + w)
        << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
        << "      %vp_" << ws << " = spirv.AccessChain " << sh_red << "[%c" << (8 + w)
        << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
        << "      %nv_" << ws << " = spirv.Load \"Workgroup\" %np_" << ws << " : f32\n"
        << "      %mv_" << ws << " = spirv.Load \"Workgroup\" %mp_" << ws << " : f32\n"
        << "      %vv_" << ws << " = spirv.Load \"Workgroup\" %vp_" << ws << " : f32\n";
  }
  auto merge2 = [&](const std::string& mt, const std::string& n0, const std::string& m0,
                    const std::string& v0, const std::string& n1, const std::string& m1,
                    const std::string& v1, const std::string& on, const std::string& om,
                    const std::string& ov) {
    out << "      " << on << " = spirv.FAdd " << n0 << ", " << n1 << " : f32\n"
        << "      %cnz_" << mt << " = spirv.FOrdGreaterThan " << on << ", %z_f : f32\n"
        << "      %cds_" << mt << " = spirv.FSub " << m1 << ", " << m0 << " : f32\n"
        << "      %csn_" << mt << " = spirv.Select %cnz_" << mt << ", " << on
        << ", %one_f : i1, f32\n"
        << "      %cin_" << mt << " = spirv.FDiv " << n1 << ", %csn_" << mt << " : f32\n"
        << "      %cd1_" << mt << " = spirv.FMul %cds_" << mt << ", %cin_" << mt << " : f32\n"
        << "      " << om << " = spirv.FAdd " << m0 << ", %cd1_" << mt << " : f32\n"
        << "      %cms_" << mt << " = spirv.FAdd " << v0 << ", " << v1 << " : f32\n"
        << "      %cnd_" << mt << " = spirv.FMul " << n0 << ", %cd1_" << mt << " : f32\n"
        << "      %cdd_" << mt << " = spirv.GL.Fma %cnd_" << mt << ", %cds_" << mt << ", %cms_"
        << mt << " : f32\n"
        << "      " << ov << " = spirv.Select %cnz_" << mt << ", %cdd_" << mt << ", %z_f : i1, f32\n";
  };
  merge2(t + "_m01", "%nv_" + t + "_r0", "%mv_" + t + "_r0", "%vv_" + t + "_r0",
         "%nv_" + t + "_r1", "%mv_" + t + "_r1", "%vv_" + t + "_r1",
         "%mn01_" + t, "%mm01_" + t, "%mv01_" + t);
  merge2(t + "_m23", "%nv_" + t + "_r2", "%mv_" + t + "_r2", "%vv_" + t + "_r2",
         "%nv_" + t + "_r3", "%mv_" + t + "_r3", "%vv_" + t + "_r3",
         "%mn23_" + t, "%mm23_" + t, "%mv23_" + t);
  merge2(t + "_mall", "%mn01_" + t, "%mm01_" + t, "%mv01_" + t,
         "%mn23_" + t, "%mm23_" + t, "%mv23_" + t, out_n, out_m, out_v);
}

// Helper: 4-warp (128-thread) workgroup f32 sum reduction via @shRed[12..15].
// Wave32 & Wave64 portable! Requires %c0..%c3, %c12, %warp, %lane.
inline void emit_wg128_sum(std::ostringstream& out, const std::string& t,
                           const char* wg_red_ty, const std::string& sh_red,
                           const std::string& in_v, const std::string& out_v,
                           int slot_base = 12) {
  const char* const pWgF = "!spirv.ptr<f32, Workgroup>";
  b220::emit_subrow32_sum(out, t + "_w", in_v, "%ws_" + t);
  out << "      %sl0_" << t << " = spirv.IEqual %lane, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sl0_" << t << ", ^sws_" << t << ", ^swd_" << t << "\n"
      << "      ^sws_" << t << ":\n"
      << "        %sb_" << t << " = spirv.Constant " << slot_base << " : i32\n"
      << "        %si_" << t << " = spirv.IAdd %warp, %sb_" << t << " : i32\n"
      << "        %sp_" << t << " = spirv.AccessChain " << sh_red << "[%si_" << t
      << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
      << "        spirv.Store \"Workgroup\" %sp_" << t << ", %ws_" << t << " : f32\n"
      << "        spirv.Branch ^swd_" << t << "\n"
      << "      ^swd_" << t << ":\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "      %sc_" << t << w << " = spirv.Constant " << (slot_base + w) << " : i32\n"
        << "      %srp_" << t << w << " = spirv.AccessChain " << sh_red << "[%sc_" << t << w
        << "] : " << wg_red_ty << ", i32 -> " << pWgF << "\n"
        << "      %srv_" << t << w << " = spirv.Load \"Workgroup\" %srp_" << t << w << " : f32\n";
  }
  out << "      %sa01_" << t << " = spirv.FAdd %srv_" << t << "0, %srv_" << t << "1 : f32\n"
      << "      %sa23_" << t << " = spirv.FAdd %srv_" << t << "2, %srv_" << t << "3 : f32\n"
      << "      " << out_v << " = spirv.FAdd %sa01_" << t << ", %sa23_" << t << " : f32\n";
}

// Helper: pure-FP32 exact atan(x) via range reduction (|x|>1 -> pi/2-atan(1/x), |x|>tan(pi/8) -> pi/4+atan((x-1)/(x+1)))
// and degree-7 odd minimax polynomial (< 2 ULP over all f32!).
inline void emit_atan_f32(std::ostringstream& out, const std::string& t,
                          const std::string& x_ssa, const std::string& out_ssa) {
  out << "      %at_c_pi2_" << t << " = spirv.Constant 1.57079637e+00 : f32\n"
      << "      %at_c_pi4_" << t << " = spirv.Constant 7.85398185e-01 : f32\n"
      << "      %at_c_t1_" << t << " = spirv.Constant 2.41421354e+00 : f32\n"
      << "      %at_c_t2_" << t << " = spirv.Constant 4.14213568e-01 : f32\n"
      << "      %at_k7_" << t << " = spirv.Constant -1.42857149e-01 : f32\n"
      << "      %at_k5_" << t << " = spirv.Constant 1.99999943e-01 : f32\n"
      << "      %at_k3_" << t << " = spirv.Constant -3.33333313e-01 : f32\n"
      << "      %at_k9_" << t << " = spirv.Constant 1.11111112e-01 : f32\n"
      << "      %at_k11_" << t << " = spirv.Constant -9.09090936e-02 : f32\n"
      << "      %at_k13_" << t << " = spirv.Constant 7.69230798e-02 : f32\n"
      << "      %at_neg_" << t << " = spirv.FOrdLessThan " << x_ssa << ", %z_f : f32\n"
      << "      %at_ax_" << t << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
      << "      %at_g1_" << t << " = spirv.FOrdGreaterThan %at_ax_" << t << ", %at_c_t1_" << t << " : f32\n"
      << "      %at_g2_" << t << " = spirv.FOrdGreaterThan %at_ax_" << t << ", %at_c_t2_" << t << " : f32\n"
      << "      %at_inv_" << t << " = spirv.FDiv %one_f, %at_ax_" << t << " : f32\n"
      << "      %at_xm1_" << t << " = spirv.FSub %at_ax_" << t << ", %one_f : f32\n"
      << "      %at_xp1_" << t << " = spirv.FAdd %at_ax_" << t << ", %one_f : f32\n"
      << "      %at_mid_" << t << " = spirv.FDiv %at_xm1_" << t << ", %at_xp1_" << t << " : f32\n"
      << "      %at_r0_" << t << " = spirv.Select %at_g2_" << t << ", %at_mid_" << t << ", %at_ax_" << t << " : i1, f32\n"
      << "      %at_r_" << t << " = spirv.Select %at_g1_" << t << ", %at_inv_" << t << ", %at_r0_" << t << " : i1, f32\n"
      << "      %at_r2_" << t << " = spirv.FMul %at_r_" << t << ", %at_r_" << t << " : f32\n"
      << "      %at_p0_" << t << " = spirv.GL.Fma %at_r2_" << t << ", %at_k13_" << t << ", %at_k11_" << t << " : f32\n"
      << "      %at_p1_" << t << " = spirv.GL.Fma %at_r2_" << t << ", %at_p0_" << t << ", %at_k9_" << t << " : f32\n"
      << "      %at_p2_" << t << " = spirv.GL.Fma %at_r2_" << t << ", %at_p1_" << t << ", %at_k7_" << t << " : f32\n"
      << "      %at_p3_" << t << " = spirv.GL.Fma %at_r2_" << t << ", %at_p2_" << t << ", %at_k5_" << t << " : f32\n"
      << "      %at_p4_" << t << " = spirv.GL.Fma %at_r2_" << t << ", %at_p3_" << t << ", %at_k3_" << t << " : f32\n"
      << "      %at_p5_" << t << " = spirv.FMul %at_r_" << t << ", %at_r2_" << t << " : f32\n"
      << "      %at_poly_" << t << " = spirv.GL.Fma %at_p5_" << t << ", %at_p4_" << t << ", %at_r_" << t << " : f32\n"
      << "      %at_b1_" << t << " = spirv.FSub %at_c_pi2_" << t << ", %at_poly_" << t << " : f32\n"
      << "      %at_b2_" << t << " = spirv.FAdd %at_c_pi4_" << t << ", %at_poly_" << t << " : f32\n"
      << "      %at_v0_" << t << " = spirv.Select %at_g2_" << t << ", %at_b2_" << t << ", %at_poly_" << t << " : i1, f32\n"
      << "      %at_v1_" << t << " = spirv.Select %at_g1_" << t << ", %at_b1_" << t << ", %at_v0_" << t << " : i1, f32\n"
      << "      %at_nv_" << t << " = spirv.FNegate %at_v1_" << t << " : f32\n"
      << "      %at_sn_" << t << " = spirv.Select %at_neg_" << t << ", %at_nv_" << t << ", %at_v1_" << t << " : i1, f32\n"
      << "      %at_nan_" << t << " = spirv.FUnordNotEqual " << x_ssa << ", " << x_ssa << " : f32\n"
      << "      " << out_ssa << " = spirv.Select %at_nan_" << t << ", " << x_ssa << ", %at_sn_" << t << " : i1, f32\n";
}

// Helper: pure-FP32 erf(x) via A&S 7.1.26 (< 1.5e-7 absolute error, 0 F64!).
// Requires %z_f, %one_f, %nlog2e_f.
inline void emit_erf_f32(std::ostringstream& out, const std::string& t,
                         const std::string& x_ssa, const std::string& out_ssa) {
  out << "      %er_p_" << t << " = spirv.Constant 3.27591109e-01 : f32\n"
      << "      %er_a1_" << t << " = spirv.Constant 2.54829592e-01 : f32\n"
      << "      %er_a2_" << t << " = spirv.Constant -2.84496725e-01 : f32\n"
      << "      %er_a3_" << t << " = spirv.Constant 1.42141378e+00 : f32\n"
      << "      %er_a4_" << t << " = spirv.Constant -1.45315194e+00 : f32\n"
      << "      %er_a5_" << t << " = spirv.Constant 1.06140542e+00 : f32\n"
      << "      %er_neg_" << t << " = spirv.FOrdLessThan " << x_ssa << ", %z_f : f32\n"
      << "      %er_ax_" << t << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
      << "      %er_d_" << t << " = spirv.GL.Fma %er_p_" << t << ", %er_ax_" << t << ", %one_f : f32\n"
      << "      %er_u_" << t << " = spirv.FDiv %one_f, %er_d_" << t << " : f32\n"
      << "      %er_s4_" << t << " = spirv.GL.Fma %er_a5_" << t << ", %er_u_" << t << ", %er_a4_" << t << " : f32\n"
      << "      %er_s3_" << t << " = spirv.GL.Fma %er_s4_" << t << ", %er_u_" << t << ", %er_a3_" << t << " : f32\n"
      << "      %er_s2_" << t << " = spirv.GL.Fma %er_s3_" << t << ", %er_u_" << t << ", %er_a2_" << t << " : f32\n"
      << "      %er_s1_" << t << " = spirv.GL.Fma %er_s2_" << t << ", %er_u_" << t << ", %er_a1_" << t << " : f32\n"
      << "      %er_pl_" << t << " = spirv.FMul %er_s1_" << t << ", %er_u_" << t << " : f32\n"
      << "      %er_x2_" << t << " = spirv.FMul %er_ax_" << t << ", %er_ax_" << t << " : f32\n"
      << "      %er_w_" << t << " = spirv.FMul %er_x2_" << t << ", %nlog2e_f : f32\n"
      << "      %er_ex_" << t << " = spirv.GL.Exp2 %er_w_" << t << " : f32\n"
      << "      %er_rm_" << t << " = spirv.FMul %er_pl_" << t << ", %er_ex_" << t << " : f32\n"
      << "      %er_ps_" << t << " = spirv.FSub %one_f, %er_rm_" << t << " : f32\n"
      << "      %er_ns_" << t << " = spirv.FNegate %er_ps_" << t << " : f32\n"
      << "      %er_ov_" << t << " = spirv.Select %er_neg_" << t << ", %er_ns_" << t << ", %er_ps_" << t << " : i1, f32\n"
      << "      %er_nan_" << t << " = spirv.FUnordNotEqual " << x_ssa << ", " << x_ssa << " : f32\n"
      << "      " << out_ssa << " = spirv.Select %er_nan_" << t << ", " << x_ssa << ", %er_ov_" << t << " : i1, f32\n";
}

// Helper: pure-FP32 log(1+x) Kahan (< 1 ULP).
inline void emit_log1p_f32_simple(std::ostringstream& out, const std::string& t,
                                  const std::string& a_ssa, const std::string& out_ssa) {
  out << "      %l1_k3_" << t << " = spirv.Constant 3.33333343e-01 : f32\n"
      << "      %l1_k4_" << t << " = spirv.Constant -2.50000000e-01 : f32\n"
      << "      %l1_mh_" << t << " = spirv.Constant -5.00000000e-01 : f32\n"
      << "      %l1_th_" << t << " = spirv.Constant 1.00000000e-03 : f32\n"
      << "      %l1_bg_" << t << " = spirv.Constant 1.00000000e+30 : f32\n"
      << "      %l1_ab_" << t << " = spirv.GL.FAbs " << a_ssa << " : f32\n"
      << "      %l1_sm_" << t << " = spirv.FOrdLessThan %l1_ab_" << t << ", %l1_th_" << t << " : f32\n"
      << "      %l1_p0_" << t << " = spirv.GL.Fma " << a_ssa << ", %l1_k4_" << t << ", %l1_k3_" << t << " : f32\n"
      << "      %l1_p1_" << t << " = spirv.GL.Fma " << a_ssa << ", %l1_p0_" << t << ", %l1_mh_" << t << " : f32\n"
      << "      %l1_p2_" << t << " = spirv.GL.Fma " << a_ssa << ", %l1_p1_" << t << ", %one_f : f32\n"
      << "      %l1_ty_" << t << " = spirv.FMul " << a_ssa << ", %l1_p2_" << t << " : f32\n"
      << "      %l1_u_" << t << " = spirv.FAdd %one_f, " << a_ssa << " : f32\n"
      << "      %l1_lu_" << t << " = spirv.GL.Log %l1_u_" << t << " : f32\n"
      << "      %l1_um_" << t << " = spirv.FSub %l1_u_" << t << ", %one_f : f32\n"
      << "      %l1_isb_" << t << " = spirv.FOrdGreaterThan " << a_ssa << ", %l1_bg_" << t << " : f32\n"
      << "      %l1_l0_" << t << " = spirv.FOrdLessThanEqual %l1_u_" << t << ", %z_f : f32\n"
      << "      %l1_rw_" << t << " = spirv.LogicalOr %l1_isb_" << t << ", %l1_l0_" << t << " : i1\n"
      << "      %l1_ds_" << t << " = spirv.Select %l1_rw_" << t << ", %one_f, %l1_um_" << t << " : i1, f32\n"
      << "      %l1_cr_" << t << " = spirv.FDiv " << a_ssa << ", %l1_ds_" << t << " : f32\n"
      << "      %l1_kh_" << t << " = spirv.FMul %l1_lu_" << t << ", %l1_cr_" << t << " : f32\n"
      << "      %l1_gn_" << t << " = spirv.Select %l1_rw_" << t << ", %l1_lu_" << t << ", %l1_kh_" << t << " : i1, f32\n"
      << "      " << out_ssa << " = spirv.Select %l1_sm_" << t << ", %l1_ty_" << t << ", %l1_gn_" << t << " : i1, f32\n";
}

// Helper: pure-FP32 erfc(x) via A&S 7.1.26 / Chebyshev (exp(-x^2) * P(t), < 1.5e-7!).
inline void emit_erfc_f32(std::ostringstream& out, const std::string& t,
                          const std::string& x_ssa, const std::string& out_ssa) {
  out << "      %ec_p_" << t << " = spirv.Constant 3.27591109e-01 : f32\n"
      << "      %ec_a1_" << t << " = spirv.Constant 2.54829592e-01 : f32\n"
      << "      %ec_a2_" << t << " = spirv.Constant -2.84496725e-01 : f32\n"
      << "      %ec_a3_" << t << " = spirv.Constant 1.42141378e+00 : f32\n"
      << "      %ec_a4_" << t << " = spirv.Constant -1.45315194e+00 : f32\n"
      << "      %ec_a5_" << t << " = spirv.Constant 1.06140542e+00 : f32\n"
      << "      %ec_neg_" << t << " = spirv.FOrdLessThan " << x_ssa << ", %z_f : f32\n"
      << "      %ec_ax_" << t << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
      << "      %ec_d_" << t << " = spirv.GL.Fma %ec_p_" << t << ", %ec_ax_" << t << ", %one_f : f32\n"
      << "      %ec_u_" << t << " = spirv.FDiv %one_f, %ec_d_" << t << " : f32\n"
      << "      %ec_s4_" << t << " = spirv.GL.Fma %ec_a5_" << t << ", %ec_u_" << t << ", %ec_a4_" << t << " : f32\n"
      << "      %ec_s3_" << t << " = spirv.GL.Fma %ec_s4_" << t << ", %ec_u_" << t << ", %ec_a3_" << t << " : f32\n"
      << "      %ec_s2_" << t << " = spirv.GL.Fma %ec_s3_" << t << ", %ec_u_" << t << ", %ec_a2_" << t << " : f32\n"
      << "      %ec_s1_" << t << " = spirv.GL.Fma %ec_s2_" << t << ", %ec_u_" << t << ", %ec_a1_" << t << " : f32\n"
      << "      %ec_pl_" << t << " = spirv.FMul %ec_s1_" << t << ", %ec_u_" << t << " : f32\n"
      << "      %ec_x2_" << t << " = spirv.FMul %ec_ax_" << t << ", %ec_ax_" << t << " : f32\n"
      << "      %ec_w_" << t << " = spirv.FMul %ec_x2_" << t << ", %nlog2e_f : f32\n"
      << "      %ec_ex_" << t << " = spirv.GL.Exp2 %ec_w_" << t << " : f32\n"
      << "      %ec_pos_" << t << " = spirv.FMul %ec_pl_" << t << ", %ec_ex_" << t << " : f32\n"
      << "      %ec_two_" << t << " = spirv.Constant 2.00000000e+00 : f32\n"
      << "      %ec_nv_" << t << " = spirv.FSub %ec_two_" << t << ", %ec_pos_" << t << " : f32\n"
      << "      " << out_ssa << " = spirv.Select %ec_neg_" << t << ", %ec_nv_" << t << ", %ec_pos_" << t << " : i1, f32\n";
}

// Helper: shared CoopMat 2x2x2 WMMA body (reads A RowMajor stride 9, B ColumnMajor stride 9).
inline void emit_wmma_2x2x2_s9(std::ostringstream& out, const std::string& pfx,
                               const std::string& cur_off_s) {
  const char* const cmA = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixA>";
  const char* const cmB = "!spirv.coopmatrix<16x16xf16, Subgroup, MatrixB>";
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const wgAB = "!spirv.ptr<!spirv.array<1152 x vector<2xi32>>, Workgroup>";
  const char* const pWgV2 = "!spirv.ptr<vector<2xi32>, Workgroup>";
  out << "        %" << pfx << "wa0 = spirv.IAdd " << cur_off_s << ", %sgr_9 : i32\n"
      << "        %" << pfx << "wa1 = spirv.IAdd " << cur_off_s << ", %sgr1_9 : i32\n"
      << "        %" << pfx << "wb0 = spirv.IAdd " << cur_off_s << ", %sgc_9 : i32\n"
      << "        %" << pfx << "wb1 = spirv.IAdd " << cur_off_s << ", %sgc1_9 : i32\n"
      << "        %" << pfx << "lc00 = spirv.Load \"Function\" %v_c00 : " << cmC << "\n"
      << "        %" << pfx << "lc01 = spirv.Load \"Function\" %v_c01 : " << cmC << "\n"
      << "        %" << pfx << "lc10 = spirv.Load \"Function\" %v_c10 : " << cmC << "\n"
      << "        %" << pfx << "lc11 = spirv.Load \"Function\" %v_c11 : " << cmC << "\n";
  for (int ks = 0; ks < 2; ++ks) {
    const std::string kt = pfx + "k" + std::to_string(ks);
    auto pr = [&](int r, int c) {
      return (ks == 0) ? ("%" + pfx + "lc" + std::to_string(r) + std::to_string(c))
                       : ("%" + pfx + "mk0_" + std::to_string(r) + std::to_string(c));
    };
    if (ks == 0) {
      out << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%" << pfx << "wa0] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%" << pfx << "wa1] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%" << pfx << "wb0] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%" << pfx << "wb1] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n";
    } else {
      out << "        %ka0_" << kt << " = spirv.IAdd %" << pfx << "wa0, %c4 : i32\n"
          << "        %ka1_" << kt << " = spirv.IAdd %" << pfx << "wa1, %c4 : i32\n"
          << "        %kb0_" << kt << " = spirv.IAdd %" << pfx << "wb0, %c4 : i32\n"
          << "        %kb1_" << kt << " = spirv.IAdd %" << pfx << "wb1, %c4 : i32\n"
          << "        %pa0_" << kt << " = spirv.AccessChain %shA_base[%ka0_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pa1_" << kt << " = spirv.AccessChain %shA_base[%ka1_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb0_" << kt << " = spirv.AccessChain %shB_base[%kb0_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "        %pb1_" << kt << " = spirv.AccessChain %shB_base[%kb1_" << kt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n";
    }
    out << "        %a0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa0_" << kt
        << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
        << "        %a1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pa1_" << kt
        << ", %c9, <RowMajor> : " << pWgV2 << ", i32 -> " << cmA << "\n"
        << "        %b0_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb0_" << kt
        << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
        << "        %b1_" << kt << " = spirv.KHR.CooperativeMatrixLoad %pb1_" << kt
        << ", %c9, <ColumnMajor> : " << pWgV2 << ", i32 -> " << cmB << "\n"
        << "        %" << pfx << "mk" << ks << "_00 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt
        << ", %b0_" << kt << ", " << pr(0, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %" << pfx << "mk" << ks << "_01 = spirv.KHR.CooperativeMatrixMulAdd %a0_" << kt
        << ", %b1_" << kt << ", " << pr(0, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %" << pfx << "mk" << ks << "_10 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt
        << ", %b0_" << kt << ", " << pr(1, 0) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n"
        << "        %" << pfx << "mk" << ks << "_11 = spirv.KHR.CooperativeMatrixMulAdd %a1_" << kt
        << ", %b1_" << kt << ", " << pr(1, 1) << " : " << cmA << ", " << cmB << " -> " << cmC << "\n";
  }
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "        spirv.Store \"Function\" %v_c" << r << c << ", %" << pfx << "mk1_" << r << c
          << " : " << cmC << "\n";
    }
  }
}

}  // namespace b221

// =============================================================================
// #244: `metaflux_general_conv2d_3x3_wgrad_f16_coopmat`
//   ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        LocalSize = (128, 1, 1), LDS = 22,784 B (<= 32 KiB), 0 spills/atomics/F64/I64.
//   SSBOs:
//     arg0(W) = dw[k_splits, Co, Ci, 3, 3] (row-major [Co, Ci*9] per slice)
//     arg1(R) = dy[N, Co, oH, oW]
//     arg2(R) = x[N, Ci, H, W]
//     arg3(R) = dummy
//   PushConstants (arg4..arg15):
//     arg4=N, arg5=Ci, arg6=Co, arg7=(H<<16)|W, arg8=(oH<<16)|oW,
//     arg9=(pH<<16)|pW, arg10=(sH<<16)|sW, arg11=(dH<<16)|dW,
//     arg12=flags (bit0=is_bf16), arg13=alpha_bits (f32), arg14=beta_bits (f32),
//     arg15=k_splits (0 or 1 -> single launch into dw[Co, Ci, 3, 3]; >1 -> WorkgroupId.z split-K).
//   Launch Grid:
//     grid = (ceil(Ci * 9 / 64), ceil(Co / 64), max(k_splits, 1)), LocalSize = (128, 1, 1).
// =============================================================================
std::string build_b221_conv2d_3x3_wgrad_coopmat_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const wgAB = "!spirv.ptr<!spirv.array<1152 x vector<2xi32>>, Workgroup>";
  const char* const wgEpi = "!spirv.ptr<!spirv.array<1088 x f32>, Workgroup>";
  const char* const pWgV2 = "!spirv.ptr<vector<2xi32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shB : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shEpi : " << wgEpi << "\n";
  for (int i = 0; i < 4; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n";
  }
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "    %v_c" << r << c << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
    }
  }
  out << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_f = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int ri = 0; ri < 4; ++ri) {
    out << "    %v_pa" << ri << " = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_pb" << ri << " = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_bci" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bkh" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bkw" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_bok" << ri << " = spirv.Variable : !spirv.ptr<i1, Function>\n";
  }
  for (int e = 0; e < 4; ++e) {
    out << "    %v_kn" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_kh" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_kw" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_kok" << e << " = spirv.Variable : !spirv.ptr<i1, Function>\n"
        << "    %v_ke" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n";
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
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c17 = spirv.Constant 17 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c48 = spirv.Constant 48 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c144 = spirv.Constant 144 : i32\n"
      << "    %c272 = spirv.Constant 272 : i32\n"
      << "    %c288 = spirv.Constant 288 : i32\n"
      << "    %c576 = spirv.Constant 576 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_abs31 = spirv.Constant 2147483647 : i32\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgAB << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgAB << "\n"
      << "    %shE_base = spirv.mlir.addressof @shEpi : " << wgEpi << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wgz = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %warp_m = spirv.ShiftRightLogical %warp, %c1 : i32, i32\n"
      << "    %warp_n = spirv.BitwiseAnd %warp, %c1 : i32\n"
      << "    %tile_n0 = spirv.ShiftLeftLogical %wgx, %c6 : i32, i32\n"
      << "    %tile_m0 = spirv.ShiftLeftLogical %wgy, %c6 : i32, i32\n";
  for (int i = 0; i < 4; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n";
  }
  const char* const pnames[12] = {"N", "Ci", "Co", "HW", "oHoW", "pHpW", "sHsW", "dHdW",
                                  "flags", "alpha_b", "beta_b", "kspl_raw"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %H = spirv.ShiftRightLogical %HW, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %HW, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %oHoW, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %oHoW, %c_ffff : i32\n"
      << "    %pH = spirv.ShiftRightLogical %pHpW, %c16 : i32, i32\n"
      << "    %pW = spirv.BitwiseAnd %pHpW, %c_ffff : i32\n"
      << "    %sH = spirv.ShiftRightLogical %sHsW, %c16 : i32, i32\n"
      << "    %sW = spirv.BitwiseAnd %sHsW, %c_ffff : i32\n"
      << "    %dH = spirv.ShiftRightLogical %dHdW, %c16 : i32, i32\n"
      << "    %dW = spirv.BitwiseAnd %dHdW, %c_ffff : i32\n"
      << "    %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_bf16 = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_b : i32 to f32\n"
      << "    %beta = spirv.Bitcast %beta_b : i32 to f32\n"
      << "    %beta_nz = spirv.BitwiseAnd %beta_b, %c_abs31 : i32\n"
      << "    %has_beta = spirv.INotEqual %beta_nz, %c0 : i32\n"
      << "    %in_hw = spirv.IMul %H, %W : i32\n"
      << "    %out_hw = spirv.IMul %oH, %oW : i32\n"
      << "    %x_chw = spirv.IMul %Ci, %in_hw : i32\n"
      << "    %dy_chw = spirv.IMul %Co, %out_hw : i32\n"
      << "    %M_gemm = spirv.IAdd %Co, %c0 : i32\n"
      << "    %N_gemm = spirv.IMul %Ci, %c9 : i32\n"
      << "    %K_tot = spirv.IMul %N, %out_hw : i32\n"
      << "    %kspl = spirv.GL.UMax %kspl_raw, %c1 : i32\n"
      << "    %ks_m1 = spirv.ISub %kspl, %c1 : i32\n"
      << "    %kc0 = spirv.IAdd %K_tot, %ks_m1 : i32\n"
      << "    %kc1 = spirv.UDiv %kc0, %kspl : i32\n"
      << "    %kc2 = spirv.IAdd %kc1, %c31 : i32\n"
      << "    %kc3 = spirv.ShiftRightLogical %kc2, %c5 : i32, i32\n"
      << "    %k_chunk = spirv.ShiftLeftLogical %kc3, %c5 : i32, i32\n"
      << "    %k_lo = spirv.IMul %wgz, %k_chunk : i32\n"
      << "    %k_hi0 = spirv.IAdd %k_lo, %k_chunk : i32\n"
      << "    %k_hi = spirv.GL.UMin %k_hi0, %K_tot : i32\n"
      << "    %dw_slice_sz = spirv.IMul %M_gemm, %N_gemm : i32\n"
      << "    %dw_base = spirv.IMul %wgz, %dw_slice_sz : i32\n"
      << "    %m_in = spirv.ULessThan %tile_m0, %M_gemm : i32\n"
      << "    %n_in = spirv.ULessThan %tile_n0, %N_gemm : i32\n"
      << "    %k_in = spirv.ULessThan %k_lo, %k_hi : i32\n"
      << "    %go0 = spirv.LogicalAnd %m_in, %n_in : i1\n"
      << "    %go_ok = spirv.LogicalAnd %go0, %k_in : i1\n"
      << "    %a_kg = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "    %a_k4 = spirv.ShiftLeftLogical %a_kg, %c2 : i32, i32\n"
      << "    %a_m0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "    %sgr_9 = spirv.IMul %warp_m, %c288 : i32\n"
      << "    %sgr1_9 = spirv.IAdd %sgr_9, %c144 : i32\n"
      << "    %sgc_9 = spirv.IMul %warp_n, %c288 : i32\n"
      << "    %sgc1_9 = spirv.IAdd %sgc_9, %c144 : i32\n"
      << "    %epi_wb = spirv.IMul %warp, %c272 : i32\n"
      << "    %k_len = spirv.ISub %k_hi, %k_lo : i32\n"
      << "    %k_t0 = spirv.IAdd %k_len, %c31 : i32\n"
      << "    %total_steps = spirv.ShiftRightLogical %k_t0, %c5 : i32, i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^main, ^done\n"
      << "    ^main:\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "      spirv.Store \"Function\" %v_c" << r << c << ", %z_cm : " << cmC << "\n";
    }
  }
  // Precompute (ci, kh, kw) for each thread's 4 B-tile rows (ZERO divmod inside K-loop!).
  for (int ri = 0; ri < 4; ++ri) {
    const std::string bt = "bc" + std::to_string(ri);
    out << "      %bn_" << bt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
        << "      %bg_" << bt << " = spirv.IAdd %tile_n0, %bn_" << bt << " : i32\n"
        << "      %bok_" << bt << " = spirv.ULessThan %bg_" << bt << ", %N_gemm : i32\n"
        << "      spirv.Store \"Function\" %v_bok" << ri << ", %bok_" << bt << " : i1\n"
        << "      spirv.Store \"Function\" %v_bci" << ri << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_bkh" << ri << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_bkw" << ri << ", %c0 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %bok_" << bt << ", ^bd_" << bt << ", ^bdd_" << bt << "\n"
        << "      ^bd_" << bt << ":\n";
    b216::emit_divmod_fast(out, bt + "9", "%bg_" + bt, "%c9", "%ci_" + bt, "%tap_" + bt);
    b216::emit_divmod_fast(out, bt + "3", "%tap_" + bt, "%c3", "%kh_" + bt, "%kw_" + bt);
    out << "        spirv.Store \"Function\" %v_bci" << ri << ", %ci_" << bt << " : i32\n"
        << "        spirv.Store \"Function\" %v_bkh" << ri << ", %kh_" << bt << " : i32\n"
        << "        spirv.Store \"Function\" %v_bkw" << ri << ", %kw_" << bt << " : i32\n"
        << "        spirv.Branch ^bdd_" << bt << "\n"
        << "      ^bdd_" << bt << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  auto emit_fetch_wgrad = [&](const std::string& t, const std::string& kbase_s, bool fast_f16) {
    // Decode (n, oh, ow) ONCE for e=0..3 (reused 8x across 4 A rows + 4 B rows!).
    for (int e = 0; e < 4; ++e) {
      const std::string et = t + "_k" + std::to_string(e);
      out << "      %ko_" << et << " = spirv.IAdd " << kbase_s << ", %a_k4 : i32\n"
          << "      %ki_" << et << " = spirv.IAdd %ko_" << et << ", %c" << e << " : i32\n"
          << "      spirv.Store \"Function\" %v_ke" << e << ", %ki_" << et << " : i32\n";
      if (!fast_f16) {
        out << "      %kkok_" << et << " = spirv.ULessThan %ki_" << et << ", %k_hi : i32\n"
            << "      spirv.Store \"Function\" %v_kok" << e << ", %kkok_" << et << " : i1\n"
            << "      spirv.Store \"Function\" %v_kn" << e << ", %c0 : i32\n"
            << "      spirv.Store \"Function\" %v_kh" << e << ", %c0 : i32\n"
            << "      spirv.Store \"Function\" %v_kw" << e << ", %c0 : i32\n"
            << "      spirv.mlir.selection {\n"
            << "        spirv.BranchConditional %kkok_" << et << ", ^kd_" << et << ", ^kdd_" << et
            << "\n"
            << "      ^kd_" << et << ":\n";
        b216::emit_divmod_fast(out, et + "w", "%ki_" + et, "%oW", "%kt_" + et, "%kwv_" + et);
        b216::emit_divmod_fast(out, et + "h", "%kt_" + et, "%oH", "%knv_" + et, "%khv_" + et);
        out << "        spirv.Store \"Function\" %v_kn" << e << ", %knv_" << et << " : i32\n"
            << "        spirv.Store \"Function\" %v_kh" << e << ", %khv_" << et << " : i32\n"
            << "        spirv.Store \"Function\" %v_kw" << e << ", %kwv_" << et << " : i32\n"
            << "        spirv.Branch ^kdd_" << et << "\n"
            << "      ^kdd_" << et << ":\n"
            << "        spirv.mlir.merge\n"
            << "      }\n";
      } else {
        b216::emit_divmod_fast(out, et + "w", "%ki_" + et, "%oW", "%kt_" + et, "%kwv_" + et);
        b216::emit_divmod_fast(out, et + "h", "%kt_" + et, "%oH", "%knv_" + et, "%khv_" + et);
        out << "      spirv.Store \"Function\" %v_kn" << e << ", %knv_" << et << " : i32\n"
            << "      spirv.Store \"Function\" %v_kh" << e << ", %khv_" << et << " : i32\n"
            << "      spirv.Store \"Function\" %v_kw" << e << ", %kwv_" << et << " : i32\n";
      }
    }
    // Load A = dy[n, co, oh, ow] -> %v_pa0..3
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_a" + std::to_string(ri);
      out << "      %am_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %mg_" << rt << " = spirv.IAdd %tile_m0, %am_" << rt << " : i32\n"
          << "      spirv.Store \"Function\" %v_pa" << ri << ", %z_v2i : vector<2xi32>\n";
      if (!fast_f16) {
        out << "      %mok_" << rt << " = spirv.ULessThan %mg_" << rt << ", %M_gemm : i32\n"
            << "      spirv.mlir.selection {\n"
            << "        spirv.BranchConditional %mok_" << rt << ", ^al_" << rt << ", ^ale_" << rt
            << "\n"
            << "      ^al_" << rt << ":\n";
      }
      out << "        %cohw_" << rt << " = spirv.IMul %mg_" << rt << ", %out_hw : i32\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        if (!fast_f16) {
          out << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
              << "        %akok_" << et << " = spirv.Load \"Function\" %v_kok" << e << " : i1\n"
              << "        spirv.mlir.selection {\n"
              << "          spirv.BranchConditional %akok_" << et << ", ^aeg_" << et << ", ^aed_"
              << et << "\n"
              << "        ^aeg_" << et << ":\n";
        }
        out << "          %an_" << et << " = spirv.Load \"Function\" %v_kn" << e << " : i32\n"
            << "          %ah_" << et << " = spirv.Load \"Function\" %v_kh" << e << " : i32\n"
            << "          %aw_" << et << " = spirv.Load \"Function\" %v_kw" << e << " : i32\n"
            << "          %anb_" << et << " = spirv.IMul %an_" << et << ", %dy_chw : i32\n"
            << "          %ahr_" << et << " = spirv.IMul %ah_" << et << ", %oW : i32\n"
            << "          %ai0_" << et << " = spirv.IAdd %anb_" << et << ", %cohw_" << rt
            << " : i32\n"
            << "          %ai1_" << et << " = spirv.IAdd %ai0_" << et << ", %ahr_" << et
            << " : i32\n"
            << "          %ai_" << et << " = spirv.IAdd %ai1_" << et << ", %aw_" << et << " : i32\n"
            << "          %ap_" << et << " = spirv.AccessChain %b1_i16[%c0, %ai_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          %av16_" << et << " = spirv.Load \"StorageBuffer\" %ap_" << et << " : i16\n"
            << "          %av32_" << et << " = spirv.UConvert %av16_" << et << " : i16 to i32\n";
        if (!fast_f16) {
          out << "          spirv.Store \"Function\" %v_tmp_i, %av32_" << et << " : i32\n"
              << "          spirv.Branch ^aed_" << et << "\n"
              << "        ^aed_" << et << ":\n"
              << "          spirv.mlir.merge\n"
              << "        }\n"
              << "        %ae_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
        } else {
          out << "          %ae_" << et << " = spirv.IAdd %av32_" << et << ", %c0 : i32\n";
        }
      }
      if (!fast_f16) {
        b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w0", "%ae_" + rt + "_e0",
                                            "%ae_" + rt + "_e1", "%apw0_" + rt);
        b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w1", "%ae_" + rt + "_e2",
                                            "%ae_" + rt + "_e3", "%apw1_" + rt);
      } else {
        out << "        %ash0_" << rt << " = spirv.ShiftLeftLogical %ae_" << rt
            << "_e1, %c16 : i32, i32\n"
            << "        %apw0_" << rt << " = spirv.BitwiseOr %ae_" << rt << "_e0, %ash0_" << rt
            << " : i32\n"
            << "        %ash1_" << rt << " = spirv.ShiftLeftLogical %ae_" << rt
            << "_e3, %c16 : i32, i32\n"
            << "        %apw1_" << rt << " = spirv.BitwiseOr %ae_" << rt << "_e2, %ash1_" << rt
            << " : i32\n";
      }
      out << "        %apv_" << rt << " = spirv.CompositeConstruct %apw0_" << rt << ", %apw1_" << rt
          << " : (i32, i32) -> vector<2xi32>\n"
          << "        spirv.Store \"Function\" %v_pa" << ri << ", %apv_" << rt
          << " : vector<2xi32>\n";
      if (!fast_f16) {
        out << "        spirv.Branch ^ale_" << rt << "\n"
            << "      ^ale_" << rt << ":\n"
            << "        spirv.mlir.merge\n"
            << "      }\n";
      }
    }
    // Load B = x[n, ci, ih, iw] -> %v_pb0..3
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_b" + std::to_string(ri);
      out << "      spirv.Store \"Function\" %v_pb" << ri << ", %z_v2i : vector<2xi32>\n";
      if (!fast_f16) {
        out << "      %bok_" << rt << " = spirv.Load \"Function\" %v_bok" << ri << " : i1\n"
            << "      spirv.mlir.selection {\n"
            << "        spirv.BranchConditional %bok_" << rt << ", ^bl_" << rt << ", ^ble_" << rt
            << "\n"
            << "      ^bl_" << rt << ":\n";
      }
      out << "        %bci_" << rt << " = spirv.Load \"Function\" %v_bci" << ri << " : i32\n"
          << "        %bkh_" << rt << " = spirv.Load \"Function\" %v_bkh" << ri << " : i32\n"
          << "        %bkw_" << rt << " = spirv.Load \"Function\" %v_bkw" << ri << " : i32\n"
          << "        %bkhd_" << rt << " = spirv.IMul %bkh_" << rt << ", %dH : i32\n"
          << "        %bkwd_" << rt << " = spirv.IMul %bkw_" << rt << ", %dW : i32\n"
          << "        %boffh_" << rt << " = spirv.ISub %bkhd_" << rt << ", %pH : i32\n"
          << "        %boffw_" << rt << " = spirv.ISub %bkwd_" << rt << ", %pW : i32\n"
          << "        %bcihw_" << rt << " = spirv.IMul %bci_" << rt << ", %in_hw : i32\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        out << "        %bn_" << et << " = spirv.Load \"Function\" %v_kn" << e << " : i32\n"
            << "        %bh_" << et << " = spirv.Load \"Function\" %v_kh" << e << " : i32\n"
            << "        %bw_" << et << " = spirv.Load \"Function\" %v_kw" << e << " : i32\n"
            << "        %bhs_" << et << " = spirv.IMul %bh_" << et << ", %sH : i32\n"
            << "        %bih_" << et << " = spirv.IAdd %bhs_" << et << ", %boffh_" << rt
            << " : i32\n"
            << "        %bws_" << et << " = spirv.IMul %bw_" << et << ", %sW : i32\n"
            << "        %biw_" << et << " = spirv.IAdd %bws_" << et << ", %boffw_" << rt
            << " : i32\n"
            << "        %bhok_" << et << " = spirv.ULessThan %bih_" << et << ", %H : i32\n"
            << "        %bwok_" << et << " = spirv.ULessThan %biw_" << et << ", %W : i32\n"
            << "        %bhw_" << et << " = spirv.LogicalAnd %bhok_" << et << ", %bwok_" << et
            << " : i1\n";
        if (!fast_f16) {
          out << "        %bkok_" << et << " = spirv.Load \"Function\" %v_kok" << e << " : i1\n"
              << "        %bgok_" << et << " = spirv.LogicalAnd %bkok_" << et << ", %bhw_" << et
              << " : i1\n";
        } else {
          out << "        %bgok_" << et << " = spirv.LogicalAnd %bhw_" << et << ", %bhw_" << et
              << " : i1\n";
        }
        out << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %bgok_" << et << ", ^beg_" << et << ", ^bed_"
            << et << "\n"
            << "        ^beg_" << et << ":\n"
            << "          %bnb_" << et << " = spirv.IMul %bn_" << et << ", %x_chw : i32\n"
            << "          %bhr_" << et << " = spirv.IMul %bih_" << et << ", %W : i32\n"
            << "          %bi0_" << et << " = spirv.IAdd %bnb_" << et << ", %bcihw_" << rt
            << " : i32\n"
            << "          %bi1_" << et << " = spirv.IAdd %bi0_" << et << ", %bhr_" << et
            << " : i32\n"
            << "          %bi_" << et << " = spirv.IAdd %bi1_" << et << ", %biw_" << et << " : i32\n"
            << "          %bp_" << et << " = spirv.AccessChain %b2_i16[%c0, %bi_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          %bv16_" << et << " = spirv.Load \"StorageBuffer\" %bp_" << et << " : i16\n"
            << "          %bv32_" << et << " = spirv.UConvert %bv16_" << et << " : i16 to i32\n"
            << "          spirv.Store \"Function\" %v_tmp_i, %bv32_" << et << " : i32\n"
            << "          spirv.Branch ^bed_" << et << "\n"
            << "        ^bed_" << et << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n"
            << "        %be_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
      }
      if (!fast_f16) {
        b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w0", "%be_" + rt + "_e0",
                                            "%be_" + rt + "_e1", "%bpw0_" + rt);
        b220::emit_pack_2x_elem_to_f16_word(out, rt + "_w1", "%be_" + rt + "_e2",
                                            "%be_" + rt + "_e3", "%bpw1_" + rt);
      } else {
        out << "        %bsh0_" << rt << " = spirv.ShiftLeftLogical %be_" << rt
            << "_e1, %c16 : i32, i32\n"
            << "        %bpw0_" << rt << " = spirv.BitwiseOr %be_" << rt << "_e0, %bsh0_" << rt
            << " : i32\n"
            << "        %bsh1_" << rt << " = spirv.ShiftLeftLogical %be_" << rt
            << "_e3, %c16 : i32, i32\n"
            << "        %bpw1_" << rt << " = spirv.BitwiseOr %be_" << rt << "_e2, %bsh1_" << rt
            << " : i32\n";
      }
      out << "        %bpv_" << rt << " = spirv.CompositeConstruct %bpw0_" << rt << ", %bpw1_" << rt
          << " : (i32, i32) -> vector<2xi32>\n"
          << "        spirv.Store \"Function\" %v_pb" << ri << ", %bpv_" << rt
          << " : vector<2xi32>\n";
      if (!fast_f16) {
        out << "        spirv.Branch ^ble_" << rt << "\n"
            << "      ^ble_" << rt << ":\n"
            << "        spirv.mlir.merge\n"
            << "      }\n";
      }
    }
  };

  auto emit_store_ab = [&](const std::string& t, const std::string& buf_off_s) {
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_s" + std::to_string(ri);
      out << "      %va_" << rt << " = spirv.Load \"Function\" %v_pa" << ri << " : vector<2xi32>\n"
          << "      %vb_" << rt << " = spirv.Load \"Function\" %v_pb" << ri << " : vector<2xi32>\n"
          << "      %rm_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %o0_" << rt << " = spirv.IMul %rm_" << rt << ", %c9 : i32\n"
          << "      %o1_" << rt << " = spirv.IAdd %o0_" << rt << ", %a_kg : i32\n"
          << "      %oi_" << rt << " = spirv.IAdd " << buf_off_s << ", %o1_" << rt << " : i32\n"
          << "      %ap_" << rt << " = spirv.AccessChain %shA_base[%oi_" << rt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "      %bp_" << rt << " = spirv.AccessChain %shB_base[%oi_" << rt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "      spirv.Store \"Workgroup\" %ap_" << rt << ", %va_" << rt << " : vector<2xi32>\n"
          << "      spirv.Store \"Workgroup\" %bp_" << rt << ", %vb_" << rt << " : vector<2xi32>\n";
    }
  };

  out << "      %f_nb = spirv.LogicalNot %is_bf16 : i1\n"
      << "      %f_km = spirv.BitwiseAnd %k_len, %c31 : i32\n"
      << "      %f_ka = spirv.IEqual %f_km, %c0 : i32\n"
      << "      %f_tm = spirv.IAdd %tile_m0, %c64 : i32\n"
      << "      %f_tn = spirv.IAdd %tile_n0, %c64 : i32\n"
      << "      %f_mf = spirv.ULessThanEqual %f_tm, %M_gemm : i32\n"
      << "      %f_nf = spirv.ULessThanEqual %f_tn, %N_gemm : i32\n"
      << "      %f_0 = spirv.LogicalAnd %f_nb, %f_ka : i1\n"
      << "      %f_1 = spirv.LogicalAnd %f_mf, %f_nf : i1\n"
      << "      %fast_f16 = spirv.LogicalAnd %f_0, %f_1 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_f16, ^fast_k, ^gen_k\n"
      << "      ^fast_k:\n";
  emit_fetch_wgrad("fpro", "%k_lo", true);
  emit_store_ab("fpro", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_k0, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^flh\n"
      << "        ^flh:\n"
      << "          %fst = spirv.Load \"Function\" %v_k0 : i32\n"
      << "          %flgo = spirv.ULessThan %fst, %total_steps : i32\n"
      << "          spirv.BranchConditional %flgo, ^flb, ^fle\n"
      << "        ^flb:\n"
      << "          %fst_b = spirv.BitwiseAnd %fst, %c1 : i32\n"
      << "          %fst_odd = spirv.INotEqual %fst_b, %c0 : i32\n"
      << "          %fcur_off = spirv.Select %fst_odd, %c576, %c0 : i1, i32\n"
      << "          %fnxt_off = spirv.Select %fst_odd, %c0, %c576 : i1, i32\n"
      << "          %fst_p1 = spirv.IAdd %fst, %c1 : i32\n"
      << "          %fhas = spirv.ULessThan %fst_p1, %total_steps : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fhas, ^fpf, ^fpf_d\n"
      << "          ^fpf:\n"
      << "            %fn_o = spirv.ShiftLeftLogical %fst_p1, %c5 : i32, i32\n"
      << "            %fn_k = spirv.IAdd %k_lo, %fn_o : i32\n";
  emit_fetch_wgrad("fpf", "%fn_k", true);
  out << "            spirv.Branch ^fpf_d\n"
      << "          ^fpf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  b221::emit_wmma_2x2x2_s9(out, "wf_", "%fcur_off");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fhas, ^fst, ^fst_d\n"
      << "          ^fst:\n";
  emit_store_ab("fst", "%fnxt_off");
  out << "            spirv.Branch ^fst_d\n"
      << "          ^fst_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_k0, %fst_p1 : i32\n"
      << "          spirv.Branch ^flh\n"
      << "        ^fle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^gen_k:\n";
  emit_fetch_wgrad("gpro", "%k_lo", false);
  emit_store_ab("gpro", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_k0, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^glh\n"
      << "        ^glh:\n"
      << "          %gst = spirv.Load \"Function\" %v_k0 : i32\n"
      << "          %glgo = spirv.ULessThan %gst, %total_steps : i32\n"
      << "          spirv.BranchConditional %glgo, ^glb, ^gle\n"
      << "        ^glb:\n"
      << "          %gst_b = spirv.BitwiseAnd %gst, %c1 : i32\n"
      << "          %gst_odd = spirv.INotEqual %gst_b, %c0 : i32\n"
      << "          %gcur_off = spirv.Select %gst_odd, %c576, %c0 : i1, i32\n"
      << "          %gnxt_off = spirv.Select %gst_odd, %c0, %c576 : i1, i32\n"
      << "          %gst_p1 = spirv.IAdd %gst, %c1 : i32\n"
      << "          %ghas = spirv.ULessThan %gst_p1, %total_steps : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ghas, ^gpf, ^gpf_d\n"
      << "          ^gpf:\n"
      << "            %gn_o = spirv.ShiftLeftLogical %gst_p1, %c5 : i32, i32\n"
      << "            %gn_k = spirv.IAdd %k_lo, %gn_o : i32\n";
  emit_fetch_wgrad("gpf", "%gn_k", false);
  out << "            spirv.Branch ^gpf_d\n"
      << "          ^gpf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  b221::emit_wmma_2x2x2_s9(out, "wg_", "%gcur_off");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ghas, ^gst, ^gst_d\n"
      << "          ^gst:\n";
  emit_store_ab("gst", "%gnxt_off");
  out << "            spirv.Branch ^gst_d\n"
      << "          ^gst_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_k0, %gst_p1 : i32\n"
      << "          spirv.Branch ^glh\n"
      << "        ^gle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^k_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Epilogue: store each 16x16 tile RowMajor into @shEpi[warp*272] stride 17,
      // then threads read & write dw[z, m, n] COALESCED along n (Ci*9)!
      << "      %ep_ln = spirv.BitwiseAnd %lane, %c15 : i32\n"
      << "      %ep_lh = spirv.ShiftRightLogical %lane, %c4 : i32, i32\n"
      << "      %ep_m_w = spirv.ShiftLeftLogical %warp_m, %c5 : i32, i32\n"
      << "      %ep_n_w = spirv.ShiftLeftLogical %warp_n, %c5 : i32, i32\n"
      << "      %ep_sp_p = spirv.AccessChain %shE_base[%epi_wb] : " << wgEpi << ", i32 -> "
      << pWgF32 << "\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      const std::string et = "e" + std::to_string(r) + std::to_string(c);
      out << "      %fc_" << et << " = spirv.Load \"Function\" %v_c" << r << c << " : " << cmC
          << "\n"
          << "      spirv.KHR.CooperativeMatrixStore %ep_sp_p, %fc_" << et
          << ", %c17, <RowMajor> : " << pWgF32 << ", " << cmC << ", i32\n"
          << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "      %en0_" << et << " = spirv.IAdd %tile_n0, %ep_n_w : i32\n"
          << "      %en1_" << et << " = spirv.IAdd %en0_" << et << ", %c" << (c * 16) << " : i32\n"
          << "      %ng_" << et << " = spirv.IAdd %en1_" << et << ", %ep_ln : i32\n"
          << "      %nok_" << et << " = spirv.ULessThan %ng_" << et << ", %N_gemm : i32\n"
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %nok_" << et << ", ^en_" << et << ", ^ene_" << et
          << "\n"
          << "      ^en_" << et << ":\n";
      for (int ms = 0; ms < 8; ++ms) {
        const std::string mt = et + "_m" + std::to_string(ms);
        out << "        %ml_" << mt << " = spirv.IAdd %ep_lh, %c" << (ms * 2) << " : i32\n"
            << "        %mg0_" << mt << " = spirv.IAdd %tile_m0, %ep_m_w : i32\n"
            << "        %mg1_" << mt << " = spirv.IAdd %mg0_" << mt << ", %c" << (r * 16)
            << " : i32\n"
            << "        %mg_" << mt << " = spirv.IAdd %mg1_" << mt << ", %ml_" << mt << " : i32\n"
            << "        %mok_" << mt << " = spirv.ULessThan %mg_" << mt << ", %M_gemm : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %mok_" << mt << ", ^em_" << mt << ", ^eme_" << mt
            << "\n"
            << "        ^em_" << mt << ":\n"
            << "          %s0_" << mt << " = spirv.IMul %ml_" << mt << ", %c17 : i32\n"
            << "          %s1_" << mt << " = spirv.IAdd %epi_wb, %s0_" << mt << " : i32\n"
            << "          %si_" << mt << " = spirv.IAdd %s1_" << mt << ", %ep_ln : i32\n"
            << "          %sp_" << mt << " = spirv.AccessChain %shE_base[%si_" << mt << "] : "
            << wgEpi << ", i32 -> " << pWgF32 << "\n"
            << "          %v0_" << mt << " = spirv.Load \"Workgroup\" %sp_" << mt << " : f32\n"
            << "          %va_" << mt << " = spirv.FMul %v0_" << mt << ", %alpha : f32\n"
            << "          %dr_" << mt << " = spirv.IMul %mg_" << mt << ", %N_gemm : i32\n"
            << "          %di0_" << mt << " = spirv.IAdd %dw_base, %dr_" << mt << " : i32\n"
            << "          %di_" << mt << " = spirv.IAdd %di0_" << mt << ", %ng_" << et << " : i32\n"
            << "          spirv.Store \"Function\" %v_tmp_f, %va_" << mt << " : f32\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %has_beta, ^ebt_" << mt << ", ^ebtd_" << mt
            << "\n"
            << "          ^ebt_" << mt << ":\n"
            << "            %yp_" << mt << " = spirv.AccessChain %b0_i16[%c0, %di_" << mt << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %y16_" << mt << " = spirv.Load \"StorageBuffer\" %yp_" << mt << " : i16\n"
            << "            %yu_" << mt << " = spirv.UConvert %y16_" << mt << " : i16 to i32\n"
            << "            %ys_" << mt << " = spirv.ShiftLeftLogical %yu_" << mt
            << ", %c16 : i32, i32\n"
            << "            %ybf_" << mt << " = spirv.Bitcast %ys_" << mt << " : i32 to f32\n"
            << "            %yh_" << mt << " = spirv.Bitcast %y16_" << mt << " : i16 to f16\n"
            << "            %yfh_" << mt << " = spirv.FConvert %yh_" << mt << " : f16 to f32\n"
            << "            %yf_" << mt << " = spirv.Select %is_bf16, %ybf_" << mt << ", %yfh_"
            << mt << " : i1, f32\n"
            << "            %yb_" << mt << " = spirv.GL.Fma %beta, %yf_" << mt << ", %va_" << mt
            << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %yb_" << mt << " : f32\n"
            << "            spirv.Branch ^ebtd_" << mt << "\n"
            << "          ^ebtd_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          %af_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n";
        b220::emit_f32_to_bf16_bits(out, mt + "_o", "%af_" + mt, "%bfhi_" + mt);
        out << "          %bfs_" << mt << " = spirv.ShiftRightLogical %bfhi_" << mt
            << ", %c16 : i32, i32\n"
            << "          %bf16_" << mt << " = spirv.UConvert %bfs_" << mt << " : i32 to i16\n"
            << "          %fh_" << mt << " = spirv.FConvert %af_" << mt << " : f32 to f16\n"
            << "          %fh16_" << mt << " = spirv.Bitcast %fh_" << mt << " : f16 to i16\n"
            << "          %o16_" << mt << " = spirv.Select %is_bf16, %bf16_" << mt << ", %fh16_"
            << mt << " : i1, i16\n"
            << "          %op_" << mt << " = spirv.AccessChain %b0_i16[%c0, %di_" << mt << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %op_" << mt << ", %o16_" << mt << " : i16\n"
            << "          spirv.Branch ^eme_" << mt << "\n"
            << "        ^eme_" << mt << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
      out << "        spirv.Branch ^ene_" << et << "\n"
          << "      ^ene_" << et << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
      if (!(r == 1 && c == 1)) {
        out << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n";
      }
    }
  }
  out << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shA, @shB, @shEpi, @arg0_i16, @arg1_i16, @arg2_i16, @arg3_i16";
  for (int i = 4; i < 16; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #245: `metaflux_general_conv2d_1x1_f16_coopmat`
//   ABI: 16 params = 4 SSBO (arg0 W, arg1..3 R) + 12 PushConstant (48 B),
//        LocalSize = (128, 1, 1), LDS = 22,784 B (<= 32 KiB), 0 spills/atomics/F64/I64.
//   Unified Direct Implicit-GEMM 1x1 Conv2d FWD (sub=0), DGRAD (sub=1), WGRAD (sub=2):
//     sub=0 (fwd):   arg0(W)=y[N,Co,oH,oW], arg1(R)=x[N,Ci,H,W],  arg2(R)=w[Co,Ci], arg3(R)=bias[Co]
//     sub=1 (dgrad): arg0(W)=dx[N,Ci,H,W],  arg1(R)=dy[N,Co,oH,oW], arg2(R)=w[Co,Ci], arg3(R)=dummy
//     sub=2 (wgrad): arg0(W)=dw[k_splits,Co,Ci], arg1(R)=dy[N,Co,oH,oW], arg2(R)=x[N,Ci,H,W], arg3(R)=dummy
//   PushConstants (arg4..arg15):
//     arg4=N, arg5=Ci, arg6=Co, arg7=(H<<16)|W, arg8=(oH<<16)|oW,
//     arg9=(pH<<16)|pW, arg10=(sH<<16)|sW, arg11=0,
//     arg12=flags (bit0=is_bf16, bit1=has_bias, bit2=relu, bit3=silu, bits[5:4]=sub_mode),
//     arg13=alpha_bits (f32), arg14=beta_bits (f32), arg15=k_splits (wgrad: 0/1->1).
//   Launch Grid:
//     sub=0: (ceil(N*oH*oW/64), ceil(Co/64), 1)
//     sub=1: (ceil(N*H*W/64),   ceil(Ci/64), 1)
//     sub=2: (ceil(Ci/64),      ceil(Co/64), max(k_splits, 1)).
// =============================================================================
std::string build_b221_conv2d_1x1_coopmat_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const cmC = "!spirv.coopmatrix<16x16xf32, Subgroup, MatrixAcc>";
  const char* const wgAB = "!spirv.ptr<!spirv.array<1152 x vector<2xi32>>, Workgroup>";
  const char* const wgEpi = "!spirv.ptr<!spirv.array<1088 x f32>, Workgroup>";
  const char* const pWgV2 = "!spirv.ptr<vector<2xi32>, Workgroup>";
  const char* const pWgF32 = "!spirv.ptr<f32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope, CooperativeMatrixKHR], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model, SPV_KHR_cooperative_matrix]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shA : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shB : " << wgAB << "\n"
      << "  spirv.GlobalVariable @shEpi : " << wgEpi << "\n";
  for (int i = 0; i < 4; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n";
  }
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "    %v_c" << r << c << " = spirv.Variable : !spirv.ptr<" << cmC << ", Function>\n";
    }
  }
  out << "    %v_step = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tmp_f = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int ri = 0; ri < 4; ++ri) {
    out << "    %v_pa" << ri << " = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_pb" << ri << " = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
        << "    %v_sn" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sh" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sw" << ri << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_sok" << ri << " = spirv.Variable : !spirv.ptr<i1, Function>\n";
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
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c17 = spirv.Constant 17 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c48 = spirv.Constant 48 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c144 = spirv.Constant 144 : i32\n"
      << "    %c272 = spirv.Constant 272 : i32\n"
      << "    %c288 = spirv.Constant 288 : i32\n"
      << "    %c576 = spirv.Constant 576 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_abs31 = spirv.Constant 2147483647 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %four_f = spirv.Constant 4.000000e+00 : f32\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_cm = spirv.Constant dense<0.000000e+00> : " << cmC << "\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shA_base = spirv.mlir.addressof @shA : " << wgAB << "\n"
      << "    %shB_base = spirv.mlir.addressof @shB : " << wgAB << "\n"
      << "    %shE_base = spirv.mlir.addressof @shEpi : " << wgEpi << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgx = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wgy = spirv.CompositeExtract %wid_v[1 : i32] : vector<3xi32>\n"
      << "    %wgz = spirv.CompositeExtract %wid_v[2 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %warp_m = spirv.ShiftRightLogical %warp, %c1 : i32, i32\n"
      << "    %warp_n = spirv.BitwiseAnd %warp, %c1 : i32\n"
      << "    %tile_n0 = spirv.ShiftLeftLogical %wgx, %c6 : i32, i32\n"
      << "    %tile_m0 = spirv.ShiftLeftLogical %wgy, %c6 : i32, i32\n";
  for (int i = 0; i < 4; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n";
  }
  const char* const pnames[12] = {"N", "Ci", "Co", "HW", "oHoW", "pHpW", "sHsW", "aux0",
                                  "flags", "alpha_b", "beta_b", "kspl_raw"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pnames[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %H = spirv.ShiftRightLogical %HW, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %HW, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %oHoW, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %oHoW, %c_ffff : i32\n"
      << "    %pH = spirv.ShiftRightLogical %pHpW, %c16 : i32, i32\n"
      << "    %pW = spirv.BitwiseAnd %pHpW, %c_ffff : i32\n"
      << "    %sH = spirv.ShiftRightLogical %sHsW, %c16 : i32, i32\n"
      << "    %sW = spirv.BitwiseAnd %sHsW, %c_ffff : i32\n"
      << "    %fb0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_bf16 = spirv.INotEqual %fb0, %c0 : i32\n"
      << "    %fb1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "    %has_bias = spirv.INotEqual %fb1, %c0 : i32\n"
      << "    %fb2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %do_relu = spirv.INotEqual %fb2, %c0 : i32\n"
      << "    %fb3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %do_silu = spirv.INotEqual %fb3, %c0 : i32\n"
      << "    %sm_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %sub = spirv.BitwiseAnd %sm_sh, %c3 : i32\n"
      << "    %is_fwd = spirv.IEqual %sub, %c0 : i32\n"
      << "    %is_dg = spirv.IEqual %sub, %c1 : i32\n"
      << "    %is_wg = spirv.IEqual %sub, %c2 : i32\n"
      << "    %alpha = spirv.Bitcast %alpha_b : i32 to f32\n"
      << "    %beta = spirv.Bitcast %beta_b : i32 to f32\n"
      << "    %beta_nz = spirv.BitwiseAnd %beta_b, %c_abs31 : i32\n"
      << "    %has_beta = spirv.INotEqual %beta_nz, %c0 : i32\n"
      << "    %in_hw = spirv.IMul %H, %W : i32\n"
      << "    %out_hw = spirv.IMul %oH, %oW : i32\n"
      << "    %x_chw = spirv.IMul %Ci, %in_hw : i32\n"
      << "    %dy_chw = spirv.IMul %Co, %out_hw : i32\n"
      << "    %M_fd = spirv.Select %is_dg, %Ci, %Co : i1, i32\n"
      << "    %M_gemm = spirv.Select %is_wg, %Co, %M_fd : i1, i32\n"
      << "    %N_s0 = spirv.IMul %N, %out_hw : i32\n"
      << "    %N_s1 = spirv.IMul %N, %in_hw : i32\n"
      << "    %N_fd = spirv.Select %is_dg, %N_s1, %N_s0 : i1, i32\n"
      << "    %N_gemm = spirv.Select %is_wg, %Ci, %N_fd : i1, i32\n"
      << "    %K_fd = spirv.Select %is_dg, %Co, %Ci : i1, i32\n"
      << "    %K_tot = spirv.Select %is_wg, %N_s0, %K_fd : i1, i32\n"
      << "    %kspl_r = spirv.GL.UMax %kspl_raw, %c1 : i32\n"
      << "    %kspl = spirv.Select %is_wg, %kspl_r, %c1 : i1, i32\n"
      << "    %ks_m1 = spirv.ISub %kspl, %c1 : i32\n"
      << "    %kc0 = spirv.IAdd %K_tot, %ks_m1 : i32\n"
      << "    %kc1 = spirv.UDiv %kc0, %kspl : i32\n"
      << "    %kc2 = spirv.IAdd %kc1, %c31 : i32\n"
      << "    %kc3 = spirv.ShiftRightLogical %kc2, %c5 : i32, i32\n"
      << "    %k_chunk = spirv.ShiftLeftLogical %kc3, %c5 : i32, i32\n"
      << "    %k_lo_w = spirv.IMul %wgz, %k_chunk : i32\n"
      << "    %k_lo = spirv.Select %is_wg, %k_lo_w, %c0 : i1, i32\n"
      << "    %k_hi_w0 = spirv.IAdd %k_lo, %k_chunk : i32\n"
      << "    %k_hi_w = spirv.GL.UMin %k_hi_w0, %K_tot : i32\n"
      << "    %k_hi = spirv.Select %is_wg, %k_hi_w, %K_tot : i1, i32\n"
      << "    %dw_sl = spirv.IMul %Co, %Ci : i32\n"
      << "    %dw_bw = spirv.IMul %wgz, %dw_sl : i32\n"
      << "    %dw_base = spirv.Select %is_wg, %dw_bw, %c0 : i1, i32\n"
      << "    %dst_hw = spirv.Select %is_dg, %in_hw, %out_hw : i1, i32\n"
      << "    %dst_chw = spirv.Select %is_dg, %x_chw, %dy_chw : i1, i32\n"
      << "    %m_in = spirv.ULessThan %tile_m0, %M_gemm : i32\n"
      << "    %n_in = spirv.ULessThan %tile_n0, %N_gemm : i32\n"
      << "    %k_in = spirv.ULessThan %k_lo, %k_hi : i32\n"
      << "    %go0 = spirv.LogicalAnd %m_in, %n_in : i1\n"
      << "    %go_ok = spirv.LogicalAnd %go0, %k_in : i1\n"
      << "    %a_kg = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "    %a_k4 = spirv.ShiftLeftLogical %a_kg, %c2 : i32, i32\n"
      << "    %a_m0 = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "    %sgr_9 = spirv.IMul %warp_m, %c288 : i32\n"
      << "    %sgr1_9 = spirv.IAdd %sgr_9, %c144 : i32\n"
      << "    %sgc_9 = spirv.IMul %warp_n, %c288 : i32\n"
      << "    %sgc1_9 = spirv.IAdd %sgc_9, %c144 : i32\n"
      << "    %epi_wb = spirv.IMul %warp, %c272 : i32\n"
      << "    %k_len = spirv.ISub %k_hi, %k_lo : i32\n"
      << "    %k_t0 = spirv.IAdd %k_len, %c31 : i32\n"
      << "    %total_steps = spirv.ShiftRightLogical %k_t0, %c5 : i32, i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^main, ^done\n"
      << "    ^main:\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      out << "      spirv.Store \"Function\" %v_c" << r << c << ", %z_cm : " << cmC << "\n";
    }
  }
  // Precompute spatial coordinates for B-tile rows when fwd/dgrad (4 rows x 4 K elems).
  out << "      %not_wg = spirv.LogicalNot %is_wg : i1\n"
      << "      %sp_H = spirv.Select %is_dg, %H, %oH : i1, i32\n"
      << "      %sp_W = spirv.Select %is_dg, %W, %oW : i1, i32\n"
      << "      %sH_1 = spirv.IEqual %sH, %c1 : i32\n"
      << "      %sW_1 = spirv.IEqual %sW, %c1 : i32\n";
  for (int ri = 0; ri < 4; ++ri) {
    const std::string st = "s" + std::to_string(ri);
    out << "      spirv.Store \"Function\" %v_sok" << ri << ", %not_wg : i1\n"
        << "      spirv.Store \"Function\" %v_sn" << ri << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_sh" << ri << ", %c0 : i32\n"
        << "      spirv.Store \"Function\" %v_sw" << ri << ", %c0 : i32\n"
        << "      %ng_" << st << " = spirv.IAdd %tile_n0, %a_m0 : i32\n"
        << "      %ng1_" << st << " = spirv.IAdd %ng_" << st << ", %c" << (ri * 16) << " : i32\n"
        << "      %ni_" << st << " = spirv.ULessThan %ng1_" << st << ", %N_gemm : i32\n"
        << "      %sok_" << st << " = spirv.LogicalAnd %not_wg, %ni_" << st << " : i1\n"
        << "      spirv.Store \"Function\" %v_sok" << ri << ", %sok_" << st << " : i1\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %sok_" << st << ", ^sd_" << st << ", ^sdd_" << st << "\n"
        << "      ^sd_" << st << ":\n";
    b216::emit_divmod_fast(out, st + "w", "%ng1_" + st, "%sp_W", "%st_" + st, "%sw_" + st);
    b216::emit_divmod_fast(out, st + "h", "%st_" + st, "%sp_H", "%sn_" + st, "%sh_" + st);
    out << "        spirv.Store \"Function\" %v_sn" << ri << ", %sn_" << st << " : i32\n"
        << "        spirv.Store \"Function\" %v_sh" << ri << ", %sh_" << st << " : i32\n"
        << "        spirv.Store \"Function\" %v_sw" << ri << ", %sw_" << st << " : i32\n"
        << "        spirv.Branch ^sdd_" << st << "\n"
        << "      ^sdd_" << st << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  }

  auto emit_fetch_1x1 = [&](const std::string& t, const std::string& kbase_s) {
    // Load A[m, k] and B[n, k] into %v_pa0..3 and %v_pb0..3 (both row-major [64, 32]).
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_r" + std::to_string(ri);
      out << "      %rm_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %mg_" << rt << " = spirv.IAdd %tile_m0, %rm_" << rt << " : i32\n"
          << "      %ng_" << rt << " = spirv.IAdd %tile_n0, %rm_" << rt << " : i32\n"
          << "      %mok_" << rt << " = spirv.ULessThan %mg_" << rt << ", %M_gemm : i32\n"
          << "      %nok_" << rt << " = spirv.ULessThan %ng_" << rt << ", %N_gemm : i32\n"
          << "      spirv.Store \"Function\" %v_pa" << ri << ", %z_v2i : vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pb" << ri << ", %z_v2i : vector<2xi32>\n"
          // A load
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %mok_" << rt << ", ^al_" << rt << ", ^ale_" << rt << "\n"
          << "      ^al_" << rt << ":\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_ae" + std::to_string(e);
        out << "        %ko_" << et << " = spirv.IAdd " << kbase_s << ", %a_k4 : i32\n"
            << "        %ki_" << et << " = spirv.IAdd %ko_" << et << ", %c" << e << " : i32\n"
            << "        %kok_" << et << " = spirv.ULessThan %ki_" << et << ", %k_hi : i32\n"
            << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %kok_" << et << ", ^ag_" << et << ", ^ad_" << et << "\n"
            << "        ^ag_" << et << ":\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %is_wg, ^awg_" << et << ", ^afd_" << et << "\n"
            << "          ^awg_" << et << ":\n";
        b216::emit_divmod_fast(out, et + "w", "%ki_" + et, "%oW", "%wt_" + et, "%ww_" + et);
        b216::emit_divmod_fast(out, et + "h", "%wt_" + et, "%oH", "%wn_" + et, "%wh_" + et);
        out << "            %wnb_" << et << " = spirv.IMul %wn_" << et << ", %dy_chw : i32\n"
            << "            %wmc_" << et << " = spirv.IMul %mg_" << rt << ", %out_hw : i32\n"
            << "            %whr_" << et << " = spirv.IMul %wh_" << et << ", %oW : i32\n"
            << "            %wi0_" << et << " = spirv.IAdd %wnb_" << et << ", %wmc_" << et << " : i32\n"
            << "            %wi1_" << et << " = spirv.IAdd %wi0_" << et << ", %whr_" << et << " : i32\n"
            << "            %wi_" << et << " = spirv.IAdd %wi1_" << et << ", %ww_" << et << " : i32\n"
            << "            %wap_" << et << " = spirv.AccessChain %b1_i16[%c0, %wi_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %wav_" << et << " = spirv.Load \"StorageBuffer\" %wap_" << et << " : i16\n"
            << "            %wau_" << et << " = spirv.UConvert %wav_" << et << " : i16 to i32\n"
            << "            spirv.Store \"Function\" %v_tmp_i, %wau_" << et << " : i32\n"
            << "            spirv.Branch ^afd_d_" << et << "\n"
            << "          ^afd_" << et << ":\n"
            << "            %af0_" << et << " = spirv.IMul %mg_" << rt << ", %Ci : i32\n"
            << "            %afi_" << et << " = spirv.IAdd %af0_" << et << ", %ki_" << et << " : i32\n"
            << "            %ad0_" << et << " = spirv.IMul %ki_" << et << ", %Ci : i32\n"
            << "            %adi_" << et << " = spirv.IAdd %ad0_" << et << ", %mg_" << rt << " : i32\n"
            << "            %ai_" << et << " = spirv.Select %is_dg, %adi_" << et << ", %afi_" << et
            << " : i1, i32\n"
            << "            %aap_" << et << " = spirv.AccessChain %b2_i16[%c0, %ai_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %aav_" << et << " = spirv.Load \"StorageBuffer\" %aap_" << et << " : i16\n"
            << "            %aau_" << et << " = spirv.UConvert %aav_" << et << " : i16 to i32\n"
            << "            spirv.Store \"Function\" %v_tmp_i, %aau_" << et << " : i32\n"
            << "            spirv.Branch ^afd_d_" << et << "\n"
            << "          ^afd_d_" << et << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          spirv.Branch ^ad_" << et << "\n"
            << "        ^ad_" << et << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n"
            << "        %ae_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
      }
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_aw0", "%ae_" + rt + "_ae0",
                                          "%ae_" + rt + "_ae1", "%apw0_" + rt);
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_aw1", "%ae_" + rt + "_ae2",
                                          "%ae_" + rt + "_ae3", "%apw1_" + rt);
      out << "        %apv_" << rt << " = spirv.CompositeConstruct %apw0_" << rt << ", %apw1_" << rt
          << " : (i32, i32) -> vector<2xi32>\n"
          << "        spirv.Store \"Function\" %v_pa" << ri << ", %apv_" << rt
          << " : vector<2xi32>\n"
          << "        spirv.Branch ^ale_" << rt << "\n"
          << "      ^ale_" << rt << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n"
          // B load
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %nok_" << rt << ", ^bl_" << rt << ", ^ble_" << rt << "\n"
          << "      ^bl_" << rt << ":\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_be" + std::to_string(e);
        out << "        %bko_" << et << " = spirv.IAdd " << kbase_s << ", %a_k4 : i32\n"
            << "        %bki_" << et << " = spirv.IAdd %bko_" << et << ", %c" << e << " : i32\n"
            << "        %bkok_" << et << " = spirv.ULessThan %bki_" << et << ", %k_hi : i32\n"
            << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %bkok_" << et << ", ^bg_" << et << ", ^bd_" << et << "\n"
            << "        ^bg_" << et << ":\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %is_wg, ^bwg_" << et << ", ^bfd_" << et << "\n"
            << "          ^bwg_" << et << ":\n";
        b216::emit_divmod_fast(out, et + "w", "%bki_" + et, "%oW", "%bwt_" + et, "%bww_" + et);
        b216::emit_divmod_fast(out, et + "h", "%bwt_" + et, "%oH", "%bwn_" + et, "%bwh_" + et);
        out << "            %bih0_" << et << " = spirv.IMul %bwh_" << et << ", %sH : i32\n"
            << "            %bih_" << et << " = spirv.ISub %bih0_" << et << ", %pH : i32\n"
            << "            %biw0_" << et << " = spirv.IMul %bww_" << et << ", %sW : i32\n"
            << "            %biw_" << et << " = spirv.ISub %biw0_" << et << ", %pW : i32\n"
            << "            %bhok_" << et << " = spirv.ULessThan %bih_" << et << ", %H : i32\n"
            << "            %bwok_" << et << " = spirv.ULessThan %biw_" << et << ", %W : i32\n"
            << "            %bok_" << et << " = spirv.LogicalAnd %bhok_" << et << ", %bwok_" << et
            << " : i1\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %bok_" << et << ", ^bwokg_" << et
            << ", ^bwokd_" << et << "\n"
            << "            ^bwokg_" << et << ":\n"
            << "              %bwnb_" << et << " = spirv.IMul %bwn_" << et << ", %x_chw : i32\n"
            << "              %bwnc_" << et << " = spirv.IMul %ng_" << rt << ", %in_hw : i32\n"
            << "              %bwhr_" << et << " = spirv.IMul %bih_" << et << ", %W : i32\n"
            << "              %bwi0_" << et << " = spirv.IAdd %bwnb_" << et << ", %bwnc_" << et
            << " : i32\n"
            << "              %bwi1_" << et << " = spirv.IAdd %bwi0_" << et << ", %bwhr_" << et
            << " : i32\n"
            << "              %bwi_" << et << " = spirv.IAdd %bwi1_" << et << ", %biw_" << et
            << " : i32\n"
            << "              %bwp_" << et << " = spirv.AccessChain %b2_i16[%c0, %bwi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "              %bwv_" << et << " = spirv.Load \"StorageBuffer\" %bwp_" << et
            << " : i16\n"
            << "              %bwu_" << et << " = spirv.UConvert %bwv_" << et << " : i16 to i32\n"
            << "              spirv.Store \"Function\" %v_tmp_i, %bwu_" << et << " : i32\n"
            << "              spirv.Branch ^bwokd_" << et << "\n"
            << "            ^bwokd_" << et << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^bfd_d_" << et << "\n"
            << "          ^bfd_" << et << ":\n"
            << "            %sn_" << et << " = spirv.Load \"Function\" %v_sn" << ri << " : i32\n"
            << "            %sh_" << et << " = spirv.Load \"Function\" %v_sh" << ri << " : i32\n"
            << "            %sw_" << et << " = spirv.Load \"Function\" %v_sw" << ri << " : i32\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %is_dg, ^bdg_" << et << ", ^bfw_" << et << "\n"
            << "            ^bfw_" << et << ":\n"
            << "              %fh0_" << et << " = spirv.IMul %sh_" << et << ", %sH : i32\n"
            << "              %fih_" << et << " = spirv.ISub %fh0_" << et << ", %pH : i32\n"
            << "              %fw0_" << et << " = spirv.IMul %sw_" << et << ", %sW : i32\n"
            << "              %fiw_" << et << " = spirv.ISub %fw0_" << et << ", %pW : i32\n"
            << "              %fhok_" << et << " = spirv.ULessThan %fih_" << et << ", %H : i32\n"
            << "              %fwok_" << et << " = spirv.ULessThan %fiw_" << et << ", %W : i32\n"
            << "              %fok_" << et << " = spirv.LogicalAnd %fhok_" << et << ", %fwok_" << et
            << " : i1\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %fok_" << et << ", ^fwg_" << et << ", ^fwd_"
            << et << "\n"
            << "              ^fwg_" << et << ":\n"
            << "                %fnb_" << et << " = spirv.IMul %sn_" << et << ", %x_chw : i32\n"
            << "                %fkc_" << et << " = spirv.IMul %bki_" << et << ", %in_hw : i32\n"
            << "                %fhr_" << et << " = spirv.IMul %fih_" << et << ", %W : i32\n"
            << "                %fi0_" << et << " = spirv.IAdd %fnb_" << et << ", %fkc_" << et
            << " : i32\n"
            << "                %fi1_" << et << " = spirv.IAdd %fi0_" << et << ", %fhr_" << et
            << " : i32\n"
            << "                %fi_" << et << " = spirv.IAdd %fi1_" << et << ", %fiw_" << et
            << " : i32\n"
            << "                %fp_" << et << " = spirv.AccessChain %b1_i16[%c0, %fi_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "                %fv_" << et << " = spirv.Load \"StorageBuffer\" %fp_" << et
            << " : i16\n"
            << "                %fu_" << et << " = spirv.UConvert %fv_" << et << " : i16 to i32\n"
            << "                spirv.Store \"Function\" %v_tmp_i, %fu_" << et << " : i32\n"
            << "                spirv.Branch ^fwd_" << et << "\n"
            << "              ^fwd_" << et << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^bdgd_" << et << "\n"
            << "            ^bdg_" << et << ":\n"
            << "              %dh0_" << et << " = spirv.IAdd %sh_" << et << ", %pH : i32\n"
            << "              %dw0_" << et << " = spirv.IAdd %sw_" << et << ", %pW : i32\n"
            << "              %dhq_" << et << " = spirv.UDiv %dh0_" << et << ", %sH : i32\n"
            << "              %dhr_" << et << " = spirv.UMod %dh0_" << et << ", %sH : i32\n"
            << "              %dwq_" << et << " = spirv.UDiv %dw0_" << et << ", %sW : i32\n"
            << "              %dwr_" << et << " = spirv.UMod %dw0_" << et << ", %sW : i32\n"
            << "              %dhz_" << et << " = spirv.IEqual %dhr_" << et << ", %c0 : i32\n"
            << "              %dwz_" << et << " = spirv.IEqual %dwr_" << et << ", %c0 : i32\n"
            << "              %dhok_" << et << " = spirv.ULessThan %dhq_" << et << ", %oH : i32\n"
            << "              %dwok_" << et << " = spirv.ULessThan %dwq_" << et << ", %oW : i32\n"
            << "              %dv0_" << et << " = spirv.LogicalAnd %dhz_" << et << ", %dwz_" << et
            << " : i1\n"
            << "              %dv1_" << et << " = spirv.LogicalAnd %dhok_" << et << ", %dwok_" << et
            << " : i1\n"
            << "              %dok_" << et << " = spirv.LogicalAnd %dv0_" << et << ", %dv1_" << et
            << " : i1\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dok_" << et << ", ^dgg_" << et << ", ^dgd_"
            << et << "\n"
            << "              ^dgg_" << et << ":\n"
            << "                %dnb_" << et << " = spirv.IMul %sn_" << et << ", %dy_chw : i32\n"
            << "                %dkc_" << et << " = spirv.IMul %bki_" << et << ", %out_hw : i32\n"
            << "                %dhr2_" << et << " = spirv.IMul %dhq_" << et << ", %oW : i32\n"
            << "                %di0_" << et << " = spirv.IAdd %dnb_" << et << ", %dkc_" << et
            << " : i32\n"
            << "                %di1_" << et << " = spirv.IAdd %di0_" << et << ", %dhr2_" << et
            << " : i32\n"
            << "                %di_" << et << " = spirv.IAdd %di1_" << et << ", %dwq_" << et
            << " : i32\n"
            << "                %dp_" << et << " = spirv.AccessChain %b1_i16[%c0, %di_" << et
            << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "                %dv_" << et << " = spirv.Load \"StorageBuffer\" %dp_" << et
            << " : i16\n"
            << "                %du_" << et << " = spirv.UConvert %dv_" << et << " : i16 to i32\n"
            << "                spirv.Store \"Function\" %v_tmp_i, %du_" << et << " : i32\n"
            << "                spirv.Branch ^dgd_" << et << "\n"
            << "              ^dgd_" << et << ":\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^bdgd_" << et << "\n"
            << "            ^bdgd_" << et << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^bfd_d_" << et << "\n"
            << "          ^bfd_d_" << et << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          spirv.Branch ^bd_" << et << "\n"
            << "        ^bd_" << et << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n"
            << "        %be_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
      }
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_bw0", "%be_" + rt + "_be0",
                                          "%be_" + rt + "_be1", "%bpw0_" + rt);
      b220::emit_pack_2x_elem_to_f16_word(out, rt + "_bw1", "%be_" + rt + "_be2",
                                          "%be_" + rt + "_be3", "%bpw1_" + rt);
      out << "        %bpv_" << rt << " = spirv.CompositeConstruct %bpw0_" << rt << ", %bpw1_" << rt
          << " : (i32, i32) -> vector<2xi32>\n"
          << "        spirv.Store \"Function\" %v_pb" << ri << ", %bpv_" << rt
          << " : vector<2xi32>\n"
          << "        spirv.Branch ^ble_" << rt << "\n"
          << "      ^ble_" << rt << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
    }
  };

  auto emit_store_ab = [&](const std::string& t, const std::string& buf_off_s) {
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_s" + std::to_string(ri);
      out << "      %va_" << rt << " = spirv.Load \"Function\" %v_pa" << ri << " : vector<2xi32>\n"
          << "      %vb_" << rt << " = spirv.Load \"Function\" %v_pb" << ri << " : vector<2xi32>\n"
          << "      %rm_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %o0_" << rt << " = spirv.IMul %rm_" << rt << ", %c9 : i32\n"
          << "      %o1_" << rt << " = spirv.IAdd %o0_" << rt << ", %a_kg : i32\n"
          << "      %oi_" << rt << " = spirv.IAdd " << buf_off_s << ", %o1_" << rt << " : i32\n"
          << "      %ap_" << rt << " = spirv.AccessChain %shA_base[%oi_" << rt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "      %bp_" << rt << " = spirv.AccessChain %shB_base[%oi_" << rt << "] : " << wgAB
          << ", i32 -> " << pWgV2 << "\n"
          << "      spirv.Store \"Workgroup\" %ap_" << rt << ", %va_" << rt << " : vector<2xi32>\n"
          << "      spirv.Store \"Workgroup\" %bp_" << rt << ", %vb_" << rt << " : vector<2xi32>\n";
    }
  };

  // Dedicated zero-branch FP16 interior fast path for fwd (s=1,p=0) — maximal WMMA throughput!
  out << "      %f_nb = spirv.LogicalNot %is_bf16 : i1\n"
      << "      %f_km = spirv.BitwiseAnd %k_len, %c31 : i32\n"
      << "      %f_ka = spirv.IEqual %f_km, %c0 : i32\n"
      << "      %f_tm = spirv.IAdd %tile_m0, %c64 : i32\n"
      << "      %f_tn = spirv.IAdd %tile_n0, %c64 : i32\n"
      << "      %f_mf = spirv.ULessThanEqual %f_tm, %M_gemm : i32\n"
      << "      %f_nf = spirv.ULessThanEqual %f_tn, %N_gemm : i32\n"
      << "      %f_p0 = spirv.IEqual %pHpW, %c0 : i32\n"
      << "      %f_s1 = spirv.LogicalAnd %sH_1, %sW_1 : i1\n"
      << "      %f_0 = spirv.LogicalAnd %f_nb, %f_ka : i1\n"
      << "      %f_1 = spirv.LogicalAnd %f_mf, %f_nf : i1\n"
      << "      %f_2 = spirv.LogicalAnd %is_fwd, %f_p0 : i1\n"
      << "      %f_3 = spirv.LogicalAnd %f_2, %f_s1 : i1\n"
      << "      %f_4 = spirv.LogicalAnd %f_0, %f_1 : i1\n"
      << "      %fast_fwd = spirv.LogicalAnd %f_4, %f_3 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_fwd, ^ff_go, ^gg_go\n"
      << "      ^ff_go:\n";
  auto emit_fetch_1x1_fast_fwd = [&](const std::string& t, const std::string& kbase_s) {
    for (int ri = 0; ri < 4; ++ri) {
      const std::string rt = t + "_fr" + std::to_string(ri);
      out << "      %rm_" << rt << " = spirv.IAdd %a_m0, %c" << (ri * 16) << " : i32\n"
          << "      %mg_" << rt << " = spirv.IAdd %tile_m0, %rm_" << rt << " : i32\n"
          << "      %k0_" << rt << " = spirv.IAdd " << kbase_s << ", %a_k4 : i32\n"
          << "      %ar0_" << rt << " = spirv.IMul %mg_" << rt << ", %Ci : i32\n"
          << "      %ab_" << rt << " = spirv.IAdd %ar0_" << rt << ", %k0_" << rt << " : i32\n"
          << "      %sn_" << rt << " = spirv.Load \"Function\" %v_sn" << ri << " : i32\n"
          << "      %sh_" << rt << " = spirv.Load \"Function\" %v_sh" << ri << " : i32\n"
          << "      %sw_" << rt << " = spirv.Load \"Function\" %v_sw" << ri << " : i32\n"
          << "      %bnb_" << rt << " = spirv.IMul %sn_" << rt << ", %x_chw : i32\n"
          << "      %bhr_" << rt << " = spirv.IMul %sh_" << rt << ", %W : i32\n"
          << "      %bkc_" << rt << " = spirv.IMul %k0_" << rt << ", %in_hw : i32\n"
          << "      %bb0_" << rt << " = spirv.IAdd %bnb_" << rt << ", %bhr_" << rt << " : i32\n"
          << "      %bb1_" << rt << " = spirv.IAdd %bb0_" << rt << ", %sw_" << rt << " : i32\n"
          << "      %bb_" << rt << " = spirv.IAdd %bb1_" << rt << ", %bkc_" << rt << " : i32\n";
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        if (e == 0) {
          out << "      %ai_" << et << " = spirv.IAdd %ab_" << rt << ", %c0 : i32\n"
              << "      %bi_" << et << " = spirv.IAdd %bb_" << rt << ", %c0 : i32\n";
        } else {
          out << "      %ai_" << et << " = spirv.IAdd %ab_" << rt << ", %c" << e << " : i32\n"
              << "      %bo_" << et << " = spirv.IMul %c" << e << ", %in_hw : i32\n"
              << "      %bi_" << et << " = spirv.IAdd %bb_" << rt << ", %bo_" << et << " : i32\n";
        }
        out << "      %ap_" << et << " = spirv.AccessChain %b2_i16[%c0, %ai_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "      %av_" << et << " = spirv.Load \"StorageBuffer\" %ap_" << et << " : i16\n"
            << "      %bp_" << et << " = spirv.AccessChain %b1_i16[%c0, %bi_" << et << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "      %bv_" << et << " = spirv.Load \"StorageBuffer\" %bp_" << et << " : i16\n";
      }
      for (int e = 0; e < 4; ++e) {
        const std::string et = rt + "_e" + std::to_string(e);
        out << "      %au_" << et << " = spirv.UConvert %av_" << et << " : i16 to i32\n"
            << "      %bu_" << et << " = spirv.UConvert %bv_" << et << " : i16 to i32\n";
      }
      for (int p = 0; p < 2; ++p) {
        const std::string e0 = rt + "_e" + std::to_string(p * 2);
        const std::string e1 = rt + "_e" + std::to_string(p * 2 + 1);
        out << "      %as_" << rt << p << " = spirv.ShiftLeftLogical %au_" << e1
            << ", %c16 : i32, i32\n"
            << "      %aw_" << rt << p << " = spirv.BitwiseOr %au_" << e0 << ", %as_" << rt << p
            << " : i32\n"
            << "      %bs_" << rt << p << " = spirv.ShiftLeftLogical %bu_" << e1
            << ", %c16 : i32, i32\n"
            << "      %bw_" << rt << p << " = spirv.BitwiseOr %bu_" << e0 << ", %bs_" << rt << p
            << " : i32\n";
      }
      out << "      %apv_" << rt << " = spirv.CompositeConstruct %aw_" << rt << "0, %aw_" << rt
          << "1 : (i32, i32) -> vector<2xi32>\n"
          << "      %bpv_" << rt << " = spirv.CompositeConstruct %bw_" << rt << "0, %bw_" << rt
          << "1 : (i32, i32) -> vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pa" << ri << ", %apv_" << rt << " : vector<2xi32>\n"
          << "      spirv.Store \"Function\" %v_pb" << ri << ", %bpv_" << rt << " : vector<2xi32>\n";
    }
  };
  emit_fetch_1x1_fast_fwd("fpro", "%c0");
  emit_store_ab("fpro", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_step, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^flh\n"
      << "        ^flh:\n"
      << "          %fst = spirv.Load \"Function\" %v_step : i32\n"
      << "          %flgo = spirv.ULessThan %fst, %total_steps : i32\n"
      << "          spirv.BranchConditional %flgo, ^flb, ^fle\n"
      << "        ^flb:\n"
      << "          %fb = spirv.BitwiseAnd %fst, %c1 : i32\n"
      << "          %fo = spirv.INotEqual %fb, %c0 : i32\n"
      << "          %fco = spirv.Select %fo, %c576, %c0 : i1, i32\n"
      << "          %fno = spirv.Select %fo, %c0, %c576 : i1, i32\n"
      << "          %fp1 = spirv.IAdd %fst, %c1 : i32\n"
      << "          %fh = spirv.ULessThan %fp1, %total_steps : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fh, ^fpf, ^fpfd\n"
      << "          ^fpf:\n"
      << "            %fk = spirv.ShiftLeftLogical %fp1, %c5 : i32, i32\n";
  emit_fetch_1x1_fast_fwd("fpf", "%fk");
  out << "            spirv.Branch ^fpfd\n"
      << "          ^fpfd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  b221::emit_wmma_2x2x2_s9(out, "c1f_", "%fco");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fh, ^fst, ^fstd\n"
      << "          ^fst:\n";
  emit_store_ab("fst", "%fno");
  out << "            spirv.Branch ^fstd\n"
      << "          ^fstd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_step, %fp1 : i32\n"
      << "          spirv.Branch ^flh\n"
      << "        ^fle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^gg_go:\n";
  emit_fetch_1x1("gpro", "%k_lo");
  emit_store_ab("gpro", "%c0");
  out << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Store \"Function\" %v_step, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^glh\n"
      << "        ^glh:\n"
      << "          %gst = spirv.Load \"Function\" %v_step : i32\n"
      << "          %glgo = spirv.ULessThan %gst, %total_steps : i32\n"
      << "          spirv.BranchConditional %glgo, ^glb, ^gle\n"
      << "        ^glb:\n"
      << "          %gb = spirv.BitwiseAnd %gst, %c1 : i32\n"
      << "          %go = spirv.INotEqual %gb, %c0 : i32\n"
      << "          %gco = spirv.Select %go, %c576, %c0 : i1, i32\n"
      << "          %gno = spirv.Select %go, %c0, %c576 : i1, i32\n"
      << "          %gp1 = spirv.IAdd %gst, %c1 : i32\n"
      << "          %gh = spirv.ULessThan %gp1, %total_steps : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gh, ^gpf, ^gpfd\n"
      << "          ^gpf:\n"
      << "            %gko = spirv.ShiftLeftLogical %gp1, %c5 : i32, i32\n"
      << "            %gk = spirv.IAdd %k_lo, %gko : i32\n";
  emit_fetch_1x1("gpf", "%gk");
  out << "            spirv.Branch ^gpfd\n"
      << "          ^gpfd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  b221::emit_wmma_2x2x2_s9(out, "c1g_", "%gco");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %gh, ^gst, ^gstd\n"
      << "          ^gst:\n";
  emit_store_ab("gst", "%gno");
  out << "            spirv.Branch ^gstd\n"
      << "          ^gstd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_step, %gp1 : i32\n"
      << "          spirv.Branch ^glh\n"
      << "        ^gle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^k_done\n"
      << "      ^k_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Epilogue: wgrad uses RowMajor coalesced along Ci; fwd/dgrad use ColumnMajor coalesced along spatial!
      << "      %ep_ln = spirv.BitwiseAnd %lane, %c15 : i32\n"
      << "      %ep_lh = spirv.ShiftRightLogical %lane, %c4 : i32, i32\n"
      << "      %ep_m_w = spirv.ShiftLeftLogical %warp_m, %c5 : i32, i32\n"
      << "      %ep_n_w = spirv.ShiftLeftLogical %warp_n, %c5 : i32, i32\n"
      << "      %ep_sp_p = spirv.AccessChain %shE_base[%epi_wb] : " << wgEpi << ", i32 -> "
      << pWgF32 << "\n";
  for (int r = 0; r < 2; ++r) {
    for (int c = 0; c < 2; ++c) {
      const std::string et = "e" + std::to_string(r) + std::to_string(c);
      out << "      %fc_" << et << " = spirv.Load \"Function\" %v_c" << r << c << " : " << cmC
          << "\n"
          << "      spirv.KHR.CooperativeMatrixStore %ep_sp_p, %fc_" << et
          << ", %c17, <RowMajor> : " << pWgF32 << ", " << cmC << ", i32\n"
          << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n"
          << "      %en0_" << et << " = spirv.IAdd %tile_n0, %ep_n_w : i32\n"
          << "      %en1_" << et << " = spirv.IAdd %en0_" << et << ", %c" << (c * 16) << " : i32\n"
          << "      %ng_" << et << " = spirv.IAdd %en1_" << et << ", %ep_ln : i32\n"
          << "      %nok_" << et << " = spirv.ULessThan %ng_" << et << ", %N_gemm : i32\n"
          << "      spirv.mlir.selection {\n"
          << "        spirv.BranchConditional %nok_" << et << ", ^en_" << et << ", ^ene_" << et
          << "\n"
          << "      ^en_" << et << ":\n"
          << "        spirv.Store \"Function\" %v_tmp_i, %c0 : i32\n"
          << "        spirv.mlir.selection {\n"
          << "          spirv.BranchConditional %not_wg, ^edn_" << et << ", ^ednd_" << et << "\n"
          << "        ^edn_" << et << ":\n";
      b216::emit_divmod_fast(out, et + "sp", "%ng_" + et, "%dst_hw", "%edn_" + et, "%edhw_" + et);
      out << "          %ebn_" << et << " = spirv.IMul %edn_" << et << ", %dst_chw : i32\n"
          << "          %enb_" << et << " = spirv.IAdd %ebn_" << et << ", %edhw_" << et << " : i32\n"
          << "          spirv.Store \"Function\" %v_tmp_i, %enb_" << et << " : i32\n"
          << "          spirv.Branch ^ednd_" << et << "\n"
          << "        ^ednd_" << et << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n"
          << "        %enb_v_" << et << " = spirv.Load \"Function\" %v_tmp_i : i32\n";
      for (int ms = 0; ms < 8; ++ms) {
        const std::string mt = et + "_m" + std::to_string(ms);
        out << "        %ml_" << mt << " = spirv.IAdd %ep_lh, %c" << (ms * 2) << " : i32\n"
            << "        %mg0_" << mt << " = spirv.IAdd %tile_m0, %ep_m_w : i32\n"
            << "        %mg1_" << mt << " = spirv.IAdd %mg0_" << mt << ", %c" << (r * 16)
            << " : i32\n"
            << "        %mg_" << mt << " = spirv.IAdd %mg1_" << mt << ", %ml_" << mt << " : i32\n"
            << "        %mok_" << mt << " = spirv.ULessThan %mg_" << mt << ", %M_gemm : i32\n"
            << "        spirv.mlir.selection {\n"
            << "          spirv.BranchConditional %mok_" << mt << ", ^em_" << mt << ", ^eme_" << mt
            << "\n"
            << "        ^em_" << mt << ":\n"
            << "          %s0_" << mt << " = spirv.IMul %ml_" << mt << ", %c17 : i32\n"
            << "          %s1_" << mt << " = spirv.IAdd %epi_wb, %s0_" << mt << " : i32\n"
            << "          %si_" << mt << " = spirv.IAdd %s1_" << mt << ", %ep_ln : i32\n"
            << "          %sp_" << mt << " = spirv.AccessChain %shE_base[%si_" << mt << "] : "
            << wgEpi << ", i32 -> " << pWgF32 << "\n"
            << "          %v0_" << mt << " = spirv.Load \"Workgroup\" %sp_" << mt << " : f32\n"
            << "          %va_" << mt << " = spirv.FMul %v0_" << mt << ", %alpha : f32\n"
            << "          %df_" << mt << " = spirv.IMul %mg_" << mt << ", %dst_hw : i32\n"
            << "          %dif_" << mt << " = spirv.IAdd %enb_v_" << et << ", %df_" << mt
            << " : i32\n"
            << "          %dw_" << mt << " = spirv.IMul %mg_" << mt << ", %Ci : i32\n"
            << "          %diw0_" << mt << " = spirv.IAdd %dw_base, %dw_" << mt << " : i32\n"
            << "          %diw_" << mt << " = spirv.IAdd %diw0_" << mt << ", %ng_" << et
            << " : i32\n"
            << "          %di_" << mt << " = spirv.Select %is_wg, %diw_" << mt << ", %dif_" << mt
            << " : i1, i32\n"
            << "          spirv.Store \"Function\" %v_tmp_f, %va_" << mt << " : f32\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %has_beta, ^ebt_" << mt << ", ^ebtd_" << mt
            << "\n"
            << "          ^ebt_" << mt << ":\n"
            << "            %yp_" << mt << " = spirv.AccessChain %b0_i16[%c0, %di_" << mt << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %y16_" << mt << " = spirv.Load \"StorageBuffer\" %yp_" << mt << " : i16\n"
            << "            %yu_" << mt << " = spirv.UConvert %y16_" << mt << " : i16 to i32\n"
            << "            %ys_" << mt << " = spirv.ShiftLeftLogical %yu_" << mt
            << ", %c16 : i32, i32\n"
            << "            %ybf_" << mt << " = spirv.Bitcast %ys_" << mt << " : i32 to f32\n"
            << "            %yh_" << mt << " = spirv.Bitcast %y16_" << mt << " : i16 to f16\n"
            << "            %yfh_" << mt << " = spirv.FConvert %yh_" << mt << " : f16 to f32\n"
            << "            %yf_" << mt << " = spirv.Select %is_bf16, %ybf_" << mt << ", %yfh_"
            << mt << " : i1, f32\n"
            << "            %yb_" << mt << " = spirv.GL.Fma %beta, %yf_" << mt << ", %va_" << mt
            << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %yb_" << mt << " : f32\n"
            << "            spirv.Branch ^ebtd_" << mt << "\n"
            << "          ^ebtd_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          %dob_" << mt << " = spirv.LogicalAnd %is_fwd, %has_bias : i1\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %dob_" << mt << ", ^ebs_" << mt << ", ^ebsd_"
            << mt << "\n"
            << "          ^ebs_" << mt << ":\n"
            << "            %bp_" << mt << " = spirv.AccessChain %b3_i16[%c0, %mg_" << mt << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "            %b16_" << mt << " = spirv.Load \"StorageBuffer\" %bp_" << mt << " : i16\n"
            << "            %bu_" << mt << " = spirv.UConvert %b16_" << mt << " : i16 to i32\n"
            << "            %bs_" << mt << " = spirv.ShiftLeftLogical %bu_" << mt
            << ", %c16 : i32, i32\n"
            << "            %bbf_" << mt << " = spirv.Bitcast %bs_" << mt << " : i32 to f32\n"
            << "            %bh_" << mt << " = spirv.Bitcast %b16_" << mt << " : i16 to f16\n"
            << "            %bfh_" << mt << " = spirv.FConvert %bh_" << mt << " : f16 to f32\n"
            << "            %bf_" << mt << " = spirv.Select %is_bf16, %bbf_" << mt << ", %bfh_"
            << mt << " : i1, f32\n"
            << "            %cv_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n"
            << "            %bv_" << mt << " = spirv.FAdd %cv_" << mt << ", %bf_" << mt << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %bv_" << mt << " : f32\n"
            << "            spirv.Branch ^ebsd_" << mt << "\n"
            << "          ^ebsd_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          %ac_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n"
            << "          %dor_" << mt << " = spirv.LogicalAnd %is_fwd, %do_relu : i1\n"
            << "          %rl_" << mt << " = spirv.GL.FMax %ac_" << mt << ", %z_f : f32\n"
            << "          %a1_" << mt << " = spirv.Select %dor_" << mt << ", %rl_" << mt << ", %ac_"
            << mt << " : i1, f32\n"
            << "          spirv.Store \"Function\" %v_tmp_f, %a1_" << mt << " : f32\n"
            << "          %dos_" << mt << " = spirv.LogicalAnd %is_fwd, %do_silu : i1\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %dos_" << mt << ", ^esl_" << mt << ", ^esld_"
            << mt << "\n"
            << "          ^esl_" << mt << ":\n"
            << "            %nx_" << mt << " = spirv.FNegate %ac_" << mt << " : f32\n"
            << "            %ex_" << mt << " = spirv.GL.Exp %nx_" << mt << " : f32\n"
            << "            %d1_" << mt << " = spirv.FAdd %one_f, %ex_" << mt << " : f32\n"
            << "            %sl_" << mt << " = spirv.FDiv %ac_" << mt << ", %d1_" << mt << " : f32\n"
            << "            spirv.Store \"Function\" %v_tmp_f, %sl_" << mt << " : f32\n"
            << "            spirv.Branch ^esld_" << mt << "\n"
            << "          ^esld_" << mt << ":\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          %af_" << mt << " = spirv.Load \"Function\" %v_tmp_f : f32\n";
        b220::emit_f32_to_bf16_bits(out, mt + "_o", "%af_" + mt, "%bfhi_" + mt);
        out << "          %bfs_" << mt << " = spirv.ShiftRightLogical %bfhi_" << mt
            << ", %c16 : i32, i32\n"
            << "          %bf16_" << mt << " = spirv.UConvert %bfs_" << mt << " : i32 to i16\n"
            << "          %fh_" << mt << " = spirv.FConvert %af_" << mt << " : f32 to f16\n"
            << "          %fh16_" << mt << " = spirv.Bitcast %fh_" << mt << " : f16 to i16\n"
            << "          %o16_" << mt << " = spirv.Select %is_bf16, %bf16_" << mt << ", %fh16_"
            << mt << " : i1, i16\n"
            << "          %op_" << mt << " = spirv.AccessChain %b0_i16[%c0, %di_" << mt << "] : "
            << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "          spirv.Store \"StorageBuffer\" %op_" << mt << ", %o16_" << mt << " : i16\n"
            << "          spirv.Branch ^eme_" << mt << "\n"
            << "        ^eme_" << mt << ":\n"
            << "          spirv.mlir.merge\n"
            << "        }\n";
      }
      out << "        spirv.Branch ^ene_" << et << "\n"
          << "      ^ene_" << et << ":\n"
          << "        spirv.mlir.merge\n"
          << "      }\n";
      if (!(r == 1 && c == 1)) {
        out << "      spirv.ControlBarrier <Subgroup>, <Subgroup>, <AcquireRelease|WorkgroupMemory>\n";
      }
    }
  }
  out << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@shA, @shB, @shEpi, @arg0_i16, @arg1_i16, @arg2_i16, @arg3_i16";
  for (int i = 4; i < 16; ++i) out << ", @arg" << i;
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #246: `metaflux_general_bwd_trig_erf_v2`
//   ABI: 10 params = 4 SSBO (arg0 W, arg1..3 R) + 6 PushConstant (24 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills/atomics/F64/I64.
//   Retires 16 unretired F64 trig/hyperbolic/erf/shrink ops from `general-bwd-elem`:
//     0=erf(a), 1=atan(a), 2=asin(a), 3=acos(a), 4=tan(a), 5=sinh(a), 6=cosh(a),
//     7=asinh(a), 8=acosh(a), 9=atanh(a), 10=log10(a), 11=softshrink_fwd(a,s0),
//     12=hardshrink_fwd(a,s0), 13=shrink_bwd(a,b,s0), 14=atan2(a,b), 15=gelu_tanh_bwd(a,b).
//   Straight-line vector<4xf32> fast paths for `erf` (0), `atan` (1), `log10` (10)!
//   arg4=count, arg5=flags (bits[1:0]=dt, bits[5:2]=op, bit8=vec_ok),
//   arg6=s0_bits, arg7=s1_bits, arg8=dst_off, arg9=src_off.
// =============================================================================
std::string build_b221_bwd_trig_erf_v2_spirv_mlir(const compiler::Kernel& kernel) {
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
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4I32 << "\n";
  }
  for (int i = 4; i < 10; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_a = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_va = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_vb = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_ib = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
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
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %m1_f = spirv.Constant -1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.44269504e+00 : f32\n"
      << "    %nlog2e_f = spirv.Constant -1.44269504e+00 : f32\n"
      << "    %log10_2_f = spirv.Constant 3.01029995e-01 : f32\n"
      << "    %pi_f = spirv.Constant 3.14159274e+00 : f32\n"
      << "    %npi_f = spirv.Constant -3.14159274e+00 : f32\n"
      << "    %pi2_f = spirv.Constant 1.57079637e+00 : f32\n"
      << "    %npi2_f = spirv.Constant -1.57079637e+00 : f32\n"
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
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32
        << "\n";
  }
  const char* const pns[6] = {"count", "flags", "s0_b", "s1_b", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c15 : i32\n"
      << "    %vec_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vec_m, %c0 : i32\n"
      << "    %s0 = spirv.Bitcast %s0_b : i32 to f32\n"
      << "    %op_bit = spirv.ShiftLeftLogical %c1, %op : i32, i32\n"
      // reads_b for ops {13=shrink_bwd, 14=atan2, 15=gelu_tanh_bwd}
      << "    %c_mb = spirv.Constant " << ((1 << 13) | (1 << 14) | (1 << 15)) << " : i32\n"
      << "    %rb0 = spirv.BitwiseAnd %op_bit, %c_mb : i32\n"
      << "    %reads_b = spirv.INotEqual %rb0, %c0 : i32\n"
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
      << "      %vo_d = spirv.ShiftRightLogical %dst_off, %vsh : i32, i32\n"
      << "      %vo_s = spirv.ShiftRightLogical %src_off, %vsh : i32, i32\n"
      << "      %vi_d = spirv.IAdd %vo_d, %gidx : i32\n"
      << "      %vi_s = spirv.IAdd %vo_s, %gidx : i32\n"
      // Straight-line vector<4xf32> fast paths for op 0 (erf), 1 (atan), 10 (log10)!
      << "      %vf32 = spirv.LogicalAnd %do_vec, %dt_f32 : i1\n"
      << "      %is_o0 = spirv.IEqual %op, %c0 : i32\n"
      << "      %is_o1 = spirv.IEqual %op, %c1 : i32\n"
      << "      %is_o10 = spirv.IEqual %op, %c10 : i32\n"
      << "      %fo01 = spirv.LogicalOr %is_o0, %is_o1 : i1\n"
      << "      %fo01a = spirv.LogicalOr %fo01, %is_o10 : i1\n"
      << "      %do_fast = spirv.LogicalAnd %vf32, %fo01a : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_fast, ^tf_go, ^tg_go\n"
      << "      ^tf_go:\n"
      << "        %fp_a = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "        %fv_a = spirv.Load \"StorageBuffer\" %fp_a : vector<4xf32>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_o0, ^tf_erf, ^tf_1a\n"
      << "        ^tf_erf:\n";
  std::string ec[4];
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "fe" + std::to_string(l);
    ec[l] = "%r_" + ls;
    out << "          %x_" << ls << " = spirv.CompositeExtract %fv_a[" << l
        << " : i32] : vector<4xf32>\n";
    b221::emit_erf_f32(out, ls, "%x_" + ls, ec[l]);
  }
  out << "          %ve_o = spirv.CompositeConstruct " << ec[0] << ", " << ec[1] << ", " << ec[2]
      << ", " << ec[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %ep_o = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %ep_o, %ve_o : vector<4xf32>\n"
      << "          spirv.Branch ^tf_d\n"
      << "        ^tf_1a:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_o1, ^tf_atan, ^tf_l10\n"
      << "          ^tf_atan:\n";
  std::string ac[4];
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "fa" + std::to_string(l);
    ac[l] = "%r_" + ls;
    out << "            %x_" << ls << " = spirv.CompositeExtract %fv_a[" << l
        << " : i32] : vector<4xf32>\n"
        << "            %r_" << ls << " = spirv.GL.Atan %x_" << ls << " : f32\n";
  }
  out << "            %va_o = spirv.CompositeConstruct " << ac[0] << ", " << ac[1] << ", " << ac[2]
      << ", " << ac[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %ap_o = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %ap_o, %va_o : vector<4xf32>\n"
      << "            spirv.Branch ^tf_1ad\n"
      << "          ^tf_l10:\n";
  std::string lc[4];
  for (int l = 0; l < 4; ++l) {
    const std::string ls = "fl" + std::to_string(l);
    lc[l] = "%r_" + ls;
    out << "            %x_" << ls << " = spirv.CompositeExtract %fv_a[" << l
        << " : i32] : vector<4xf32>\n"
        << "            %lg_" << ls << " = spirv.GL.Log2 %x_" << ls << " : f32\n"
        << "            %r_" << ls << " = spirv.FMul %lg_" << ls << ", %log10_2_f : f32\n";
  }
  out << "            %vl_o = spirv.CompositeConstruct " << lc[0] << ", " << lc[1] << ", " << lc[2]
      << ", " << lc[3] << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %lp_o = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %lp_o, %vl_o : vector<4xf32>\n"
      << "            spirv.Branch ^tf_1ad\n"
      << "          ^tf_1ad:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^tf_d\n"
      << "        ^tf_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^tall_d\n"
      << "      ^tg_go:\n"
      << "        %sc_s0 = spirv.ShiftLeftLogical %nvec, %vsh : i32, i32\n"
      << "        %g1 = spirv.IAdd %gidx, %c1 : i32\n"
      << "        %sc_s = spirv.Select %vec_ok, %sc_s0, %gidx : i1, i32\n"
      << "        %sc_e = spirv.Select %vec_ok, %count, %g1 : i1, i32\n"
      << "        %l_start = spirv.Select %do_vec, %c0, %sc_s : i1, i32\n"
      << "        %l_end = spirv.Select %do_vec, %vlen, %sc_e : i1, i32\n"
      << "        spirv.Store \"Function\" %v_va, %z_v4 : vector<4xf32>\n"
      << "        spirv.Store \"Function\" %v_vb, %z_v4 : vector<4xf32>\n"
      << "        spirv.Store \"Function\" %v_ia, %z_v4i : vector<4xi32>\n"
      << "        spirv.Store \"Function\" %v_ib, %z_v4i : vector<4xi32>\n"
      << "        spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_w0, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w1, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w2, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_w3, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_vec, ^vld, ^vld_d\n"
      << "        ^vld:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vld32, ^vld16\n"
      << "          ^vld32:\n"
      << "            %p32a = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %x32a = spirv.Load \"StorageBuffer\" %p32a : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %v_va, %x32a : vector<4xf32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %reads_b, ^v32b, ^v32bd\n"
      << "            ^v32b:\n"
      << "              %p32b = spirv.AccessChain %b2_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %x32b = spirv.Load \"StorageBuffer\" %p32b : vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_vb, %x32b : vector<4xf32>\n"
      << "              spirv.Branch ^v32bd\n"
      << "            ^v32bd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vld_td\n"
      << "          ^vld16:\n"
      << "            %p16a = spirv.AccessChain %b1_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %x16a = spirv.Load \"StorageBuffer\" %p16a : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_ia, %x16a : vector<4xi32>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %reads_b, ^v16b, ^v16bd\n"
      << "            ^v16b:\n"
      << "              %p16b = spirv.AccessChain %b2_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %x16b = spirv.Load \"StorageBuffer\" %p16b : vector<4xi32>\n"
      << "              spirv.Store \"Function\" %v_ib, %x16b : vector<4xi32>\n"
      << "              spirv.Branch ^v16bd\n"
      << "            ^v16bd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vld_td\n"
      << "          ^vld_td:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vld_d\n"
      << "        ^vld_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Store \"Function\" %v_i, %l_start : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^lh\n"
      << "        ^lh:\n"
      << "          %li = spirv.Load \"Function\" %v_i : i32\n"
      << "          %llt = spirv.ULessThan %li, %l_end : i32\n"
      << "          spirv.BranchConditional %llt, ^lb, ^le\n"
      << "        ^lb:\n"
      << "          spirv.Store \"Function\" %v_a, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_b, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^fv, ^fs\n"
      << "          ^fv:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fv32, ^fv16\n"
      << "            ^fv32:\n"
      << "              %lva = spirv.Load \"Function\" %v_va : vector<4xf32>\n"
      << "              %lvb = spirv.Load \"Function\" %v_vb : vector<4xf32>\n"
      << "              %ea = spirv.VectorExtractDynamic %lva[%li] : vector<4xf32>, i32\n"
      << "              %eb = spirv.VectorExtractDynamic %lvb[%li] : vector<4xf32>, i32\n"
      << "              spirv.Store \"Function\" %v_a, %ea : f32\n"
      << "              spirv.Store \"Function\" %v_b, %eb : f32\n"
      << "              spirv.Branch ^fvd\n"
      << "            ^fv16:\n"
      << "              %wi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "              %hb = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "              %ih = spirv.INotEqual %hb, %c0 : i32\n"
      << "              %shv = spirv.Select %ih, %c16, %c0 : i1, i32\n"
      << "              %lia = spirv.Load \"Function\" %v_ia : vector<4xi32>\n"
      << "              %lib = spirv.Load \"Function\" %v_ib : vector<4xi32>\n"
      << "              %wa = spirv.VectorExtractDynamic %lia[%wi] : vector<4xi32>, i32\n"
      << "              %wbe = spirv.VectorExtractDynamic %lib[%wi] : vector<4xi32>, i32\n"
      << "              %ha = spirv.ShiftRightLogical %wa, %shv : i32, i32\n"
      << "              %hb2 = spirv.ShiftRightLogical %wbe, %shv : i32, i32\n"
      << "              %ha16 = spirv.UConvert %ha : i32 to i16\n"
      << "              %hb16 = spirv.UConvert %hb2 : i32 to i16\n"
      << "              %bfa0 = spirv.ShiftLeftLogical %ha, %c16 : i32, i32\n"
      << "              %bfb0 = spirv.ShiftLeftLogical %hb2, %c16 : i32, i32\n"
      << "              %bfa = spirv.Bitcast %bfa0 : i32 to f32\n"
      << "              %bfb = spirv.Bitcast %bfb0 : i32 to f32\n"
      << "              %fha = spirv.Bitcast %ha16 : i16 to f16\n"
      << "              %fhb = spirv.Bitcast %hb16 : i16 to f16\n"
      << "              %fa = spirv.FConvert %fha : f16 to f32\n"
      << "              %fb = spirv.FConvert %fhb : f16 to f32\n"
      << "              %sa = spirv.Select %dt_bf, %bfa, %fa : i1, f32\n"
      << "              %sb = spirv.Select %dt_bf, %bfb, %fb : i1, f32\n"
      << "              spirv.Store \"Function\" %v_a, %sa : f32\n"
      << "              spirv.Store \"Function\" %v_b, %sb : f32\n"
      << "              spirv.Branch ^fvd\n"
      << "            ^fvd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fd\n"
      << "          ^fs:\n"
      << "            %sidx = spirv.IAdd %src_off, %li : i32\n";
  b220::emit_load_f32_dyn_dt(out, "tsa", "%b1_f32", "%b1_i16", "%sidx", "%dt_f32", "%dt_bf", "%v_a");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %reads_b, ^fsb, ^fsbd\n"
      << "            ^fsb:\n";
  b220::emit_load_f32_dyn_dt(out, "tsb", "%b2_f32", "%b2_i16", "%sidx", "%dt_f32", "%dt_bf", "%v_b");
  out << "              spirv.Branch ^fsbd\n"
      << "            ^fsbd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fd\n"
      << "          ^fd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %av = spirv.Load \"Function\" %v_a : f32\n"
      << "          %bv = spirv.Load \"Function\" %v_b : f32\n"
      << "          spirv.Store \"Function\" %v_r, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.Switch %op : i32, [\n"
      << "              default: ^sw_d";
  for (int k = 0; k < 16; ++k) out << ",\n              " << k << ": ^op" << k;
  out << "\n            ]\n"
      << "          ^op0:\n";
  b221::emit_erf_f32(out, "sw0", "%av", "%r_sw0");
  out << "            spirv.Store \"Function\" %v_r, %r_sw0 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op1:\n"
      << "            %r_sw1 = spirv.GL.Atan %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw1 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op2:\n"  // asin(a) = atan(a / sqrt((1-|a|)*(1+|a|)))
      << "            %as_ax = spirv.GL.FAbs %av : f32\n"
      << "            %as_1m = spirv.FSub %one_f, %as_ax : f32\n"
      << "            %as_1p = spirv.FAdd %one_f, %as_ax : f32\n"
      << "            %as_pr = spirv.FMul %as_1m, %as_1p : f32\n"
      << "            %as_sq = spirv.GL.Sqrt %as_pr : f32\n"
      << "            %as_eq1 = spirv.FOrdEqual %as_ax, %one_f : f32\n"
      << "            %as_gt1 = spirv.FOrdGreaterThan %as_ax, %one_f : f32\n"
      << "            %as_rt = spirv.FDiv %as_ax, %as_sq : f32\n";
  b221::emit_atan_f32(out, "sw2", "%as_rt", "%as_at");
  out << "            %as_v0 = spirv.Select %as_eq1, %pi2_f, %as_at : i1, f32\n"
      << "            %as_neg = spirv.FOrdLessThan %av, %z_f : f32\n"
      << "            %as_nv = spirv.FNegate %as_v0 : f32\n"
      << "            %as_sv = spirv.Select %as_neg, %as_nv, %as_v0 : i1, f32\n"
      << "            %as_nan = spirv.FDiv %z_f, %z_f : f32\n"
      << "            %as_r = spirv.Select %as_gt1, %as_nan, %as_sv : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %as_r : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op3:\n"  // acos(a) = pi/2 - asin(a) (exact near +-1 via 2*atan(sqrt((1-a)/(1+a))))
      << "            %ac_ax = spirv.GL.FAbs %av : f32\n"
      << "            %ac_1m = spirv.FSub %one_f, %av : f32\n"
      << "            %ac_1p = spirv.FAdd %one_f, %av : f32\n"
      << "            %ac_gt1 = spirv.FOrdGreaterThan %ac_ax, %one_f : f32\n"
      << "            %ac_em1 = spirv.FOrdEqual %av, %m1_f : f32\n"
      << "            %ac_ep1 = spirv.FOrdEqual %av, %one_f : f32\n"
      << "            %ac_q = spirv.FDiv %ac_1m, %ac_1p : f32\n"
      << "            %ac_sq = spirv.GL.Sqrt %ac_q : f32\n";
  b221::emit_atan_f32(out, "sw3", "%ac_sq", "%ac_at");
  out << "            %ac_v0 = spirv.FMul %two_f, %ac_at : f32\n"
      << "            %ac_v1 = spirv.Select %ac_ep1, %z_f, %ac_v0 : i1, f32\n"
      << "            %ac_v2 = spirv.Select %ac_em1, %pi_f, %ac_v1 : i1, f32\n"
      << "            %ac_nan = spirv.FDiv %z_f, %z_f : f32\n"
      << "            %ac_r = spirv.Select %ac_gt1, %ac_nan, %ac_v2 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %ac_r : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op4:\n"
      << "            %r_sw4 = spirv.GL.Tan %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw4 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op5:\n"
      << "            %r_sw5 = spirv.GL.Sinh %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw5 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op6:\n"
      << "            %r_sw6 = spirv.GL.Cosh %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw6 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op7:\n"
      << "            %r_sw7 = spirv.GL.Asinh %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw7 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op8:\n"
      << "            %r_sw8 = spirv.GL.Acosh %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw8 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op9:\n"
      << "            %r_sw9 = spirv.GL.Atanh %av : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw9 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op10:\n"
      << "            %l2_sw10 = spirv.GL.Log2 %av : f32\n"
      << "            %r_sw10 = spirv.FMul %l2_sw10, %log10_2_f : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw10 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op11:\n"  // softshrink_fwd(a, s0)
      << "            %ns0_11 = spirv.FNegate %s0 : f32\n"
      << "            %gt_11 = spirv.FOrdGreaterThan %av, %s0 : f32\n"
      << "            %lt_11 = spirv.FOrdLessThan %av, %ns0_11 : f32\n"
      << "            %nan_11 = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %p_11 = spirv.FSub %av, %s0 : f32\n"
      << "            %n_11 = spirv.FAdd %av, %s0 : f32\n"
      << "            %s0_11 = spirv.Select %lt_11, %n_11, %z_f : i1, f32\n"
      << "            %s1_11 = spirv.Select %gt_11, %p_11, %s0_11 : i1, f32\n"
      << "            %r_sw11 = spirv.Select %nan_11, %av, %s1_11 : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw11 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op12:\n"  // hardshrink_fwd(a, s0)
      << "            %ns0_12 = spirv.FNegate %s0 : f32\n"
      << "            %ge_12 = spirv.FOrdGreaterThanEqual %av, %ns0_12 : f32\n"
      << "            %le_12 = spirv.FOrdLessThanEqual %av, %s0 : f32\n"
      << "            %in_12 = spirv.LogicalAnd %ge_12, %le_12 : i1\n"
      << "            %r_sw12 = spirv.Select %in_12, %z_f, %av : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw12 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op13:\n"  // shrink_bwd(a=dy, b=x, s0=lambd)
      << "            %ns0_13 = spirv.FNegate %s0 : f32\n"
      << "            %ge_13 = spirv.FOrdGreaterThanEqual %bv, %ns0_13 : f32\n"
      << "            %le_13 = spirv.FOrdLessThanEqual %bv, %s0 : f32\n"
      << "            %in_13 = spirv.LogicalAnd %ge_13, %le_13 : i1\n"
      << "            %r_sw13 = spirv.Select %in_13, %z_f, %av : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw13 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op14:\n"  // atan2(a=y, b=x) via spirv.GL.Atan (no GLSL Atan2 op in MLIR spirv.GL)
      << "            %a2_ay = spirv.GL.FAbs %av : f32\n"
      << "            %a2_ax = spirv.GL.FAbs %bv : f32\n"
      << "            %a2_yb = spirv.Bitcast %av : f32 to i32\n"
      << "            %a2_xb = spirv.Bitcast %bv : f32 to i32\n"
      << "            %a2_ys = spirv.BitwiseAnd %a2_yb, %c_sign : i32\n"
      << "            %a2_xs = spirv.BitwiseAnd %a2_xb, %c_sign : i32\n"
      << "            %a2_yn = spirv.INotEqual %a2_ys, %c0 : i32\n"
      << "            %a2_xn = spirv.INotEqual %a2_xs, %c0 : i32\n"
      << "            %a2_yz = spirv.FOrdEqual %av, %z_f : f32\n"
      << "            %a2_xz = spirv.FOrdEqual %bv, %z_f : f32\n"
      << "            %a2_bz = spirv.LogicalAnd %a2_yz, %a2_xz : i1\n"
      << "            %a2_gt = spirv.FOrdGreaterThan %a2_ay, %a2_ax : f32\n"
      << "            %a2_xsf = spirv.Select %a2_xz, %one_f, %bv : i1, f32\n"
      << "            %a2_ysf = spirv.Select %a2_yz, %one_f, %av : i1, f32\n"
      << "            %a2_q1 = spirv.FDiv %av, %a2_xsf : f32\n"
      << "            %a2_t1 = spirv.GL.Atan %a2_q1 : f32\n"
      << "            %a2_t1p = spirv.FAdd %a2_t1, %pi_f : f32\n"
      << "            %a2_t1m = spirv.FSub %a2_t1, %pi_f : f32\n"
      << "            %a2_t1n = spirv.Select %a2_yn, %a2_t1m, %a2_t1p : i1, f32\n"
      << "            %a2_rle = spirv.Select %a2_xn, %a2_t1n, %a2_t1 : i1, f32\n"
      << "            %a2_q2 = spirv.FDiv %bv, %a2_ysf : f32\n"
      << "            %a2_t2 = spirv.GL.Atan %a2_q2 : f32\n"
      << "            %a2_r2p = spirv.FSub %pi2_f, %a2_t2 : f32\n"
      << "            %a2_r2n = spirv.FSub %npi2_f, %a2_t2 : f32\n"
      << "            %a2_rgt = spirv.Select %a2_yn, %a2_r2n, %a2_r2p : i1, f32\n"
      << "            %a2_rnz = spirv.Select %a2_gt, %a2_rgt, %a2_rle : i1, f32\n"
      << "            %a2_zpi = spirv.Select %a2_yn, %npi_f, %pi_f : i1, f32\n"
      << "            %a2_rz = spirv.Select %a2_xn, %a2_zpi, %av : i1, f32\n"
      << "            %a2_rok = spirv.Select %a2_bz, %a2_rz, %a2_rnz : i1, f32\n"
      << "            %a2_an = spirv.FUnordNotEqual %av, %av : f32\n"
      << "            %a2_bn = spirv.FUnordNotEqual %bv, %bv : f32\n"
      << "            %a2_anyn = spirv.LogicalOr %a2_an, %a2_bn : i1\n"
      << "            %a2_nv = spirv.FAdd %av, %bv : f32\n"
      << "            %r_sw14 = spirv.Select %a2_anyn, %a2_nv, %a2_rok : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw14 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^op15:\n"  // gelu_tanh_bwd(a=dy, b=x)
      << "            %gt_k0 = spirv.Constant 7.97884583e-01 : f32\n"
      << "            %gt_k1 = spirv.Constant 4.47150022e-02 : f32\n"
      << "            %gt_k2 = spirv.Constant 1.07032227e-01 : f32\n"
      << "            %gt_x2 = spirv.FMul %bv, %bv : f32\n"
      << "            %gt_x3 = spirv.FMul %gt_x2, %bv : f32\n"
      << "            %gt_in = spirv.GL.Fma %gt_k1, %gt_x3, %bv : f32\n"
      << "            %gt_u = spirv.FMul %gt_k0, %gt_in : f32\n"
      << "            %gt_t = spirv.GL.Tanh %gt_u : f32\n"
      << "            %gt_dt = spirv.GL.Fma %gt_t, %gt_t, %m1_f : f32\n"
      << "            %gt_sech = spirv.FNegate %gt_dt : f32\n"
      << "            %gt_du = spirv.GL.Fma %gt_k2, %gt_x2, %gt_k0 : f32\n"
      << "            %gt_p0 = spirv.GL.Fma %gt_t, %half_f, %half_f : f32\n"
      << "            %gt_p1 = spirv.FMul %bv, %gt_sech : f32\n"
      << "            %gt_p2 = spirv.FMul %half_f, %gt_du : f32\n"
      << "            %gt_g = spirv.GL.Fma %gt_p1, %gt_p2, %gt_p0 : f32\n"
      << "            %r_sw15 = spirv.FMul %av, %gt_g : f32\n"
      << "            spirv.Store \"Function\" %v_r, %r_sw15 : f32\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^sw_d:\n"
      << "            spirv.Branch ^sw_e\n"
      << "          ^sw_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %res = spirv.Load \"Function\" %v_r : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_vec, ^sv, ^ss\n"
      << "          ^sv:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^sv32, ^sv16\n"
      << "            ^sv32:\n"
      << "              %eq0 = spirv.IEqual %li, %c0 : i32\n"
      << "              %eq1 = spirv.IEqual %li, %c1 : i32\n"
      << "              %eq2 = spirv.IEqual %li, %c2 : i32\n"
      << "              %eq3 = spirv.IEqual %li, %c3 : i32\n"
      << "              %oo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "              %oo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "              %oo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "              %oo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "              %no0 = spirv.Select %eq0, %res, %oo0 : i1, f32\n"
      << "              %no1 = spirv.Select %eq1, %res, %oo1 : i1, f32\n"
      << "              %no2 = spirv.Select %eq2, %res, %oo2 : i1, f32\n"
      << "              %no3 = spirv.Select %eq3, %res, %oo3 : i1, f32\n"
      << "              spirv.Store \"Function\" %v_o0, %no0 : f32\n"
      << "              spirv.Store \"Function\" %v_o1, %no1 : f32\n"
      << "              spirv.Store \"Function\" %v_o2, %no2 : f32\n"
      << "              spirv.Store \"Function\" %v_o3, %no3 : f32\n"
      << "              spirv.Branch ^svd\n"
      << "            ^sv16:\n";
  b216::emit_f32_to_i16(out, "tvbf", 1, "%res", "%pbf16");
  b216::emit_f32_to_i16(out, "tvfh", 2, "%res", "%pfh16");
  out << "              %p16 = spirv.Select %dt_bf, %pbf16, %pfh16 : i1, i16\n"
      << "              %p32 = spirv.UConvert %p16 : i16 to i32\n"
      << "              %pwi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "              %phi = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "              %pish = spirv.INotEqual %phi, %c0 : i32\n"
      << "              %pshv = spirv.Select %pish, %c16, %c0 : i1, i32\n"
      << "              %pbit = spirv.ShiftLeftLogical %p32, %pshv : i32, i32\n"
      << "              %wq0 = spirv.IEqual %pwi, %c0 : i32\n"
      << "              %wq1 = spirv.IEqual %pwi, %c1 : i32\n"
      << "              %wq2 = spirv.IEqual %pwi, %c2 : i32\n"
      << "              %wq3 = spirv.IEqual %pwi, %c3 : i32\n"
      << "              %ow0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "              %ow1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "              %ow2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "              %ow3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "              %nw0a = spirv.BitwiseOr %ow0, %pbit : i32\n"
      << "              %nw1a = spirv.BitwiseOr %ow1, %pbit : i32\n"
      << "              %nw2a = spirv.BitwiseOr %ow2, %pbit : i32\n"
      << "              %nw3a = spirv.BitwiseOr %ow3, %pbit : i32\n"
      << "              %nw0 = spirv.Select %wq0, %nw0a, %ow0 : i1, i32\n"
      << "              %nw1 = spirv.Select %wq1, %nw1a, %ow1 : i1, i32\n"
      << "              %nw2 = spirv.Select %wq2, %nw2a, %ow2 : i1, i32\n"
      << "              %nw3 = spirv.Select %wq3, %nw3a, %ow3 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_w0, %nw0 : i32\n"
      << "              spirv.Store \"Function\" %v_w1, %nw1 : i32\n"
      << "              spirv.Store \"Function\" %v_w2, %nw2 : i32\n"
      << "              spirv.Store \"Function\" %v_w3, %nw3 : i32\n"
      << "              spirv.Branch ^svd\n"
      << "            ^svd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sd\n"
      << "          ^ss:\n"
      << "            %didx = spirv.IAdd %dst_off, %li : i32\n";
  b220::emit_store_f32_dyn_dt(out, "tso", "%b0_f32", "%b0_i16", "%didx", "%res", "%dt_f32",
                              "%dt_bf");
  out << "            spirv.Branch ^sd\n"
      << "          ^sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %lin = spirv.IAdd %li, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_i, %lin : i32\n"
      << "          spirv.Branch ^lh\n"
      << "        ^le:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_vec, ^vst, ^vstd\n"
      << "        ^vst:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vst32, ^vst16\n"
      << "          ^vst32:\n"
      << "            %fo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "            %fo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "            %fo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "            %fo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "            %vo4 = spirv.CompositeConstruct %fo0, %fo1, %fo2, %fo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %dp4 = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp4, %vo4 : vector<4xf32>\n"
      << "            spirv.Branch ^vst_td\n"
      << "          ^vst16:\n"
      << "            %fw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "            %fw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "            %fw2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "            %fw3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "            %vw4 = spirv.CompositeConstruct %fw0, %fw1, %fw2, %fw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %dp8 = spirv.AccessChain %b0_v4i[%c0, %vi_d] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp8, %vw4 : vector<4xi32>\n"
      << "            spirv.Branch ^vst_td\n"
      << "          ^vst_td:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vstd\n"
      << "        ^vstd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^tall_d\n"
      << "      ^tall_d:\n"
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

// =============================================================================
// #247: `metaflux_general_bwd_bessel_gamma_v2`
//   ABI: 10 params = 4 SSBO (arg0 W, arg1..3 R) + 6 PushConstant (24 B),
//        0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills/atomics/F64/I64.
//   Retires 12 heavy F64 special functions from `general-bwd-elem` in pure FP32:
//     0=lgamma, 1=digamma, 2=i0, 3=i0e, 4=i1, 5=i1e,
//     6=bessel_j0, 7=bessel_j1, 8=spherical_bessel_j0,
//     9=ndtri, 10=log_ndtr, 11=modified_bessel_k0.
//   arg4=count, arg5=flags (bits[1:0]=dt, bits[5:2]=op, bit8=vec_ok),
//   arg6=s0_bits, arg7=s1_bits, arg8=dst_off, arg9=src_off.
// =============================================================================
std::string build_b221_bwd_bessel_gamma_v2_spirv_mlir(const compiler::Kernel& kernel) {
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
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4I32 << "\n";
  }
  for (int i = 4; i < 10; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_a = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_va = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_ia = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %log2e_f = spirv.Constant 1.44269504e+00 : f32\n"
      << "    %nlog2e_f = spirv.Constant -1.44269504e+00 : f32\n"
      << "    %pi_f = spirv.Constant 3.14159274e+00 : f32\n"
      << "    %lnpi_f = spirv.Constant 1.14472985e+00 : f32\n"
      << "    %lnsq2pi_f = spirv.Constant 9.18938518e-01 : f32\n"
      << "    %inv_sq2_f = spirv.Constant 7.07106769e-01 : f32\n"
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
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n"
        << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b216::kSbV4F32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32
        << "\n";
  }
  const char* const pns[6] = {"count", "flags", "s0_b", "s1_b", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  auto fmt_f32 = [](double v) -> std::string {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.8e", static_cast<double>(static_cast<float>(v)));
    return std::string(buf);
  };
  auto emit_horner = [&](const std::string& pfx, const std::string& x,
                         const std::vector<double>& coeffs_hi_to_lo, const std::string& out_s) {
    std::string cur = "%" + pfx + "_c0";
    out << "            " << cur << " = spirv.Constant " << fmt_f32(coeffs_hi_to_lo[0]) << " : f32\n";
    for (std::size_t k = 1U; k < coeffs_hi_to_lo.size(); ++k) {
      const std::string ck = "%" + pfx + "_c" + std::to_string(k);
      const std::string nxt = (k + 1U == coeffs_hi_to_lo.size()) ? out_s : ("%" + pfx + "_h" + std::to_string(k));
      out << "            " << ck << " = spirv.Constant " << fmt_f32(coeffs_hi_to_lo[k]) << " : f32\n"
          << "            " << nxt << " = spirv.GL.Fma " << cur << ", " << x << ", " << ck
          << " : f32\n";
      cur = nxt;
    }
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c15 : i32\n"
      << "    %vec_m = spirv.BitwiseAnd %flags, %c256 : i32\n"
      << "    %vec_ok = spirv.INotEqual %vec_m, %c0 : i32\n"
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
      << "      spirv.Store \"Function\" %v_va, %z_v4 : vector<4xf32>\n"
      << "      spirv.Store \"Function\" %v_ia, %z_v4i : vector<4xi32>\n"
      << "      spirv.Store \"Function\" %v_o0, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o1, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_o3, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_w0, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w1, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w2, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_w3, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_vec, ^vld, ^vld_d\n"
      << "      ^vld:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vld32, ^vld16\n"
      << "        ^vld32:\n"
      << "          %p32a = spirv.AccessChain %b1_v4f[%c0, %vi_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %x32a = spirv.Load \"StorageBuffer\" %p32a : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %v_va, %x32a : vector<4xf32>\n"
      << "          spirv.Branch ^vld_td\n"
      << "        ^vld16:\n"
      << "          %p16a = spirv.AccessChain %b1_v4i[%c0, %vi_s] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %x16a = spirv.Load \"StorageBuffer\" %p16a : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_ia, %x16a : vector<4xi32>\n"
      << "          spirv.Branch ^vld_td\n"
      << "        ^vld_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vld_d\n"
      << "      ^vld_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Store \"Function\" %v_i, %l_start : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^lh\n"
      << "      ^lh:\n"
      << "        %li = spirv.Load \"Function\" %v_i : i32\n"
      << "        %llt = spirv.ULessThan %li, %l_end : i32\n"
      << "        spirv.BranchConditional %llt, ^lb, ^le\n"
      << "      ^lb:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_vec, ^fv, ^fs\n"
      << "        ^fv:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^fv32, ^fv16\n"
      << "          ^fv32:\n"
      << "            %lva = spirv.Load \"Function\" %v_va : vector<4xf32>\n"
      << "            %ea = spirv.VectorExtractDynamic %lva[%li] : vector<4xf32>, i32\n"
      << "            spirv.Store \"Function\" %v_a, %ea : f32\n"
      << "            spirv.Branch ^fvd\n"
      << "          ^fv16:\n"
      << "            %wi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "            %hb = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "            %ih = spirv.INotEqual %hb, %c0 : i32\n"
      << "            %shv = spirv.Select %ih, %c16, %c0 : i1, i32\n"
      << "            %lia = spirv.Load \"Function\" %v_ia : vector<4xi32>\n"
      << "            %wa = spirv.VectorExtractDynamic %lia[%wi] : vector<4xi32>, i32\n"
      << "            %ha = spirv.ShiftRightLogical %wa, %shv : i32, i32\n"
      << "            %ha16 = spirv.UConvert %ha : i32 to i16\n"
      << "            %bfa0 = spirv.ShiftLeftLogical %ha, %c16 : i32, i32\n"
      << "            %bfa = spirv.Bitcast %bfa0 : i32 to f32\n"
      << "            %fha = spirv.Bitcast %ha16 : i16 to f16\n"
      << "            %fa = spirv.FConvert %fha : f16 to f32\n"
      << "            %sa = spirv.Select %dt_bf, %bfa, %fa : i1, f32\n"
      << "            spirv.Store \"Function\" %v_a, %sa : f32\n"
      << "            spirv.Branch ^fvd\n"
      << "          ^fvd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fd\n"
      << "        ^fs:\n"
      << "          %sidx = spirv.IAdd %src_off, %li : i32\n";
  b220::emit_load_f32_dyn_dt(out, "bsa", "%b1_f32", "%b1_i16", "%sidx", "%dt_f32", "%dt_bf", "%v_a");
  out << "          spirv.Branch ^fd\n"
      << "        ^fd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %av = spirv.Load \"Function\" %v_a : f32\n"
      << "        spirv.Store \"Function\" %v_r, %z_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.Switch %op : i32, [\n"
      << "            default: ^sw_d";
  for (int k = 0; k < 12; ++k) out << ",\n            " << k << ": ^op" << k;
  out << "\n          ]\n"
      // op 0: lgamma(x) — Lanczos g=7, N=9 + reflection x < 0.5 (pure FP32, 0 F64!)
      << "        ^op0:\n"
      << "          %lg_refl = spirv.FOrdLessThan %av, %half_f : f32\n"
      << "          %lg_1mx = spirv.FSub %one_f, %av : f32\n"
      << "          %lg_xm1 = spirv.FSub %av, %one_f : f32\n"
      << "          %lg_z = spirv.Select %lg_refl, %lg_1mx, %av : i1, f32\n"
      << "          %lg_zm1 = spirv.FSub %lg_z, %one_f : f32\n";
  {
    const double lc[9] = {0.99999999999980993, 676.5203681218851, -1259.1392167224028,
                          771.32342877765313, -176.61502916214059, 12.507343278686905,
                          -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7};
    out << "          %lg_ac0 = spirv.Constant " << fmt_f32(lc[0]) << " : f32\n";
    std::string acc = "%lg_ac0";
    for (int k = 1; k < 9; ++k) {
      out << "          %lg_ck" << k << " = spirv.Constant " << fmt_f32(lc[k]) << " : f32\n"
          << "          %lg_dk" << k << " = spirv.Constant " << fmt_f32(static_cast<double>(k))
          << " : f32\n"
          << "          %lg_dn" << k << " = spirv.FAdd %lg_zm1, %lg_dk" << k << " : f32\n"
          << "          %lg_q" << k << " = spirv.FDiv %lg_ck" << k << ", %lg_dn" << k << " : f32\n"
          << "          %lg_a" << k << " = spirv.FAdd " << acc << ", %lg_q" << k << " : f32\n";
      acc = "%lg_a" + std::to_string(k);
    }
    out << "          %lg_g75 = spirv.Constant 7.5 : f32\n"
        << "          %lg_t = spirv.FAdd %lg_zm1, %lg_g75 : f32\n"
        << "          %lg_p5 = spirv.FAdd %lg_zm1, %half_f : f32\n"
        << "          %lg_lt = spirv.GL.Log %lg_t : f32\n"
        << "          %lg_la = spirv.GL.Log " << acc << " : f32\n"
        << "          %lg_m0 = spirv.GL.Fma %lg_p5, %lg_lt, %lnsq2pi_f : f32\n"
        << "          %lg_m1 = spirv.FSub %lg_m0, %lg_t : f32\n"
        << "          %lg_pos = spirv.FAdd %lg_m1, %lg_la : f32\n"
        << "          %lg_px = spirv.GL.RoundEven %av : f32\n"
        << "          %lg_frac = spirv.FSub %av, %lg_px : f32\n"
        << "          %lg_pf = spirv.FMul %lg_frac, %pi_f : f32\n"
        << "          %lg_sp = spirv.GL.Sin %lg_pf : f32\n"
        << "          %lg_asp = spirv.GL.FAbs %lg_sp : f32\n"
        << "          %lg_isz = spirv.FOrdEqual %lg_asp, %z_f : f32\n"
        << "          %lg_sf = spirv.Select %lg_isz, %one_f, %lg_asp : i1, f32\n"
        << "          %lg_ls = spirv.GL.Log %lg_sf : f32\n"
        << "          %lg_r0 = spirv.FSub %lnpi_f, %lg_ls : f32\n"
        << "          %lg_r1 = spirv.FSub %lg_r0, %lg_pos : f32\n"
        << "          %lg_r2 = spirv.Select %lg_isz, %pinf_f, %lg_r1 : i1, f32\n"
        << "          %lg_out = spirv.Select %lg_refl, %lg_r2, %lg_pos : i1, f32\n"
        << "          spirv.Store \"Function\" %v_r, %lg_out : f32\n"
        << "          spirv.Branch ^sw_e\n";
  }
  // op 1: digamma(x) — shift loop to x >= 6 + asymptotic Bernoulli series + reflection!
  out << "        ^op1:\n"
      << "          %dg_refl = spirv.FOrdLessThan %av, %half_f : f32\n"
      << "          %dg_1mx = spirv.FSub %one_f, %av : f32\n"
      << "          %dg_x0 = spirv.Select %dg_refl, %dg_1mx, %av : i1, f32\n"
      << "          spirv.Store \"Function\" %v_x, %dg_x0 : f32\n"
      << "          spirv.Store \"Function\" %v_r, %z_f : f32\n"
      << "          %dg_c6 = spirv.Constant 6.0 : f32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^dgh\n"
      << "          ^dgh:\n"
      << "            %dg_cx = spirv.Load \"Function\" %v_x : f32\n"
      << "            %dg_lt = spirv.FOrdLessThan %dg_cx, %dg_c6 : f32\n"
      << "            spirv.BranchConditional %dg_lt, ^dgb, ^dge\n"
      << "          ^dgb:\n"
      << "            %dg_inv = spirv.FDiv %one_f, %dg_cx : f32\n"
      << "            %dg_cr = spirv.Load \"Function\" %v_r : f32\n"
      << "            %dg_nr = spirv.FSub %dg_cr, %dg_inv : f32\n"
      << "            %dg_nx = spirv.FAdd %dg_cx, %one_f : f32\n"
      << "            spirv.Store \"Function\" %v_r, %dg_nr : f32\n"
      << "            spirv.Store \"Function\" %v_x, %dg_nx : f32\n"
      << "            spirv.Branch ^dgh\n"
      << "          ^dge:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %dg_fx = spirv.Load \"Function\" %v_x : f32\n"
      << "          %dg_fr = spirv.Load \"Function\" %v_r : f32\n"
      << "          %dg_r1 = spirv.FDiv %one_f, %dg_fx : f32\n"
      << "          %dg_r2 = spirv.FMul %dg_r1, %dg_r1 : f32\n"
      << "          %dg_lx = spirv.GL.Log %dg_fx : f32\n";
  emit_horner("dgp", "%dg_r2", {0.00416666667, -0.00396825397, 0.00833333333, -0.0833333333}, "%dg_pl");
  out << "          %dg_l0 = spirv.FMul %dg_r1, %half_f : f32\n"
      << "          %dg_a0 = spirv.FSub %dg_lx, %dg_l0 : f32\n"
      << "          %dg_a1 = spirv.FAdd %dg_a0, %dg_fr : f32\n"
      << "          %dg_pos = spirv.GL.Fma %dg_r2, %dg_pl, %dg_a1 : f32\n"
      << "          %dg_rd = spirv.GL.RoundEven %av : f32\n"
      << "          %dg_ff = spirv.FSub %av, %dg_rd : f32\n"
      << "          %dg_pf = spirv.FMul %dg_ff, %pi_f : f32\n"
      << "          %dg_cs = spirv.GL.Cos %dg_pf : f32\n"
      << "          %dg_sn = spirv.GL.Sin %dg_pf : f32\n"
      << "          %dg_ct = spirv.FDiv %dg_cs, %dg_sn : f32\n"
      << "          %dg_pc = spirv.FMul %pi_f, %dg_ct : f32\n"
      << "          %dg_neg = spirv.FSub %dg_pos, %dg_pc : f32\n"
      << "          %dg_out = spirv.Select %dg_refl, %dg_neg, %dg_pos : i1, f32\n"
      << "          spirv.Store \"Function\" %v_r, %dg_out : f32\n"
      << "          spirv.Branch ^sw_e\n";
  // op 2 (i0) & op 3 (i0e) — A&S 9.8.1 / 9.8.2
  auto emit_i0_body = [&](const std::string& t, bool scaled) {
    out << "          %i0a_" << t << " = spirv.GL.FAbs %av : f32\n"
        << "          %i0t_" << t << " = spirv.Constant 3.75 : f32\n"
        << "          %i0s_" << t << " = spirv.FOrdLessThanEqual %i0a_" << t << ", %i0t_" << t << " : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %i0s_" << t << ", ^i0l_" << t << ", ^i0h_" << t << "\n"
        << "          ^i0l_" << t << ":\n"
        << "            %i0u_" << t << " = spirv.FDiv %i0a_" << t << ", %i0t_" << t << " : f32\n"
        << "            %i0y_" << t << " = spirv.FMul %i0u_" << t << ", %i0u_" << t << " : f32\n";
    emit_horner("i0p" + t, "%i0y_" + t,
                {0.0045813, 0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229, 1.0},
                "%i0lv_" + t);
    if (scaled) {
      out << "            %i0ew_" << t << " = spirv.FMul %i0a_" << t << ", %nlog2e_f : f32\n"
          << "            %i0ex_" << t << " = spirv.GL.Exp2 %i0ew_" << t << " : f32\n"
          << "            %i0ls_" << t << " = spirv.FMul %i0lv_" << t << ", %i0ex_" << t << " : f32\n"
          << "            spirv.Store \"Function\" %v_r, %i0ls_" << t << " : f32\n";
    } else {
      out << "            spirv.Store \"Function\" %v_r, %i0lv_" << t << " : f32\n";
    }
    out << "            spirv.Branch ^i0d_" << t << "\n"
        << "          ^i0h_" << t << ":\n"
        << "            %i0v_" << t << " = spirv.FDiv %i0t_" << t << ", %i0a_" << t << " : f32\n";
    emit_horner("i0q" + t, "%i0v_" + t,
                {0.00392377, -0.01647633, 0.02635537, -0.02057706, 0.00916281, -0.00157565,
                 0.00225319, 0.01328592, 0.39894228},
                "%i0hv_" + t);
    out << "            %i0sq_" << t << " = spirv.GL.InverseSqrt %i0a_" << t << " : f32\n"
        << "            %i0sc_" << t << " = spirv.FMul %i0hv_" << t << ", %i0sq_" << t << " : f32\n";
    if (scaled) {
      out << "            spirv.Store \"Function\" %v_r, %i0sc_" << t << " : f32\n";
    } else {
      out << "            %i0w_" << t << " = spirv.FMul %i0a_" << t << ", %log2e_f : f32\n"
          << "            %i0e_" << t << " = spirv.GL.Exp2 %i0w_" << t << " : f32\n"
          << "            %i0o_" << t << " = spirv.FMul %i0sc_" << t << ", %i0e_" << t << " : f32\n"
          << "            spirv.Store \"Function\" %v_r, %i0o_" << t << " : f32\n";
    }
    out << "            spirv.Branch ^i0d_" << t << "\n"
        << "          ^i0d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^sw_e\n";
  };
  out << "        ^op2:\n";
  emit_i0_body("u", false);
  out << "        ^op3:\n";
  emit_i0_body("s", true);
  // op 4 (i1) & op 5 (i1e) — A&S 9.8.3 / 9.8.4
  auto emit_i1_body = [&](const std::string& t, bool scaled) {
    out << "          %i1a_" << t << " = spirv.GL.FAbs %av : f32\n"
        << "          %i1n_" << t << " = spirv.FOrdLessThan %av, %z_f : f32\n"
        << "          %i1t_" << t << " = spirv.Constant 3.75 : f32\n"
        << "          %i1s_" << t << " = spirv.FOrdLessThanEqual %i1a_" << t << ", %i1t_" << t << " : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %i1s_" << t << ", ^i1l_" << t << ", ^i1h_" << t << "\n"
        << "          ^i1l_" << t << ":\n"
        << "            %i1u_" << t << " = spirv.FDiv %i1a_" << t << ", %i1t_" << t << " : f32\n"
        << "            %i1y_" << t << " = spirv.FMul %i1u_" << t << ", %i1u_" << t << " : f32\n";
    emit_horner("i1p" + t, "%i1y_" + t,
                {0.00032411, 0.00301532, 0.02658733, 0.15084934, 0.51498869, 0.87890594, 0.5},
                "%i1lp_" + t);
    out << "            %i1lv_" << t << " = spirv.FMul %i1a_" << t << ", %i1lp_" << t << " : f32\n";
    if (scaled) {
      out << "            %i1ew_" << t << " = spirv.FMul %i1a_" << t << ", %nlog2e_f : f32\n"
          << "            %i1ex_" << t << " = spirv.GL.Exp2 %i1ew_" << t << " : f32\n"
          << "            %i1ls_" << t << " = spirv.FMul %i1lv_" << t << ", %i1ex_" << t << " : f32\n"
          << "            spirv.Store \"Function\" %v_r, %i1ls_" << t << " : f32\n";
    } else {
      out << "            spirv.Store \"Function\" %v_r, %i1lv_" << t << " : f32\n";
    }
    out << "            spirv.Branch ^i1d_" << t << "\n"
        << "          ^i1h_" << t << ":\n"
        << "            %i1v_" << t << " = spirv.FDiv %i1t_" << t << ", %i1a_" << t << " : f32\n";
    emit_horner("i1q" + t, "%i1v_" + t,
                {-0.00420059, 0.01787654, -0.02895312, 0.02282967, -0.01031555, 0.00163801,
                 -0.00362018, -0.03988024, 0.39894228},
                "%i1hv_" + t);
    out << "            %i1sq_" << t << " = spirv.GL.InverseSqrt %i1a_" << t << " : f32\n"
        << "            %i1sc_" << t << " = spirv.FMul %i1hv_" << t << ", %i1sq_" << t << " : f32\n";
    if (scaled) {
      out << "            spirv.Store \"Function\" %v_r, %i1sc_" << t << " : f32\n";
    } else {
      out << "            %i1w_" << t << " = spirv.FMul %i1a_" << t << ", %log2e_f : f32\n"
          << "            %i1e_" << t << " = spirv.GL.Exp2 %i1w_" << t << " : f32\n"
          << "            %i1o_" << t << " = spirv.FMul %i1sc_" << t << ", %i1e_" << t << " : f32\n"
          << "            spirv.Store \"Function\" %v_r, %i1o_" << t << " : f32\n";
    }
    out << "            spirv.Branch ^i1d_" << t << "\n"
        << "          ^i1d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %i1rv_" << t << " = spirv.Load \"Function\" %v_r : f32\n"
        << "          %i1nv_" << t << " = spirv.FNegate %i1rv_" << t << " : f32\n"
        << "          %i1fv_" << t << " = spirv.Select %i1n_" << t << ", %i1nv_" << t << ", %i1rv_" << t << " : i1, f32\n"
        << "          spirv.Store \"Function\" %v_r, %i1fv_" << t << " : f32\n"
        << "          spirv.Branch ^sw_e\n";
  };
  out << "        ^op4:\n";
  emit_i1_body("u", false);
  out << "        ^op5:\n";
  emit_i1_body("s", true);
  // op 6: bessel_j0(x) — NR rational |x|<8, asymptotic |x|>=8
  out << "        ^op6:\n"
      << "          %j0_ax = spirv.GL.FAbs %av : f32\n"
      << "          %j0_c8 = spirv.Constant 8.0 : f32\n"
      << "          %j0_sm = spirv.FOrdLessThan %j0_ax, %j0_c8 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %j0_sm, ^j0l, ^j0h\n"
      << "          ^j0l:\n"
      << "            %j0_y = spirv.FMul %j0_ax, %j0_ax : f32\n";
  emit_horner("j0n", "%j0_y",
              {-184.9052456, 77392.33017, -11214424.18, 651619640.7, -13362590354.0,
               57568490574.0},
              "%j0_num");
  emit_horner("j0q", "%j0_y",
              {1.0, 267.8532712, 59272.64853, 9494680.718, 1029532985.0, 57568490411.0},
              "%j0_den");
  out << "            %j0_lv = spirv.FDiv %j0_num, %j0_den : f32\n"
      << "            spirv.Store \"Function\" %v_r, %j0_lv : f32\n"
      << "            spirv.Branch ^j0d\n"
      << "          ^j0h:\n"
      << "            %j0_z = spirv.FDiv %j0_c8, %j0_ax : f32\n"
      << "            %j0_y2 = spirv.FMul %j0_z, %j0_z : f32\n"
      << "            %j0_pq = spirv.Constant 0.78539816 : f32\n"
      << "            %j0_xx = spirv.FSub %j0_ax, %j0_pq : f32\n";
  emit_horner("j0f", "%j0_y2",
              {2.093887211e-7, -2.073370639e-6, 2.734510407e-5, -1.098628627e-3, 1.0}, "%j0_f1");
  emit_horner("j0g", "%j0_y2",
              {-9.34945152e-8, 7.621095161e-7, -6.911147651e-6, 1.430488765e-4, -1.562499995e-2},
              "%j0_g1");
  out << "            %j0_f2 = spirv.FMul %j0_z, %j0_g1 : f32\n"
      << "            %j0_nf2 = spirv.FNegate %j0_f2 : f32\n"
      << "            %j0_cs = spirv.GL.Cos %j0_xx : f32\n"
      << "            %j0_sn = spirv.GL.Sin %j0_xx : f32\n"
      << "            %j0_a0 = spirv.FMul %j0_f1, %j0_cs : f32\n"
      << "            %j0_a1 = spirv.GL.Fma %j0_nf2, %j0_sn, %j0_a0 : f32\n"
      << "            %j0_c2p = spirv.Constant 0.636619772 : f32\n"
      << "            %j0_q2p = spirv.FDiv %j0_c2p, %j0_ax : f32\n"
      << "            %j0_sc = spirv.GL.Sqrt %j0_q2p : f32\n"
      << "            %j0_hv = spirv.FMul %j0_sc, %j0_a1 : f32\n"
      << "            spirv.Store \"Function\" %v_r, %j0_hv : f32\n"
      << "            spirv.Branch ^j0d\n"
      << "          ^j0d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sw_e\n"
      // op 7: bessel_j1(x) — power series / rational |x|<8, asymptotic |x|>=8
      << "        ^op7:\n"
      << "          %j1_ax = spirv.GL.FAbs %av : f32\n"
      << "          %j1_ng = spirv.FOrdLessThan %av, %z_f : f32\n"
      << "          %j1_c8 = spirv.Constant 8.0 : f32\n"
      << "          %j1_sm = spirv.FOrdLessThan %j1_ax, %j1_c8 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %j1_sm, ^j1l, ^j1h\n"
      << "          ^j1l:\n"
      << "            %j1_y = spirv.FMul %j1_ax, %j1_ax : f32\n";
  emit_horner("j1n", "%j1_y",
              {-30.16036606, 15704.48260, -2972611.439, 242396853.1, -7895059235.0,
               72362614232.0},
              "%j1_num");
  emit_horner("j1q", "%j1_y",
              {1.0, 376.9991397, 99447.43394, 18583304.74, 2300535178.0, 144725228442.0},
              "%j1_den");
  out << "            %j1_lv0 = spirv.FDiv %j1_num, %j1_den : f32\n"
      << "            %j1_lv = spirv.FMul %j1_ax, %j1_lv0 : f32\n"
      << "            spirv.Store \"Function\" %v_r, %j1_lv : f32\n"
      << "            spirv.Branch ^j1d\n"
      << "          ^j1h:\n"
      << "            %j1_z = spirv.FDiv %j1_c8, %j1_ax : f32\n"
      << "            %j1_y2 = spirv.FMul %j1_z, %j1_z : f32\n"
      << "            %j1_pq = spirv.Constant 2.35619449 : f32\n"
      << "            %j1_xx = spirv.FSub %j1_ax, %j1_pq : f32\n";
  emit_horner("j1f", "%j1_y2",
              {-2.40337019e-7, 2.457520174e-6, -3.516396496e-5, 1.83105e-3, 1.0}, "%j1_f1");
  emit_horner("j1g", "%j1_y2",
              {1.05787412e-7, -8.8228987e-7, 8.449199096e-6, -2.002690873e-4, 4.687499995e-2},
              "%j1_g1");
  out << "            %j1_f2 = spirv.FMul %j1_z, %j1_g1 : f32\n"
      << "            %j1_nf2 = spirv.FNegate %j1_f2 : f32\n"
      << "            %j1_cs = spirv.GL.Cos %j1_xx : f32\n"
      << "            %j1_sn = spirv.GL.Sin %j1_xx : f32\n"
      << "            %j1_a0 = spirv.FMul %j1_f1, %j1_cs : f32\n"
      << "            %j1_a1 = spirv.GL.Fma %j1_nf2, %j1_sn, %j1_a0 : f32\n"
      << "            %j1_c2p = spirv.Constant 0.636619772 : f32\n"
      << "            %j1_q2p = spirv.FDiv %j1_c2p, %j1_ax : f32\n"
      << "            %j1_sc = spirv.GL.Sqrt %j1_q2p : f32\n"
      << "            %j1_hv = spirv.FMul %j1_sc, %j1_a1 : f32\n"
      << "            spirv.Store \"Function\" %v_r, %j1_hv : f32\n"
      << "            spirv.Branch ^j1d\n"
      << "          ^j1d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %j1_rv = spirv.Load \"Function\" %v_r : f32\n"
      << "          %j1_nv = spirv.FNegate %j1_rv : f32\n"
      << "          %j1_fv = spirv.Select %j1_ng, %j1_nv, %j1_rv : i1, f32\n"
      << "          spirv.Store \"Function\" %v_r, %j1_fv : f32\n"
      << "          spirv.Branch ^sw_e\n"
      // op 8: spherical_bessel_j0(x) = sin(x)/x
      << "        ^op8:\n"
      << "          %sj_ax = spirv.GL.FAbs %av : f32\n"
      << "          %sj_eps = spirv.Constant 1.0e-4 : f32\n"
      << "          %sj_sm = spirv.FOrdLessThan %sj_ax, %sj_eps : f32\n"
      << "          %sj_sn = spirv.GL.Sin %av : f32\n"
      << "          %sj_q = spirv.FDiv %sj_sn, %av : f32\n"
      << "          %sj_x2 = spirv.FMul %av, %av : f32\n"
      << "          %sj_k = spirv.Constant -1.66666672e-01 : f32\n"
      << "          %sj_t = spirv.GL.Fma %sj_x2, %sj_k, %one_f : f32\n"
      << "          %sj_r = spirv.Select %sj_sm, %sj_t, %sj_q : i1, f32\n"
      << "          spirv.Store \"Function\" %v_r, %sj_r : f32\n"
      << "          spirv.Branch ^sw_e\n"
      // op 9: ndtri(p) — Acklam rational approx in pure FP32
      << "        ^op9:\n"
      << "          %nt_lo = spirv.Constant 0.02425 : f32\n"
      << "          %nt_hi = spirv.Constant 0.97575 : f32\n"
      << "          %nt_il = spirv.FOrdLessThan %av, %nt_lo : f32\n"
      << "          %nt_ih = spirv.FOrdGreaterThan %av, %nt_hi : f32\n"
      << "          %nt_1mp = spirv.FSub %one_f, %av : f32\n"
      << "          %nt_edge = spirv.LogicalOr %nt_il, %nt_ih : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %nt_edge, ^nt_e, ^nt_m\n"
      << "          ^nt_m:\n"
      << "            %nt_q = spirv.FSub %av, %half_f : f32\n"
      << "            %nt_r = spirv.FMul %nt_q, %nt_q : f32\n";
  emit_horner("nta", "%nt_r",
              {-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690,
               -30.66479806614716, 2.506628277459239},
              "%nt_nm");
  emit_horner("ntb", "%nt_r",
              {-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972,
               -13.28068155288572, 1.0},
              "%nt_dn");
  out << "            %nt_mq = spirv.FMul %nt_nm, %nt_q : f32\n"
      << "            %nt_mv = spirv.FDiv %nt_mq, %nt_dn : f32\n"
      << "            spirv.Store \"Function\" %v_r, %nt_mv : f32\n"
      << "            spirv.Branch ^nt_d\n"
      << "          ^nt_e:\n"
      << "            %nt_pr = spirv.Select %nt_il, %av, %nt_1mp : i1, f32\n"
      << "            %nt_lp = spirv.GL.Log %nt_pr : f32\n"
      << "            %nt_m2 = spirv.Constant -2.0 : f32\n"
      << "            %nt_tl = spirv.FMul %nt_lp, %nt_m2 : f32\n"
      << "            %nt_qe = spirv.GL.Sqrt %nt_tl : f32\n";
  emit_horner("ntc", "%nt_qe",
              {-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
               -2.549732539343734, 4.374664141464968, 2.938163982698783},
              "%nt_en");
  emit_horner("ntd", "%nt_qe",
              {0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416, 1.0},
              "%nt_ed");
  out << "            %nt_ev = spirv.FDiv %nt_en, %nt_ed : f32\n"
      << "            %nt_nev = spirv.FNegate %nt_ev : f32\n"
      << "            %nt_ef = spirv.Select %nt_ih, %nt_nev, %nt_ev : i1, f32\n"
      << "            spirv.Store \"Function\" %v_r, %nt_ef : f32\n"
      << "            spirv.Branch ^nt_d\n"
      << "          ^nt_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sw_e\n"
      // op 10: log_ndtr(x) = log(Phi(x)) (pure FP32 erfc + asymptotic tail for x < -6)
      << "        ^op10:\n"
      << "          %ln_m6 = spirv.Constant -6.0 : f32\n"
      << "          %ln_tail = spirv.FOrdLessThan %av, %ln_m6 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ln_tail, ^ln_t, ^ln_m\n"
      << "          ^ln_t:\n"
      << "            %ln_x2 = spirv.FMul %av, %av : f32\n"
      << "            %ln_inv2 = spirv.FDiv %one_f, %ln_x2 : f32\n"
      << "            %ln_negx = spirv.FNegate %av : f32\n"
      << "            %ln_lx = spirv.GL.Log %ln_negx : f32\n"
      << "            %ln_mh = spirv.Constant -0.5 : f32\n"
      << "            %ln_b0 = spirv.GL.Fma %ln_x2, %ln_mh, %z_f : f32\n"
      << "            %ln_b1 = spirv.FSub %ln_b0, %ln_lx : f32\n"
      << "            %ln_b2 = spirv.FSub %ln_b1, %lnsq2pi_f : f32\n";
  emit_horner("lns", "%ln_inv2", {105.0, -15.0, 3.0, -1.0}, "%ln_as");
  out << "            %ln_as1 = spirv.GL.Fma %ln_as, %ln_inv2, %one_f : f32\n"
      << "            %ln_la = spirv.GL.Log %ln_as1 : f32\n"
      << "            %ln_tv = spirv.FAdd %ln_b2, %ln_la : f32\n"
      << "            spirv.Store \"Function\" %v_r, %ln_tv : f32\n"
      << "            spirv.Branch ^ln_d\n"
      << "          ^ln_m:\n"
      << "            %ln_arg = spirv.FMul %av, %inv_sq2_f : f32\n"
      << "            %ln_narg = spirv.FNegate %ln_arg : f32\n";
  b221::emit_erfc_f32(out, "lnd", "%ln_narg", "%ln_ec");
  out << "            %ln_ph = spirv.FMul %half_f, %ln_ec : f32\n"
      << "            %ln_mv = spirv.GL.Log %ln_ph : f32\n"
      << "            spirv.Store \"Function\" %v_r, %ln_mv : f32\n"
      << "            spirv.Branch ^ln_d\n"
      << "          ^ln_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sw_e\n"
      // op 11: modified_bessel_k0(x) — A&S 9.8.5 / 9.8.6
      << "        ^op11:\n"
      << "          %k0_c2 = spirv.Constant 2.0 : f32\n"
      << "          %k0_le2 = spirv.FOrdLessThanEqual %av, %k0_c2 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %k0_le2, ^k0l, ^k0h\n"
      << "          ^k0l:\n"
      << "            %k0_xh = spirv.FMul %av, %half_f : f32\n"
      << "            %k0_y = spirv.FMul %k0_xh, %k0_xh : f32\n"
      << "            %k0_t3 = spirv.Constant 3.75 : f32\n"
      << "            %k0_u = spirv.FDiv %av, %k0_t3 : f32\n"
      << "            %k0_u2 = spirv.FMul %k0_u, %k0_u : f32\n";
  emit_horner("k0i", "%k0_u2",
              {0.0045813, 0.0360768, 0.2659732, 1.2067492, 3.0899424, 3.5156229, 1.0}, "%k0_i0");
  emit_horner("k0p", "%k0_y",
              {0.00000740, 0.00010750, 0.00262698, 0.03488590, 0.23069756, 0.42278420, -0.57721566},
              "%k0_pl");
  out << "            %k0_lx = spirv.GL.Log %k0_xh : f32\n"
      << "            %k0_nlx = spirv.FNegate %k0_lx : f32\n"
      << "            %k0_lv = spirv.GL.Fma %k0_nlx, %k0_i0, %k0_pl : f32\n"
      << "            spirv.Store \"Function\" %v_r, %k0_lv : f32\n"
      << "            spirv.Branch ^k0d\n"
      << "          ^k0h:\n"
      << "            %k0_v = spirv.FDiv %k0_c2, %av : f32\n";
  emit_horner("k0q", "%k0_v",
              {0.00053208, -0.00251540, 0.00587872, -0.01062446, 0.02189568, -0.07832358,
               1.25331414},
              "%k0_ql");
  out << "            %k0_w = spirv.FMul %av, %nlog2e_f : f32\n"
      << "            %k0_ex = spirv.GL.Exp2 %k0_w : f32\n"
      << "            %k0_sq = spirv.GL.InverseSqrt %av : f32\n"
      << "            %k0_h0 = spirv.FMul %k0_ex, %k0_sq : f32\n"
      << "            %k0_hv = spirv.FMul %k0_h0, %k0_ql : f32\n"
      << "            spirv.Store \"Function\" %v_r, %k0_hv : f32\n"
      << "            spirv.Branch ^k0d\n"
      << "          ^k0d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sw_e\n"
      << "        ^sw_d:\n"
      << "          spirv.Branch ^sw_e\n"
      << "        ^sw_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %res = spirv.Load \"Function\" %v_r : f32\n"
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
  b216::emit_f32_to_i16(out, "bvbf", 1, "%res", "%pbf16");
  b216::emit_f32_to_i16(out, "bvfh", 2, "%res", "%pfh16");
  out << "            %p16 = spirv.Select %dt_bf, %pbf16, %pfh16 : i1, i16\n"
      << "            %p32 = spirv.UConvert %p16 : i16 to i32\n"
      << "            %pwi = spirv.ShiftRightLogical %li, %c1 : i32, i32\n"
      << "            %phi = spirv.BitwiseAnd %li, %c1 : i32\n"
      << "            %pish = spirv.INotEqual %phi, %c0 : i32\n"
      << "            %pshv = spirv.Select %pish, %c16, %c0 : i1, i32\n"
      << "            %pbit = spirv.ShiftLeftLogical %p32, %pshv : i32, i32\n"
      << "            %wq0 = spirv.IEqual %pwi, %c0 : i32\n"
      << "            %wq1 = spirv.IEqual %pwi, %c1 : i32\n"
      << "            %wq2 = spirv.IEqual %pwi, %c2 : i32\n"
      << "            %wq3 = spirv.IEqual %pwi, %c3 : i32\n"
      << "            %ow0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "            %ow1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "            %ow2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "            %ow3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "            %nw0a = spirv.BitwiseOr %ow0, %pbit : i32\n"
      << "            %nw1a = spirv.BitwiseOr %ow1, %pbit : i32\n"
      << "            %nw2a = spirv.BitwiseOr %ow2, %pbit : i32\n"
      << "            %nw3a = spirv.BitwiseOr %ow3, %pbit : i32\n"
      << "            %nw0 = spirv.Select %wq0, %nw0a, %ow0 : i1, i32\n"
      << "            %nw1 = spirv.Select %wq1, %nw1a, %ow1 : i1, i32\n"
      << "            %nw2 = spirv.Select %wq2, %nw2a, %ow2 : i1, i32\n"
      << "            %nw3 = spirv.Select %wq3, %nw3a, %ow3 : i1, i32\n"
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
  b220::emit_store_f32_dyn_dt(out, "bso", "%b0_f32", "%b0_i16", "%didx", "%res", "%dt_f32",
                              "%dt_bf");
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
      << "          %dp4 = spirv.AccessChain %b0_v4f[%c0, %vi_d] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp4, %vo4 : vector<4xf32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst16:\n"
      << "          %fw0 = spirv.Load \"Function\" %v_w0 : i32\n"
      << "          %fw1 = spirv.Load \"Function\" %v_w1 : i32\n"
      << "          %fw2 = spirv.Load \"Function\" %v_w2 : i32\n"
      << "          %fw3 = spirv.Load \"Function\" %v_w3 : i32\n"
      << "          %vw4 = spirv.CompositeConstruct %fw0, %fw1, %fw2, %fw3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %dp8 = spirv.AccessChain %b0_v4i[%c0, %vi_d] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp8, %vw4 : vector<4xi32>\n"
      << "          spirv.Branch ^vst_td\n"
      << "        ^vst_td:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vstd\n"
      << "      ^vstd:\n"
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

// =============================================================================
// #248: `metaflux_general_layernorm_fwd_stats_v2_d4096`
//   ABI: 11 params = 6 SSBO (arg0..2 W, arg3..5 R) + 5 PushConstant (20 B),
//        LocalSize = (128, 1, 1) [1 WG/row], LDS = 16,448 B (@shX[4096] + @shRed[16]),
//        0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable!
//   Supports `1 <= cols <= 4096` (Llama-3 8B 4096, Qwen-2.5 7B 3584, GPT-2 XL 1600),
//   single DRAM read of `x` across ALL dtypes (`f32`, `bf16`, `f16`), emits optional
//   saved `(mean, rstd)` (separate or interleaved) consumed by `#249 norm_bwd_v2_d4096`!
//   Same SSBO/flags layout as `#239`:
//     arg0(W)=dst(out_dt), arg1(W)=saved_mean(f32 or [mean,rstd]), arg2(W)=saved_rstd(f32),
//     arg3(R)=x(x_dt), arg4(R)=gamma(wb_dt), arg5(R)=beta(wb_dt),
//     arg6=rows, arg7=cols (1..4096), arg8=eps_bits,
//     arg9=flags (bit0=is_rms, bit1=has_gamma, bit2=has_beta, bit3=write_stats,
//                 bit4=interleaved_stats, bits[9:8]=x_dt, bits[11:10]=out_dt, bits[13:12]=wb_dt),
//     arg10=aux (0).
//   Launch Grid: grid_x = rows, LocalSize = (128, 1, 1).
// =============================================================================
std::string build_b221_layernorm_fwd_stats_v2_d4096_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgX = "!spirv.ptr<!spirv.array<4096 x f32>, Workgroup>";
  const char* const wgR = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";
  const char* const pWgF = "!spirv.ptr<f32, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shX : " << wgX << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgR << "\n";
  for (int i = 0; i < 6; ++i) {
    const char* const nw = (i < 3) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n";
    if (i == 0 || i >= 3) {
      out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
          << b216::kSbI16 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
          << b216::kSbV4F32 << "\n";
    }
  }
  for (int i = 6; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mn = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ss = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %gv_s = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %bv_s = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %four_f = spirv.Constant 4.000000e+00 : f32\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shX = spirv.mlir.addressof @shX : " << wgX << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgR << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %row = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n";
  for (int i = 0; i < 6; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n";
    if (i == 0 || i >= 3) {
      out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : "
          << b216::kSbI16 << "\n"
          << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : "
          << b216::kSbV4F32 << "\n";
    }
  }
  const char* const pns[5] = {"rows", "cols", "eps_bits", "flags", "aux"};
  for (int i = 0; i < 5; ++i) {
    out << "    %p" << (6 + i) << " = spirv.mlir.addressof @arg" << (6 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (6 + i) << "_0 = spirv.AccessChain %p" << (6 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (6 + i) << "_0 : i32\n";
  }
  out << "    %eps = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_rms = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "    %f_b1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "    %has_g = spirv.INotEqual %f_b1, %c0 : i32\n"
      << "    %f_b2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %has_b_raw = spirv.INotEqual %f_b2, %c0 : i32\n"
      << "    %not_rms = spirv.LogicalNot %is_rms : i1\n"
      << "    %has_b = spirv.LogicalAnd %has_b_raw, %not_rms : i1\n"
      << "    %f_b3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %wr_stats = spirv.INotEqual %f_b3, %c0 : i32\n"
      << "    %f_b4 = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "    %interleaved = spirv.INotEqual %f_b4, %c0 : i32\n"
      << "    %xs = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %x_dt = spirv.BitwiseAnd %xs, %c3 : i32\n"
      << "    %x_f32 = spirv.IEqual %x_dt, %c0 : i32\n"
      << "    %x_bf = spirv.IEqual %x_dt, %c1 : i32\n"
      << "    %os = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %o_dt = spirv.BitwiseAnd %os, %c3 : i32\n"
      << "    %o_f32 = spirv.IEqual %o_dt, %c0 : i32\n"
      << "    %o_bf = spirv.IEqual %o_dt, %c1 : i32\n"
      << "    %ws = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %wb_dt = spirv.BitwiseAnd %ws, %c3 : i32\n"
      << "    %wb_f32 = spirv.IEqual %wb_dt, %c0 : i32\n"
      << "    %wb_bf = spirv.IEqual %wb_dt, %c1 : i32\n"
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %c_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %c_le = spirv.ULessThanEqual %cols, %c4096 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %row_ok, %c_nz : i1\n"
      << "    %go_ok = spirv.LogicalAnd %ok0, %c_le : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %rbase = spirv.IMul %row, %cols : i32\n"
      << "      %cols_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "      %inv_c = spirv.FDiv %one_f, %cols_f : f32\n"
      << "      spirv.Store \"Function\" %v_cnt, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_mn, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_m2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_ss, %z_f : f32\n"
      // Single pass: load x into @shX[0..cols-1] AND accumulate Chan/Welford + sumsq!
      << "      %cols_m3 = spirv.BitwiseAnd %cols, %c3 : i32\n"
      << "      %cols_a4 = spirv.IEqual %cols_m3, %c0 : i32\n"
      << "      %wb_ok_g0 = spirv.LogicalNot %has_g : i1\n"
      << "      %wb_ok_g = spirv.LogicalOr %wb_ok_g0, %wb_f32 : i1\n"
      << "      %wb_ok_b0 = spirv.LogicalNot %has_b : i1\n"
      << "      %wb_ok_b = spirv.LogicalOr %wb_ok_b0, %wb_f32 : i1\n"
      << "      %fv0 = spirv.LogicalAnd %x_f32, %o_f32 : i1\n"
      << "      %fv1 = spirv.LogicalAnd %wb_ok_g, %wb_ok_b : i1\n"
      << "      %fv2 = spirv.LogicalAnd %fv0, %fv1 : i1\n"
      << "      %fast_v4 = spirv.LogicalAnd %fv2, %cols_a4 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fast_v4, ^v4_go, ^gn_go\n"
      << "      ^v4_go:\n"
      << "        %cols4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
      << "        %rb4 = spirv.ShiftRightLogical %rbase, %c2 : i32, i32\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^v1h\n"
      << "        ^v1h:\n"
      << "          %vk1 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %vk1_ok = spirv.ULessThan %vk1, %cols4 : i32\n"
      << "          spirv.BranchConditional %vk1_ok, ^v1b, ^v1e\n"
      << "        ^v1b:\n"
      << "          %vxi = spirv.IAdd %rb4, %vk1 : i32\n"
      << "          %vxp = spirv.AccessChain %b3_v4f[%c0, %vxi] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %vxv = spirv.Load \"StorageBuffer\" %vxp : vector<4xf32>\n"
      << "          %vx0 = spirv.CompositeExtract %vxv[0 : i32] : vector<4xf32>\n"
      << "          %vx1 = spirv.CompositeExtract %vxv[1 : i32] : vector<4xf32>\n"
      << "          %vx2 = spirv.CompositeExtract %vxv[2 : i32] : vector<4xf32>\n"
      << "          %vx3 = spirv.CompositeExtract %vxv[3 : i32] : vector<4xf32>\n"
      << "          %sxb = spirv.ShiftLeftLogical %vk1, %c2 : i32, i32\n";
  for (int l = 0; l < 4; ++l) {
    out << "          %sxi" << l << " = spirv.IAdd %sxb, %c" << l << " : i32\n"
        << "          %sxp" << l << " = spirv.AccessChain %shX[%sxi" << l << "] : " << wgX
        << ", i32 -> " << pWgF << "\n"
        << "          spirv.Store \"Workgroup\" %sxp" << l << ", %vx" << l << " : f32\n";
  }
  out << "          %vpn = spirv.Load \"Function\" %v_cnt : f32\n"
      << "          %vpm = spirv.Load \"Function\" %v_mn : f32\n"
      << "          %vpm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "          %vpss = spirv.Load \"Function\" %v_ss : f32\n"
      << "          %vs0 = spirv.GL.Fma %vx0, %vx0, %vpss : f32\n"
      << "          %vs1 = spirv.GL.Fma %vx1, %vx1, %vs0 : f32\n"
      << "          %vs2 = spirv.GL.Fma %vx2, %vx2, %vs1 : f32\n"
      << "          %vs3 = spirv.GL.Fma %vx3, %vx3, %vs2 : f32\n"
      << "          spirv.Store \"Function\" %v_ss, %vs3 : f32\n";
  {
    const std::string vx4[4] = {"%vx0", "%vx1", "%vx2", "%vx3"};
    b218::emit_chan_v4_merge(out, "l4v", "%vpm", "%vpm2", "%vpn", vx4, "%vnm", "%vnm2", "%vnn");
  }
  out << "          spirv.Store \"Function\" %v_cnt, %vnn : f32\n"
      << "          spirv.Store \"Function\" %v_mn, %vnm : f32\n"
      << "          spirv.Store \"Function\" %v_m2, %vnm2 : f32\n"
      << "          %vk1n = spirv.IAdd %vk1, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %vk1n : i32\n"
      << "          spirv.Branch ^v1h\n"
      << "        ^v1e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %v_ln = spirv.Load \"Function\" %v_cnt : f32\n"
      << "        %v_lm = spirv.Load \"Function\" %v_mn : f32\n"
      << "        %v_lm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "        %v_lss = spirv.Load \"Function\" %v_ss : f32\n";
  b221::emit_wg128_chan_reduce(out, "v4r", wgR, "%shRed", "%v_ln", "%v_lm", "%v_lm2", "%v_tn",
                               "%v_tm", "%v_tm2");
  b221::emit_wg128_sum(out, "v4s", wgR, "%shRed", "%v_lss", "%v_tss", 12);
  out << "        %v_mean = spirv.Select %is_rms, %z_f, %v_tm : i1, f32\n"
      << "        %v_vr = spirv.Select %is_rms, %v_tss, %v_tm2 : i1, f32\n"
      << "        %v_var = spirv.FMul %v_vr, %inv_c : f32\n"
      << "        %v_ve = spirv.FAdd %v_var, %eps : f32\n"
      << "        %v_rstd = spirv.GL.InverseSqrt %v_ve : f32\n"
      << "        %v_dows = spirv.LogicalAnd %wr_stats, %tid0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %v_dows, ^vws, ^vwsd\n"
      << "        ^vws:\n"
      << "          %vr2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "          %vr21 = spirv.IAdd %vr2, %c1 : i32\n"
      << "          %vmi = spirv.Select %interleaved, %vr2, %row : i1, i32\n"
      << "          %vmp = spirv.AccessChain %b1_f32[%c0, %vmi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %vmp, %v_mean : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %interleaved, ^vwi, ^vws2\n"
      << "          ^vwi:\n"
      << "            %vrpi = spirv.AccessChain %b1_f32[%c0, %vr21] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %vrpi, %v_rstd : f32\n"
      << "            spirv.Branch ^vwd\n"
      << "          ^vws2:\n"
      << "            %vrps = spirv.AccessChain %b2_f32[%c0, %row] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %vrps, %v_rstd : f32\n"
      << "            spirv.Branch ^vwd\n"
      << "          ^vwd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vwsd\n"
      << "        ^vwsd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %v_mv = spirv.CompositeConstruct %v_mean, %v_mean, %v_mean, %v_mean : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "        %v_rv = spirv.CompositeConstruct %v_rstd, %v_rstd, %v_rstd, %v_rstd : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^v2h\n"
      << "        ^v2h:\n"
      << "          %vk2 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %vk2_ok = spirv.ULessThan %vk2, %cols4 : i32\n"
      << "          spirv.BranchConditional %vk2_ok, ^v2b, ^v2e\n"
      << "        ^v2b:\n"
      << "          %sxb2 = spirv.ShiftLeftLogical %vk2, %c2 : i32, i32\n";
  for (int l = 0; l < 4; ++l) {
    out << "          %sx2i" << l << " = spirv.IAdd %sxb2, %c" << l << " : i32\n"
        << "          %sx2p" << l << " = spirv.AccessChain %shX[%sx2i" << l << "] : " << wgX
        << ", i32 -> " << pWgF << "\n"
        << "          %sx2v" << l << " = spirv.Load \"Workgroup\" %sx2p" << l << " : f32\n";
  }
  out << "          %vx_l = spirv.CompositeConstruct %sx2v0, %sx2v1, %sx2v2, %sx2v3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "          %vx_c = spirv.FSub %vx_l, %v_mv : vector<4xf32>\n"
      << "          %vx_n = spirv.FMul %vx_c, %v_rv : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %gv_s, %one_v4 : vector<4xf32>\n"
      << "          spirv.Store \"Function\" %bv_s, %z_v4 : vector<4xf32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^vg, ^vgd\n"
      << "          ^vg:\n"
      << "            %vgp = spirv.AccessChain %b4_v4f[%c0, %vk2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vgv = spirv.Load \"StorageBuffer\" %vgp : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %gv_s, %vgv : vector<4xf32>\n"
      << "            spirv.Branch ^vgd\n"
      << "          ^vgd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_b, ^vb, ^vbd\n"
      << "          ^vb:\n"
      << "            %vbp = spirv.AccessChain %b5_v4f[%c0, %vk2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vbv = spirv.Load \"StorageBuffer\" %vbp : vector<4xf32>\n"
      << "            spirv.Store \"Function\" %bv_s, %vbv : vector<4xf32>\n"
      << "            spirv.Branch ^vbd\n"
      << "          ^vbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %vg_f = spirv.Load \"Function\" %gv_s : vector<4xf32>\n"
      << "          %vb_f = spirv.Load \"Function\" %bv_s : vector<4xf32>\n"
      << "          %vy_p = spirv.FMul %vx_n, %vg_f : vector<4xf32>\n"
      << "          %vy_o = spirv.FAdd %vy_p, %vb_f : vector<4xf32>\n"
      << "          %vdi = spirv.IAdd %rb4, %vk2 : i32\n"
      << "          %vdp = spirv.AccessChain %b0_v4f[%c0, %vdi] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %vdp, %vy_o : vector<4xf32>\n"
      << "          %vk2n = spirv.IAdd %vk2, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %vk2n : i32\n"
      << "          spirv.Branch ^v2h\n"
      << "        ^v2e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ln_done\n"
      // General mixed-dtype (bf16/f16/f32, arbitrary cols <= 4096) single-DRAM-read via @shX!
      << "      ^gn_go:\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^g1h\n"
      << "        ^g1h:\n"
      << "          %gk1 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %gk1_ok = spirv.ULessThan %gk1, %cols : i32\n"
      << "          spirv.BranchConditional %gk1_ok, ^g1b, ^g1e\n"
      << "        ^g1b:\n"
      << "          %gxi = spirv.IAdd %rbase, %gk1 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "g1x", "%b3_f32", "%b3_i16", "%gxi", "%x_f32", "%x_bf", "%v_ld");
  out << "          %gxv = spirv.Load \"Function\" %v_ld : f32\n"
      << "          %gsxp = spirv.AccessChain %shX[%gk1] : " << wgX << ", i32 -> " << pWgF << "\n"
      << "          spirv.Store \"Workgroup\" %gsxp, %gxv : f32\n"
      << "          %gpn = spirv.Load \"Function\" %v_cnt : f32\n"
      << "          %gpm = spirv.Load \"Function\" %v_mn : f32\n"
      << "          %gpm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "          %gpss = spirv.Load \"Function\" %v_ss : f32\n"
      << "          %gnss = spirv.GL.Fma %gxv, %gxv, %gpss : f32\n"
      << "          %gnn = spirv.FAdd %gpn, %one_f : f32\n"
      << "          %gdl = spirv.FSub %gxv, %gpm : f32\n"
      << "          %gdn = spirv.FDiv %gdl, %gnn : f32\n"
      << "          %gnm = spirv.FAdd %gpm, %gdn : f32\n"
      << "          %gd2 = spirv.FSub %gxv, %gnm : f32\n"
      << "          %gnm2 = spirv.GL.Fma %gdl, %gd2, %gpm2 : f32\n"
      << "          spirv.Store \"Function\" %v_cnt, %gnn : f32\n"
      << "          spirv.Store \"Function\" %v_mn, %gnm : f32\n"
      << "          spirv.Store \"Function\" %v_m2, %gnm2 : f32\n"
      << "          spirv.Store \"Function\" %v_ss, %gnss : f32\n"
      << "          %gk1n = spirv.IAdd %gk1, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %gk1n : i32\n"
      << "          spirv.Branch ^g1h\n"
      << "        ^g1e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %g_ln = spirv.Load \"Function\" %v_cnt : f32\n"
      << "        %g_lm = spirv.Load \"Function\" %v_mn : f32\n"
      << "        %g_lm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "        %g_lss = spirv.Load \"Function\" %v_ss : f32\n";
  b221::emit_wg128_chan_reduce(out, "gnr", wgR, "%shRed", "%g_ln", "%g_lm", "%g_lm2", "%g_tn",
                               "%g_tm", "%g_tm2");
  b221::emit_wg128_sum(out, "gns", wgR, "%shRed", "%g_lss", "%g_tss", 12);
  out << "        %g_mean = spirv.Select %is_rms, %z_f, %g_tm : i1, f32\n"
      << "        %g_vr = spirv.Select %is_rms, %g_tss, %g_tm2 : i1, f32\n"
      << "        %g_var = spirv.FMul %g_vr, %inv_c : f32\n"
      << "        %g_ve = spirv.FAdd %g_var, %eps : f32\n"
      << "        %g_rstd = spirv.GL.InverseSqrt %g_ve : f32\n"
      << "        %g_dows = spirv.LogicalAnd %wr_stats, %tid0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %g_dows, ^gws, ^gwsd\n"
      << "        ^gws:\n"
      << "          %gr2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "          %gr21 = spirv.IAdd %gr2, %c1 : i32\n"
      << "          %gmi = spirv.Select %interleaved, %gr2, %row : i1, i32\n"
      << "          %gmp = spirv.AccessChain %b1_f32[%c0, %gmi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %gmp, %g_mean : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %interleaved, ^gwi, ^gws2\n"
      << "          ^gwi:\n"
      << "            %grpi = spirv.AccessChain %b1_f32[%c0, %gr21] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %grpi, %g_rstd : f32\n"
      << "            spirv.Branch ^gwd\n"
      << "          ^gws2:\n"
      << "            %grps = spirv.AccessChain %b2_f32[%c0, %row] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %grps, %g_rstd : f32\n"
      << "            spirv.Branch ^gwd\n"
      << "          ^gwd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^gwsd\n"
      << "        ^gwsd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^g2h\n"
      << "        ^g2h:\n"
      << "          %gk2 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %gk2_ok = spirv.ULessThan %gk2, %cols : i32\n"
      << "          spirv.BranchConditional %gk2_ok, ^g2b, ^g2e\n"
      << "        ^g2b:\n"
      << "          %gsx2p = spirv.AccessChain %shX[%gk2] : " << wgX << ", i32 -> " << pWgF << "\n"
      << "          %gxv2 = spirv.Load \"Workgroup\" %gsx2p : f32\n"
      << "          %gxc = spirv.FSub %gxv2, %g_mean : f32\n"
      << "          %gxn = spirv.FMul %gxc, %g_rstd : f32\n"
      << "          spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "          spirv.Store \"Function\" %v_b, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^ghg, ^ghgd\n"
      << "          ^ghg:\n";
  b220::emit_load_f32_dyn_dt(out, "g2g", "%b4_f32", "%b4_i16", "%gk2", "%wb_f32", "%wb_bf", "%v_g");
  out << "            spirv.Branch ^ghgd\n"
      << "          ^ghgd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_b, ^ghb, ^ghbd\n"
      << "          ^ghb:\n";
  b220::emit_load_f32_dyn_dt(out, "g2b", "%b5_f32", "%b5_i16", "%gk2", "%wb_f32", "%wb_bf", "%v_b");
  out << "            spirv.Branch ^ghbd\n"
      << "          ^ghbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %ggv = spirv.Load \"Function\" %v_g : f32\n"
      << "          %gbv = spirv.Load \"Function\" %v_b : f32\n"
      << "          %gyv = spirv.GL.Fma %gxn, %ggv, %gbv : f32\n"
      << "          %gdi = spirv.IAdd %rbase, %gk2 : i32\n";
  b220::emit_store_f32_dyn_dt(out, "g2s", "%b0_f32", "%b0_i16", "%gdi", "%gyv", "%o_f32", "%o_bf");
  out << "          %gk2n = spirv.IAdd %gk2, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %gk2n : i32\n"
      << "          spirv.Branch ^g2h\n"
      << "        ^g2e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ln_done\n"
      << "      ^ln_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shX, @shRed, "
      << "@arg0_f32, @arg0_i16, @arg0_v4f, @arg1_f32, @arg2_f32, "
      << "@arg3_f32, @arg3_i16, @arg3_v4f, "
      << "@arg4_f32, @arg4_i16, @arg4_v4f, @arg5_f32, @arg5_i16, @arg5_v4f, "
      << "@arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// #249: `metaflux_general_norm_bwd_v2_d4096`
//   ABI: 11 params = 6 SSBO (arg0 W, arg1..5 R) + 5 PushConstant (20 B),
//        LocalSize = (128, 1, 1) [1 WG/row], LDS = 32,832 B? NO: 16,448 B!
//        Caches `x` in @shX[4096] (16 KiB) + @shRed[16] (64 B) = 16,448 B (<= 32 KiB!),
//        0 spills, 0 atomics, 0 Float64, 0 Int64, Wave32 + Wave64 portable!
//   Exact same SSBO/flags layout as `#230 norm_bwd_v2_d1024`, for `1 <= cols <= 4096`!
//     arg0(W)=dx (or [mean,rstd] f32[2*rows] when stats_only=1)
//     arg1(R)=saved_mean (f32[rows] or interleaved [mean,rstd])
//     arg2(R)=dy (dy_dt), arg3(R)=x (x_dt), arg4(R)=gamma (x_dt), arg5(R)=saved_rstd (f32[rows])
//     arg6=rows, arg7=cols (1..4096), arg8=eps_bits,
//     arg9=flags (bit0=is_rms, bit1=has_gamma, bit2=stats_only, bit3=has_saved_stats,
//                 bit4=saved_interleaved, bits[9:8]=x_dt, bits[11:10]=dy_dt, bits[13:12]=dx_dt),
//     arg10=aux (0).
//   Launch Grid: grid_x = rows, LocalSize = (128, 1, 1).
// =============================================================================
std::string build_b221_norm_bwd_v2_d4096_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgX = "!spirv.ptr<!spirv.array<4096 x f32>, Workgroup>";
  const char* const wgR = "!spirv.ptr<!spirv.array<16 x f32>, Workgroup>";
  const char* const pWgF = "!spirv.ptr<f32, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shX : " << wgX << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgR << "\n";
  for (int i = 0; i < 6; ++i) {
    const char* const nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbF32 << "\n";
    if (i == 0 || i == 2 || i == 3 || i == 4) {
      out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
          << b216::kSbI16 << "\n";
    }
  }
  for (int i = 6; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mn = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_m2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ss = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_d1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_d2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mean = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_rstd = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c4096 = spirv.Constant 4096 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %four_f = spirv.Constant 4.000000e+00 : f32\n"
      << "    %one_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shX = spirv.mlir.addressof @shX : " << wgX << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgR << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %row = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n";
  for (int i = 0; i < 6; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b216::kSbF32
        << "\n";
    if (i == 0 || i == 2 || i == 3 || i == 4) {
      out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : "
          << b216::kSbI16 << "\n";
    }
  }
  const char* const pns[5] = {"rows", "cols", "eps_bits", "flags", "aux"};
  for (int i = 0; i < 5; ++i) {
    out << "    %p" << (6 + i) << " = spirv.mlir.addressof @arg" << (6 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (6 + i) << "_0 = spirv.AccessChain %p" << (6 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << pns[i] << " = spirv.Load \"StorageBuffer\" %p" << (6 + i) << "_0 : i32\n";
  }
  out << "    %eps = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "    %is_rms = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "    %f_b1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "    %has_g = spirv.INotEqual %f_b1, %c0 : i32\n"
      << "    %f_b2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "    %stats_only = spirv.INotEqual %f_b2, %c0 : i32\n"
      << "    %f_b3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "    %has_saved = spirv.INotEqual %f_b3, %c0 : i32\n"
      << "    %f_b4 = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "    %interleaved = spirv.INotEqual %f_b4, %c0 : i32\n"
      << "    %xs = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %x_dt = spirv.BitwiseAnd %xs, %c3 : i32\n"
      << "    %x_f32 = spirv.IEqual %x_dt, %c0 : i32\n"
      << "    %x_bf = spirv.IEqual %x_dt, %c1 : i32\n"
      << "    %ds = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %dy_dt = spirv.BitwiseAnd %ds, %c3 : i32\n"
      << "    %dy_f32 = spirv.IEqual %dy_dt, %c0 : i32\n"
      << "    %dy_bf = spirv.IEqual %dy_dt, %c1 : i32\n"
      << "    %os = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %dx_dt = spirv.BitwiseAnd %os, %c3 : i32\n"
      << "    %dx_f32 = spirv.IEqual %dx_dt, %c0 : i32\n"
      << "    %dx_bf = spirv.IEqual %dx_dt, %c1 : i32\n"
      << "    %row_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %c_nz = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %c_le = spirv.ULessThanEqual %cols, %c4096 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %row_ok, %c_nz : i1\n"
      << "    %go_ok = spirv.LogicalAnd %ok0, %c_le : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %rbase = spirv.IMul %row, %cols : i32\n"
      << "      %cols_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "      %inv_c = spirv.FDiv %one_f, %cols_f : f32\n"
      // Load x into @shX[0..cols-1] ONCE (reused for stats AND dot products AND dx store!).
      << "      spirv.Store \"Function\" %v_cnt, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_mn, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_m2, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_ss, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_mean, %z_f : f32\n"
      << "      spirv.Store \"Function\" %v_rstd, %one_f : f32\n"
      << "      spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^p1h\n"
      << "      ^p1h:\n"
      << "        %k1 = spirv.Load \"Function\" %v_k : i32\n"
      << "        %k1_ok = spirv.ULessThan %k1, %cols : i32\n"
      << "        spirv.BranchConditional %k1_ok, ^p1b, ^p1e\n"
      << "      ^p1b:\n"
      << "        %xi = spirv.IAdd %rbase, %k1 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "nbx", "%b3_f32", "%b3_i16", "%xi", "%x_f32", "%x_bf", "%v_ld");
  out << "        %xv = spirv.Load \"Function\" %v_ld : f32\n"
      << "        %sxp = spirv.AccessChain %shX[%k1] : " << wgX << ", i32 -> " << pWgF << "\n"
      << "        spirv.Store \"Workgroup\" %sxp, %xv : f32\n"
      << "        %pn = spirv.Load \"Function\" %v_cnt : f32\n"
      << "        %pm = spirv.Load \"Function\" %v_mn : f32\n"
      << "        %pm2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "        %pss = spirv.Load \"Function\" %v_ss : f32\n"
      << "        %nss = spirv.GL.Fma %xv, %xv, %pss : f32\n"
      << "        %nn = spirv.FAdd %pn, %one_f : f32\n"
      << "        %dl = spirv.FSub %xv, %pm : f32\n"
      << "        %dn = spirv.FDiv %dl, %nn : f32\n"
      << "        %nm = spirv.FAdd %pm, %dn : f32\n"
      << "        %d2 = spirv.FSub %xv, %nm : f32\n"
      << "        %nm2 = spirv.GL.Fma %dl, %d2, %pm2 : f32\n"
      << "        spirv.Store \"Function\" %v_cnt, %nn : f32\n"
      << "        spirv.Store \"Function\" %v_mn, %nm : f32\n"
      << "        spirv.Store \"Function\" %v_m2, %nm2 : f32\n"
      << "        spirv.Store \"Function\" %v_ss, %nss : f32\n"
      << "        %k1n = spirv.IAdd %k1, %c128 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %k1n : i32\n"
      << "        spirv.Branch ^p1h\n"
      << "      ^p1e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %has_saved, ^ld_st, ^cmp_st\n"
      << "      ^ld_st:\n"
      << "        %r2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "        %r21 = spirv.IAdd %r2, %c1 : i32\n"
      << "        %mi = spirv.Select %interleaved, %r2, %row : i1, i32\n"
      << "        %mp = spirv.AccessChain %b1_f32[%c0, %mi] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "        %sm0 = spirv.Load \"StorageBuffer\" %mp : f32\n"
      << "        %sm = spirv.Select %is_rms, %z_f, %sm0 : i1, f32\n"
      << "        spirv.Store \"Function\" %v_mean, %sm : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %interleaved, ^ldi, ^lds\n"
      << "        ^ldi:\n"
      << "          %rpi = spirv.AccessChain %b1_f32[%c0, %r21] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %sr0 = spirv.Load \"StorageBuffer\" %rpi : f32\n"
      << "          spirv.Store \"Function\" %v_rstd, %sr0 : f32\n"
      << "          spirv.Branch ^ldd\n"
      << "        ^lds:\n"
      << "          %rps = spirv.AccessChain %b5_f32[%c0, %row] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %sr1 = spirv.Load \"StorageBuffer\" %rps : f32\n"
      << "          spirv.Store \"Function\" %v_rstd, %sr1 : f32\n"
      << "          spirv.Branch ^ldd\n"
      << "        ^ldd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.Branch ^st_d\n"
      << "      ^cmp_st:\n"
      << "        %ln_n = spirv.Load \"Function\" %v_cnt : f32\n"
      << "        %ln_m = spirv.Load \"Function\" %v_mn : f32\n"
      << "        %ln_m2 = spirv.Load \"Function\" %v_m2 : f32\n"
      << "        %ln_ss = spirv.Load \"Function\" %v_ss : f32\n";
  b221::emit_wg128_chan_reduce(out, "nbr", wgR, "%shRed", "%ln_n", "%ln_m", "%ln_m2", "%tn", "%tm",
                               "%tm2");
  b221::emit_wg128_sum(out, "nbs", wgR, "%shRed", "%ln_ss", "%tss", 12);
  out << "        %cmn = spirv.Select %is_rms, %z_f, %tm : i1, f32\n"
      << "        %cvr = spirv.Select %is_rms, %tss, %tm2 : i1, f32\n"
      << "        %cvar = spirv.FMul %cvr, %inv_c : f32\n"
      << "        %cve = spirv.FAdd %cvar, %eps : f32\n"
      << "        %crs = spirv.GL.InverseSqrt %cve : f32\n"
      << "        spirv.Store \"Function\" %v_mean, %cmn : f32\n"
      << "        spirv.Store \"Function\" %v_rstd, %crs : f32\n"
      << "        spirv.Branch ^st_d\n"
      << "      ^st_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %mean = spirv.Load \"Function\" %v_mean : f32\n"
      << "      %rstd = spirv.Load \"Function\" %v_rstd : f32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %stats_only, ^so_go, ^dx_go\n"
      << "      ^so_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^so_w, ^so_wd\n"
      << "        ^so_w:\n"
      << "          %sr2 = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
      << "          %sr21 = spirv.IAdd %sr2, %c1 : i32\n"
      << "          %smp = spirv.AccessChain %b0_f32[%c0, %sr2] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %srp = spirv.AccessChain %b0_f32[%c0, %sr21] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %smp, %mean : f32\n"
      << "          spirv.Store \"StorageBuffer\" %srp, %rstd : f32\n"
      << "          spirv.Branch ^so_wd\n"
      << "        ^so_wd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^bwd_d\n"
      << "      ^dx_go:\n"
      // Pass 2: sum1 = sum(dy*gamma), sum2 = sum(dy*gamma*xhat)
      << "        spirv.Store \"Function\" %v_d1, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_d2, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^p2h\n"
      << "        ^p2h:\n"
      << "          %k2 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %k2_ok = spirv.ULessThan %k2, %cols : i32\n"
      << "          spirv.BranchConditional %k2_ok, ^p2b, ^p2e\n"
      << "        ^p2b:\n"
      << "          %gi2 = spirv.IAdd %rbase, %k2 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "nbdy2", "%b2_f32", "%b2_i16", "%gi2", "%dy_f32", "%dy_bf",
                             "%v_ld");
  out << "          %dyv2 = spirv.Load \"Function\" %v_ld : f32\n"
      << "          spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^hg2, ^hg2d\n"
      << "          ^hg2:\n";
  b220::emit_load_f32_dyn_dt(out, "nbg2", "%b4_f32", "%b4_i16", "%k2", "%x_f32", "%x_bf", "%v_g");
  out << "            spirv.Branch ^hg2d\n"
      << "          ^hg2d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %gv2 = spirv.Load \"Function\" %v_g : f32\n"
      << "          %dyg2 = spirv.FMul %dyv2, %gv2 : f32\n"
      << "          %sx2p = spirv.AccessChain %shX[%k2] : " << wgX << ", i32 -> " << pWgF << "\n"
      << "          %xv2 = spirv.Load \"Workgroup\" %sx2p : f32\n"
      << "          %xc2 = spirv.FSub %xv2, %mean : f32\n"
      << "          %xh2 = spirv.FMul %xc2, %rstd : f32\n"
      << "          %od1 = spirv.Load \"Function\" %v_d1 : f32\n"
      << "          %od2 = spirv.Load \"Function\" %v_d2 : f32\n"
      << "          %nd1 = spirv.FAdd %od1, %dyg2 : f32\n"
      << "          %nd2 = spirv.GL.Fma %dyg2, %xh2, %od2 : f32\n"
      << "          spirv.Store \"Function\" %v_d1, %nd1 : f32\n"
      << "          spirv.Store \"Function\" %v_d2, %nd2 : f32\n"
      << "          %k2n = spirv.IAdd %k2, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %k2n : i32\n"
      << "          spirv.Branch ^p2h\n"
      << "        ^p2e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %ld1 = spirv.Load \"Function\" %v_d1 : f32\n"
      << "        %ld2 = spirv.Load \"Function\" %v_d2 : f32\n";
  b221::emit_wg128_sum(out, "d1s", wgR, "%shRed", "%ld1", "%td1", 0);
  b221::emit_wg128_sum(out, "d2s", wgR, "%shRed", "%ld2", "%td2", 4);
  out << "        %c1_ln = spirv.FMul %td1, %inv_c : f32\n"
      << "        %c1_eff = spirv.Select %is_rms, %z_f, %c1_ln : i1, f32\n"
      << "        %c2_eff = spirv.FMul %td2, %inv_c : f32\n"
      // Pass 3: dx = rstd * (dy*gamma - c1_eff - xhat * c2_eff)
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^p3h\n"
      << "        ^p3h:\n"
      << "          %k3 = spirv.Load \"Function\" %v_k : i32\n"
      << "          %k3_ok = spirv.ULessThan %k3, %cols : i32\n"
      << "          spirv.BranchConditional %k3_ok, ^p3b, ^p3e\n"
      << "        ^p3b:\n"
      << "          %gi3 = spirv.IAdd %rbase, %k3 : i32\n";
  b220::emit_load_f32_dyn_dt(out, "nbdy3", "%b2_f32", "%b2_i16", "%gi3", "%dy_f32", "%dy_bf",
                             "%v_ld");
  out << "          %dyv3 = spirv.Load \"Function\" %v_ld : f32\n"
      << "          spirv.Store \"Function\" %v_g, %one_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_g, ^hg3, ^hg3d\n"
      << "          ^hg3:\n";
  b220::emit_load_f32_dyn_dt(out, "nbg3", "%b4_f32", "%b4_i16", "%k3", "%x_f32", "%x_bf", "%v_g");
  out << "            spirv.Branch ^hg3d\n"
      << "          ^hg3d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %gv3 = spirv.Load \"Function\" %v_g : f32\n"
      << "          %dyg3 = spirv.FMul %dyv3, %gv3 : f32\n"
      << "          %sx3p = spirv.AccessChain %shX[%k3] : " << wgX << ", i32 -> " << pWgF << "\n"
      << "          %xv3 = spirv.Load \"Workgroup\" %sx3p : f32\n"
      << "          %xc3 = spirv.FSub %xv3, %mean : f32\n"
      << "          %xh3 = spirv.FMul %xc3, %rstd : f32\n"
      << "          %nc2 = spirv.FNegate %c2_eff : f32\n"
      << "          %t0 = spirv.FSub %dyg3, %c1_eff : f32\n"
      << "          %t1 = spirv.GL.Fma %xh3, %nc2, %t0 : f32\n"
      << "          %dxv = spirv.FMul %rstd, %t1 : f32\n";
  b220::emit_store_f32_dyn_dt(out, "nbdx", "%b0_f32", "%b0_i16", "%gi3", "%dxv", "%dx_f32",
                              "%dx_bf");
  out << "          %k3n = spirv.IAdd %k3, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %k3n : i32\n"
      << "          spirv.Branch ^p3h\n"
      << "        ^p3e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^bwd_d\n"
      << "      ^bwd_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shX, @shRed, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg2_f32, @arg2_i16, "
      << "@arg3_f32, @arg3_i16, @arg4_f32, @arg4_i16, @arg5_f32, "
      << "@arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
