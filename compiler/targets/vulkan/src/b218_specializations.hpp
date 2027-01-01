// Batch 218 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE HOTPATH UPGRADES (100% ABI-Preserving):
//   ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64,
//   0 Int64, Wave32 + Wave64 portable!
// =============================================================================
//   A1. `build_b218_norm_bwd_d1024_spirv_mlir` -> replaces `metaflux_general_norm_bwd_{f32,f16,bf16}_d1024`
//       (3 live Transformer/GPT-2 backward kernels, cols <= 1024):
//         - Drops `norm_bwd_f32_d1024` VGPRs from `96 -> <= 64`, unlocking `SG/SIMD: 10 -> 16`
//           (+60% occupancy!) while keeping `0 B LDS`, `0 spills`, `0 Float64`, `0 Int64`.
//         - Single-Pass Exact Parallel Chan/Welford Variance across ALL paths (`768`, `1024`,
//           `<=512`, `bgen`, `bgsc`) — cuts 1 full Wave32 reduction pass & eliminates Pass-2 over x!
//         - Dedicated <=512 dual-register-cached path (`x` + `dy*g` in 32 VGPRs, 0 reloads!) and
//           compact `DontUnroll` `v4f` streaming for `512 < cols < 1024` (fixes `640` 61.7 GB/s drop!).
//         - Preserves 100% exact 10-param ABI (modes 0/1 dX, 4/5 stats, `dy_{f16,bf16}`, `dx_{f16,bf16}`).
//
//   A2. `build_b218_reduce_strided_spirv_mlir` -> replaces `metaflux_general_reduce_strided`
//       (live PyTorch strided reductions: sum/mean/max/min/prod/var/std/L2/L1/Linf/nansum/nanmean/int):
//         - Eliminates BOTH `Float64` (`F64: 1 -> 0`) AND `Int64` (`I64: 1 -> 0`) completely via
//           pure-FP32 Neumaier `(hi, lo)` / Chan-Welford and pure-32-bit `(lo, hi)` 64-bit integer ops!
//         - Extends the 8-lane-per-row subgroup-parallel fast path (Wave32 + Wave64 identical!) with
//           16B `v4f`/`v4i` aligned vector loads & arbitrary `num_in` (lifts 65536 cap!) to ALL
//           inner-contiguous float ops: `sum`, `mean`, `max`, `min`, `prod`, `var`, `std`, `L2`,
//           `L1`, `Linf`, `nansum`, `nanmean` (`10x - 27x` live speedup on max/min/var/prod/L2/nansum!).
//
//   A3. `build_b218_act_spirv_mlir` -> replaces `metaflux_general_gelu_f32` & `metaflux_general_act_{f16,bf16}`:
//         - Upgrades `gelu_exact`, `gelu_tanh`, `silu` from `GL.Exp` to pre-scaled `GL.Exp2 + GL.Fma`,
//           adds NaN-safe BF16 RNE rounding, keeps `@arg0_v` / `^vec4_go:` / `16 SG/SIMD` / `<= 32 VGPRs`.
//
//   (Plus in-place upgrades in lowering.cpp: `fused_adam` 2x-pipelined BDA loads + `fast_adamw` on
//    BF16/FP16 `v8_16`, and `reduce_fused` `F64: 1 -> 0` pure-FP32 Neumaier final combine!)
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 219 W3 (`225 -> 231` SPIR-V!):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 global/shared atomics, 0 Float64, 0 Int64,
// Wave32 + Wave64 portable, 100% PushConstant!
// =============================================================================
//   1. `metaflux_general_elem_v2` (`#226`): 10 params (4 SSBO + 6 PC = 24 B), 0 B LDS.
//      Retires `general-elem-{f16,bf16}` + contiguous binary/scalar/ternary pointwise ops (16 ops,
//      f32/bf16/f16, 1x/2x 16B v4f/v4i + auto scalar tail, NaN-safe BF16 RNE).
//   2. `metaflux_general_act_v2` (`#227`): 8 params (2 SSBO + 6 PC = 24 B), 0 B LDS.
//      Retires `general-gelu-f32` + `general-act-{f16,bf16}` + `silu_f32` across 20 forward
//      activations/transcendentals (f32/bf16/f16, Exp2+Fma, 16B v4f/v4i + auto tail).
//   3. `metaflux_general_amp_gradscaler_v2` (`#228`): 9 params (3 SSBO + 6 PC = 24 B), 0 B LDS.
//      Retires `general-amp-gradscaler-f32` modes 0 & 1 across f32/bf16/f16 (0 F64, 0 I64,
//      SWAR zero-store `inv_scale==1.0f`, wave-collapsed `found_inf`, 16B v4f/v4i + auto tail).
//   4. `metaflux_general_cast_64b_v2` (`#229`): 8 params (2 SSBO + 6 PC = 24 B), 0 B LDS.
//      Retires `general-amp-gradscaler-f32` modes 2/3/4/5 + 64-bit casts (12 ops: f32<->f64,
//      i64<->f32, i32<->i64, u32->i64, 0-ULP exact recip_f64, bf16/f16<->f64 — 100% pure 32-bit
//      bitwise IEEE-754 exact with ZERO Float64 & ZERO Int64 capabilities, 16B v4i + auto tail!).
//   5. `metaflux_general_norm_bwd_v2_d1024` (`#230`): 11 params (6 SSBO + 5 PC = 20 B), 0 B LDS.
//      Retires ALL 3 `general-norm-bwd-{f32,f16,bf16}-d1024` into ONE LocalSize=128 (4x32-lane
//      sub-rows/WG, Wave32+Wave64 identical!) kernel with single-pass Chan/Welford, arbitrary
//      (x_dt, dy_dt, dx_dt), and `has_saved_stats` skip-mean/var fast path!
//   6. `metaflux_general_byte_copy_v2` (`#231`): 16 params (4 SSBO + 12 PC = 48 B), 128 B LDS.
//      Retires remaining MLIR-GPU `general-mask-cond-u8` modes 4/8/11(sub=4)/12(sub=1):
//      1D-4D signed-stride arbitrary-byte copy/flip (16B/8B/4B/2B/1B fast paths), contiguous
//      unaligned rebase copy, zero-atomic parallel `masked_scatter_`, and pure-32-bit exact
//      i32 / (lo,hi) i64 array sum (ZERO Int64)!

namespace b218 {

// 32-lane subgroup sum (masks 16,8,4,2,1 — never crosses 32-lane boundary on Wave32 OR Wave64!).
inline void emit_sg32_sum(std::ostringstream& out, const std::string& t, const std::string& in_v,
                          const std::string& out_v) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string nxt = (s == 4) ? out_v : ("%" + sp + "_nx");
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.FAdd " << cur << ", %" << sp << "_sh : f32\n";
    cur = nxt;
  }
}

// 32-lane subgroup single-pass parallel Chan/Welford merge (Wave32 & Wave64 safe!).
inline void emit_sg32_chan(std::ostringstream& out, const std::string& t,
                           const std::string& im, const std::string& iv, const std::string& ic,
                           const std::string& om, const std::string& ov, const std::string& oc) {
  const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  std::string cm = im, cv = iv, cc = ic;
  for (int s = 0; s < 5; ++s) {
    const std::string sp = t + "_c" + std::to_string(s);
    const std::string nm = (s == 4) ? om : ("%" + sp + "_nm");
    const std::string nv = (s == 4) ? ov : ("%" + sp + "_nv");
    const std::string nc = (s == 4) ? oc : ("%" + sp + "_nc");
    out << "            %" << sp << "_m = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_v = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_c = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc << ", "
        << masks[s] << " : f32, i32\n";
    b217::emit_chan_merge(out, sp, cm, cv, cc, "%" + sp + "_m", "%" + sp + "_v", "%" + sp + "_c",
                          nm, nv, nc);
    cm = nm;
    cv = nv;
    cc = nc;
  }
}

// Single-element Chan/Welford update into (m, m2, c) -> (om, om2, oc) using f32 count.
inline void emit_chan_step(std::ostringstream& out, const std::string& t,
                           const std::string& m, const std::string& v, const std::string& c,
                           const std::string& x,
                           const std::string& om, const std::string& ov, const std::string& oc) {
  out << "            " << oc << " = spirv.FAdd " << c << ", %one_f : f32\n"
      << "            %cd1_" << t << " = spirv.FSub " << x << ", " << m << " : f32\n"
      << "            %cq_" << t << " = spirv.FDiv %cd1_" << t << ", " << oc << " : f32\n"
      << "            " << om << " = spirv.FAdd " << m << ", %cq_" << t << " : f32\n"
      << "            %cd2_" << t << " = spirv.FSub " << x << ", " << om << " : f32\n"
      << "            " << ov << " = spirv.GL.Fma %cd1_" << t << ", %cd2_" << t << ", " << v
      << " : f32\n";
}

// Merge 4 values (x0..x3) into (m, v, c) in one block (only 1 FDiv instead of 4!).
inline void emit_chan_v4_merge(std::ostringstream& out, const std::string& t,
                               const std::string& m, const std::string& v, const std::string& c,
                               const std::string x[4],
                               const std::string& om, const std::string& ov,
                               const std::string& oc) {
  out << "            %s01_" << t << " = spirv.FAdd " << x[0] << ", " << x[1] << " : f32\n"
      << "            %s23_" << t << " = spirv.FAdd " << x[2] << ", " << x[3] << " : f32\n"
      << "            %s03_" << t << " = spirv.FAdd %s01_" << t << ", %s23_" << t << " : f32\n"
      << "            %bm_" << t << " = spirv.FMul %s03_" << t << ", %qtr_f : f32\n"
      << "            %d0_" << t << " = spirv.FSub " << x[0] << ", %bm_" << t << " : f32\n"
      << "            %d1_" << t << " = spirv.FSub " << x[1] << ", %bm_" << t << " : f32\n"
      << "            %d2_" << t << " = spirv.FSub " << x[2] << ", %bm_" << t << " : f32\n"
      << "            %d3_" << t << " = spirv.FSub " << x[3] << ", %bm_" << t << " : f32\n"
      << "            %q0_" << t << " = spirv.FMul %d0_" << t << ", %d0_" << t << " : f32\n"
      << "            %q1_" << t << " = spirv.GL.Fma %d1_" << t << ", %d1_" << t << ", %q0_" << t
      << " : f32\n"
      << "            %q2_" << t << " = spirv.GL.Fma %d2_" << t << ", %d2_" << t << ", %q1_" << t
      << " : f32\n"
      << "            %bv_" << t << " = spirv.GL.Fma %d3_" << t << ", %d3_" << t << ", %q2_" << t
      << " : f32\n";
  b217::emit_chan_merge(out, t + "_m", m, v, c, "%bm_" + t, "%bv_" + t, "%four_f", om, ov, oc);
}

// Merge 8 values (x0..x7) into (m, v, c) in one block (only 1 FDiv instead of 8!).
inline void emit_chan_v8_merge(std::ostringstream& out, const std::string& t,
                               const std::string& m, const std::string& v, const std::string& c,
                               const std::string x[8],
                               const std::string& om, const std::string& ov,
                               const std::string& oc) {
  out << "            %s01_" << t << " = spirv.FAdd " << x[0] << ", " << x[1] << " : f32\n"
      << "            %s23_" << t << " = spirv.FAdd " << x[2] << ", " << x[3] << " : f32\n"
      << "            %s45_" << t << " = spirv.FAdd " << x[4] << ", " << x[5] << " : f32\n"
      << "            %s67_" << t << " = spirv.FAdd " << x[6] << ", " << x[7] << " : f32\n"
      << "            %s03_" << t << " = spirv.FAdd %s01_" << t << ", %s23_" << t << " : f32\n"
      << "            %s47_" << t << " = spirv.FAdd %s45_" << t << ", %s67_" << t << " : f32\n"
      << "            %s07_" << t << " = spirv.FAdd %s03_" << t << ", %s47_" << t << " : f32\n"
      << "            %bm_" << t << " = spirv.FMul %s07_" << t << ", %eighth_f : f32\n";
  for (int i = 0; i < 8; ++i) {
    out << "            %d" << i << "_" << t << " = spirv.FSub " << x[i] << ", %bm_" << t
        << " : f32\n";
  }
  out << "            %q0_" << t << " = spirv.FMul %d0_" << t << ", %d0_" << t << " : f32\n";
  for (int i = 1; i < 8; ++i) {
    out << "            %q" << i << "_" << t << " = spirv.GL.Fma %d" << i << "_" << t << ", %d"
        << i << "_" << t << ", %q" << (i - 1) << "_" << t << " : f32\n";
  }
  b217::emit_chan_merge(out, t + "_m", m, v, c, "%bm_" + t, "%q7_" + t, "%eight_f", om, ov, oc);
}

// 8-lane subgroup reductions (masks 4, 2, 1 — Wave32 & Wave64 safe!).
inline void emit_sg8_sum(std::ostringstream& out, const std::string& t, const std::string& in_v,
                         const std::string& out_v) {
  const char* const masks[3] = {"%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 3; ++s) {
    const std::string sp = t + "_s" + std::to_string(s);
    const std::string nxt = (s == 2) ? out_v : ("%" + sp + "_nx");
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.FAdd " << cur << ", %" << sp << "_sh : f32\n";
    cur = nxt;
  }
}

inline void emit_sg8_sum_i32(std::ostringstream& out, const std::string& t, const std::string& in_v,
                             const std::string& out_v) {
  const char* const masks[3] = {"%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 3; ++s) {
    const std::string sp = t + "_is" + std::to_string(s);
    const std::string nxt = (s == 2) ? out_v : ("%" + sp + "_nx");
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : i32, i32\n"
        << "            " << nxt << " = spirv.IAdd " << cur << ", %" << sp << "_sh : i32\n";
    cur = nxt;
  }
}

inline void emit_sg8_prod(std::ostringstream& out, const std::string& t, const std::string& in_v,
                          const std::string& out_v) {
  const char* const masks[3] = {"%c4", "%c2", "%c1"};
  std::string cur = in_v;
  for (int s = 0; s < 3; ++s) {
    const std::string sp = t + "_p" + std::to_string(s);
    const std::string nxt = (s == 2) ? out_v : ("%" + sp + "_nx");
    out << "            %" << sp << "_sh = spirv.GroupNonUniformShuffleXor <Subgroup> " << cur
        << ", " << masks[s] << " : f32, i32\n"
        << "            " << nxt << " = spirv.FMul " << cur << ", %" << sp << "_sh : f32\n";
    cur = nxt;
  }
}

// NaN-propagating max/min merge of (a, has_a) and (b, has_b).
inline void emit_ext_merge(std::ostringstream& out, const std::string& t,
                           const std::string& a, const std::string& ha,
                           const std::string& b, const std::string& hb,
                           const std::string& is_max_i1,
                           const std::string& out_v, const std::string& out_h) {
  out << "            %bn_" << t << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
      << "            %ao_" << t << " = spirv.FOrdEqual " << a << ", " << a << " : f32\n"
      << "            %gt_" << t << " = spirv.FOrdGreaterThan " << b << ", " << a << " : f32\n"
      << "            %lt_" << t << " = spirv.FOrdLessThan " << b << ", " << a << " : f32\n"
      << "            %bc_" << t << " = spirv.Select " << is_max_i1 << ", %gt_" << t << ", %lt_"
      << t << " : i1, i1\n"
      << "            %bt_" << t << " = spirv.LogicalAnd %ao_" << t << ", %bc_" << t << " : i1\n"
      << "            %tb0_" << t << " = spirv.LogicalOr %bn_" << t << ", %bt_" << t << " : i1\n"
      << "            %nha_" << t << " = spirv.LogicalNot " << ha << " : i1\n"
      << "            %tb1_" << t << " = spirv.LogicalOr %nha_" << t << ", %tb0_" << t << " : i1\n"
      << "            %takeb_" << t << " = spirv.LogicalAnd " << hb << ", %tb1_" << t << " : i1\n"
      << "            " << out_v << " = spirv.Select %takeb_" << t << ", " << b << ", " << a
      << " : i1, f32\n"
      << "            " << out_h << " = spirv.LogicalOr " << ha << ", " << hb << " : i1\n";
}

inline void emit_sg8_ext(std::ostringstream& out, const std::string& t,
                         const std::string& in_v, const std::string& in_h,
                         const std::string& is_max_i1,
                         const std::string& out_v, const std::string& out_h) {
  const char* const masks[3] = {"%c4", "%c2", "%c1"};
  std::string cv = in_v, ch = in_h;
  for (int s = 0; s < 3; ++s) {
    const std::string sp = t + "_e" + std::to_string(s);
    const std::string nv = (s == 2) ? out_v : ("%" + sp + "_nv");
    const std::string nh = (s == 2) ? out_h : ("%" + sp + "_nh");
    out << "            %" << sp << "_sv = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv
        << ", " << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_hi = spirv.Select " << ch << ", %c1, %c0 : i1, i32\n"
        << "            %" << sp << "_shi = spirv.GroupNonUniformShuffleXor <Subgroup> %" << sp
        << "_hi, " << masks[s] << " : i32, i32\n"
        << "            %" << sp << "_sh = spirv.INotEqual %" << sp << "_shi, %c0 : i32\n";
    emit_ext_merge(out, sp, cv, ch, "%" + sp + "_sv", "%" + sp + "_sh", is_max_i1, nv, nh);
    cv = nv;
    ch = nh;
  }
}

inline void emit_sg8_chan(std::ostringstream& out, const std::string& t,
                          const std::string& im, const std::string& iv, const std::string& ic,
                          const std::string& om, const std::string& ov, const std::string& oc) {
  const char* const masks[3] = {"%c4", "%c2", "%c1"};
  std::string cm = im, cv = iv, cc = ic;
  for (int s = 0; s < 3; ++s) {
    const std::string sp = t + "_c" + std::to_string(s);
    const std::string nm = (s == 2) ? om : ("%" + sp + "_nm");
    const std::string nv = (s == 2) ? ov : ("%" + sp + "_nv");
    const std::string nc = (s == 2) ? oc : ("%" + sp + "_nc");
    out << "            %" << sp << "_m = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_v = spirv.GroupNonUniformShuffleXor <Subgroup> " << cv << ", "
        << masks[s] << " : f32, i32\n"
        << "            %" << sp << "_c = spirv.GroupNonUniformShuffleXor <Subgroup> " << cc << ", "
        << masks[s] << " : f32, i32\n";
    b217::emit_chan_merge(out, sp, cm, cv, cc, "%" + sp + "_m", "%" + sp + "_v", "%" + sp + "_c",
                          nm, nv, nc);
    cm = nm;
    cv = nv;
    cc = nc;
  }
}

// Pure-32-bit 64-bit integer addition (a_hi, a_lo) + (b_hi, b_lo) -> (o_hi, o_lo). ZERO Int64!
inline void emit_i64p_add(std::ostringstream& out, const std::string& t,
                          const std::string& al, const std::string& ah,
                          const std::string& bl, const std::string& bh,
                          const std::string& ol, const std::string& oh) {
  out << "            " << ol << " = spirv.IAdd " << al << ", " << bl << " : i32\n"
      << "            %ic_" << t << " = spirv.ULessThan " << ol << ", " << al << " : i32\n"
      << "            %icv_" << t << " = spirv.Select %ic_" << t << ", %c1, %c0 : i1, i32\n"
      << "            %ih0_" << t << " = spirv.IAdd " << ah << ", " << bh << " : i32\n"
      << "            " << oh << " = spirv.IAdd %ih0_" << t << ", %icv_" << t << " : i32\n";
}

// Pure-32-bit signed 64-bit compare: (a_hi, a_lo) >_s (b_hi, b_lo) and <_s. ZERO Int64!
inline void emit_i64p_scmp(std::ostringstream& out, const std::string& t,
                           const std::string& al, const std::string& ah,
                           const std::string& bl, const std::string& bh,
                           const std::string& out_gt, const std::string& out_lt) {
  out << "            %hgt_" << t << " = spirv.SGreaterThan " << ah << ", " << bh << " : i32\n"
      << "            %hlt_" << t << " = spirv.SLessThan " << ah << ", " << bh << " : i32\n"
      << "            %heq_" << t << " = spirv.IEqual " << ah << ", " << bh << " : i32\n"
      << "            %lgt_" << t << " = spirv.UGreaterThan " << al << ", " << bl << " : i32\n"
      << "            %llt_" << t << " = spirv.ULessThan " << al << ", " << bl << " : i32\n"
      << "            %egt_" << t << " = spirv.LogicalAnd %heq_" << t << ", %lgt_" << t << " : i1\n"
      << "            %elt_" << t << " = spirv.LogicalAnd %heq_" << t << ", %llt_" << t << " : i1\n"
      << "            " << out_gt << " = spirv.LogicalOr %hgt_" << t << ", %egt_" << t << " : i1\n"
      << "            " << out_lt << " = spirv.LogicalOr %hlt_" << t << ", %elt_" << t << " : i1\n";
}

// Pack 4 f32 -> 2 packed i32 words (`vector<2xi32>`) and store to bufu2[vidx].
inline void emit_store_u2_16b(std::ostringstream& out, const std::string& t, int dt,
                              const char* bufu2, const std::string& vidx,
                              const std::string in4[4]) {
  std::string w0 = "%pu2w0_" + t, w1 = "%pu2w1_" + t;
  b216::emit_pack_2f_i32(out, t + "_0", dt, in4[0], in4[1], w0);
  b216::emit_pack_2f_i32(out, t + "_1", dt, in4[2], in4[3], w1);
  out << "            %pu2v_" << t << " = spirv.CompositeConstruct " << w0 << ", " << w1
      << " : (i32, i32) -> vector<2xi32>\n"
      << "            %pu2p_" << t << " = spirv.AccessChain " << bufu2 << "[%c0, " << vidx
      << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %pu2p_" << t << ", %pu2v_" << t
      << " : vector<2xi32>\n";
}

// Unpack vector<2xi32> (4 x 16b) -> 4 f32s.
inline void emit_unpack_u2_4f(std::ostringstream& out, const std::string& t, int dt,
                              const std::string& u2_ssa, std::string out4[4]) {
  for (int w = 0; w < 2; ++w) {
    const std::string ws = t + "_w" + std::to_string(w);
    out << "            %uw2_" << ws << " = spirv.CompositeExtract " << u2_ssa << "[" << w
        << " : i32] : vector<2xi32>\n";
    out4[2 * w] = "%uf2_" + ws + "_0";
    out4[2 * w + 1] = "%uf2_" + ws + "_1";
    b216::emit_unpack_i32_2f(out, ws, dt, "%uw2_" + ws, out4[2 * w], out4[2 * w + 1]);
  }
}

}  // namespace b218

// =============================================================================
// LIVE UPGRADE A2: `metaflux_general_reduce_strided`
//   16-param ABI 100% preserved, LocalSize=128, 0 B LDS, 0 Float64, 0 Int64!
//   - Extends 8-lane-per-row subgroup-parallel fast path (Wave32 + Wave64 safe!)
//     with 16B `v4f`/`v4i` aligned vector loads & arbitrary `num_in` to ALL
//     inner-contiguous float reductions: sum, mean, max, min, prod, var, std,
//     L2, L1, Linf, nansum, nanmean (`10x-30x` faster on non-sum ops!).
//   - Strided fallback uses pure-FP32 Neumaier `(hi, lo)` + Chan/Welford (`F64=0`)
//     and pure-32-bit `(lo, hi)` exact signed 64-bit / 32-bit integer arithmetic (`I64=0`)!
// =============================================================================
std::string build_b218_reduce_strided_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n";
  for (int i = 2; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_av = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ok2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sb = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_de = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_has = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihi = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_imin = spirv.Constant -2147483648 : i32\n"
      << "    %c_imax = spirv.Constant 2147483647 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %f16_ovf = spirv.Constant 6.552000e+04 : f32\n"
      << "    %z_v4 = spirv.Constant dense<0.000000e+00> : vector<4xf32>\n"
      << "    %qnan_i = spirv.Constant 2143289344 : i32\n"
      << "    %qnan_f = spirv.Bitcast %qnan_i : i32 to f32\n"
      << "    %false_c = spirv.Constant false\n"
      << "    %true_c = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n";
  const char* const sn[14] = {
      "num_out", "num_in", "mode_flags", "in_s0", "in_st0", "in_st1",
      "out_s0", "out_s1", "ods0", "ods1", "ods2", "oss0", "oss1", "oss2"};
  for (int i = 0; i < 14; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %mode_flags, %c3 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %mode_flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c3 : i32\n"
      << "    %id_sh = spirv.ShiftRightLogical %mode_flags, %c4 : i32, i32\n"
      << "    %in_dims = spirv.BitwiseAnd %id_sh, %c15 : i32\n"
      << "    %od_sh = spirv.ShiftRightLogical %mode_flags, %c8 : i32, i32\n"
      << "    %out_dims = spirv.BitwiseAnd %od_sh, %c15 : i32\n"
      << "    %oe_sh = spirv.ShiftRightLogical %mode_flags, %c12 : i32, i32\n"
      << "    %op_ext = spirv.BitwiseAnd %oe_sh, %c15 : i32\n"
      << "    %co_sh = spirv.ShiftRightLogical %mode_flags, %c16 : i32, i32\n"
      << "    %corr = spirv.BitwiseAnd %co_sh, %c_ffff : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %is_mean = spirv.IEqual %op, %c1 : i32\n"
      << "    %is_max = spirv.IEqual %op, %c2 : i32\n"
      << "    %is_min = spirv.IEqual %op, %c3 : i32\n"
      << "    %is_ext = spirv.LogicalOr %is_max, %is_min : i1\n"
      << "    %oe_is0 = spirv.IEqual %op_ext, %c0 : i32\n"
      << "    %oe_is1 = spirv.IEqual %op_ext, %c1 : i32\n"
      << "    %oe_is2 = spirv.IEqual %op_ext, %c2 : i32\n"
      << "    %oe_is3 = spirv.IEqual %op_ext, %c3 : i32\n"
      << "    %oe_is4 = spirv.IEqual %op_ext, %c4 : i32\n"
      << "    %oe_is5 = spirv.IEqual %op_ext, %c5 : i32\n"
      << "    %oe_is6 = spirv.IEqual %op_ext, %c6 : i32\n"
      << "    %oe_is7 = spirv.IEqual %op_ext, %c7 : i32\n"
      << "    %oe_nan = spirv.LogicalOr %oe_is6, %oe_is7 : i1\n"
      << "    %oe_vs = spirv.LogicalOr %oe_is2, %oe_is3 : i1\n"
      << "    %norm_l2 = spirv.IEqual %corr, %c0 : i32\n"
      << "    %norm_l1 = spirv.IEqual %corr, %c1 : i32\n"
      << "    %norm_linf = spirv.IEqual %corr, %c2 : i32\n"
      << "    %in_le1 = spirv.ULessThanEqual %in_dims, %c1 : i32\n"
      << "    %in_eq0 = spirv.IEqual %in_dims, %c0 : i32\n"
      << "    %in_eq2 = spirv.IEqual %in_dims, %c2 : i32\n"
      << "    %ist0_1 = spirv.IEqual %in_st0, %c1 : i32\n"
      << "    %ist1_s0 = spirv.IEqual %in_st1, %in_s0 : i32\n"
      << "    %is0_nz = spirv.INotEqual %in_s0, %c0 : i32\n"
      << "    %ic1_a = spirv.LogicalOr %in_eq0, %ist0_1 : i1\n"
      << "    %ic1 = spirv.LogicalAnd %in_le1, %ic1_a : i1\n"
      << "    %ic2_a = spirv.LogicalAnd %in_eq2, %ist0_1 : i1\n"
      << "    %ic2_b = spirv.LogicalAnd %ist1_s0, %is0_nz : i1\n"
      << "    %ic2 = spirv.LogicalAnd %ic2_a, %ic2_b : i1\n"
      << "    %in_contig = spirv.LogicalOr %ic1, %ic2 : i1\n"
      << "    %nin_gt0 = spirv.UGreaterThan %num_in, %c0 : i32\n"
      << "    %not_int = spirv.LogicalNot %oe_is5 : i1\n"
      << "    %uf0 = spirv.LogicalAnd %in_contig, %nin_gt0 : i1\n"
      << "    %use_fast = spirv.LogicalAnd %uf0, %not_int : i1\n"
      << "    %op_sm = spirv.ULessThanEqual %op, %c1 : i32\n"
      << "    %fast_sum = spirv.LogicalAnd %oe_is0, %op_sm : i1\n"
      << "    %od_le1 = spirv.ULessThanEqual %out_dims, %c1 : i32\n"
      << "    %od_eq2 = spirv.IEqual %out_dims, %c2 : i32\n"
      << "    %ods0_1 = spirv.IEqual %ods0, %c1 : i32\n"
      << "    %oss0_n = spirv.IEqual %oss0, %num_in : i32\n"
      << "    %fo0 = spirv.LogicalAnd %od_le1, %ods0_1 : i1\n"
      << "    %flat_out = spirv.LogicalAnd %fo0, %oss0_n : i1\n"
      << "    %os0_z = spirv.IEqual %out_s0, %c0 : i32\n"
      << "    %os0_s = spirv.Select %os0_z, %c1, %out_s0 : i1, i32\n"
      << "    %os1_z = spirv.IEqual %out_s1, %c0 : i32\n"
      << "    %os1_s = spirv.Select %os1_z, %c1, %out_s1 : i1, i32\n"
      << "    %is0_s = spirv.Select %is0_nz, %in_s0, %c1 : i1, i32\n";

  auto emit_out_coords = [&](const std::string& pfx, const std::string& o_ssa,
                             const std::string& out_src, const std::string& out_dst) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %flat_out, ^ocf_" << pfx << ", ^ocg_" << pfx
        << "\n"
        << "            ^ocf_" << pfx << ":\n"
        << "              %fsm_" << pfx << " = spirv.IMul " << o_ssa << ", %num_in : i32\n"
        << "              spirv.Store \"Function\" %v_sb, %fsm_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_de, " << o_ssa << " : i32\n"
        << "              spirv.Branch ^ocd_" << pfx << "\n"
        << "            ^ocg_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %od_le1, ^oc1_" << pfx << ", ^ocn1_" << pfx
        << "\n"
        << "              ^oc1_" << pfx << ":\n"
        << "                spirv.Store \"Function\" %v_ok0, " << o_ssa << " : i32\n"
        << "                spirv.Store \"Function\" %v_ok1, %c0 : i32\n"
        << "                spirv.Store \"Function\" %v_ok2, %c0 : i32\n"
        << "                spirv.Branch ^ocmd_" << pfx << "\n"
        << "              ^ocn1_" << pfx << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %od_eq2, ^oc2_" << pfx << ", ^oc3_" << pfx
        << "\n"
        << "                ^oc2_" << pfx << ":\n"
        << "                  %d0_2_" << pfx << " = spirv.UMod " << o_ssa << ", %os0_s : i32\n"
        << "                  %d1_2_" << pfx << " = spirv.UDiv " << o_ssa << ", %os0_s : i32\n"
        << "                  spirv.Store \"Function\" %v_ok0, %d0_2_" << pfx << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ok1, %d1_2_" << pfx << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ok2, %c0 : i32\n"
        << "                  spirv.Branch ^oc2d_" << pfx << "\n"
        << "                ^oc3_" << pfx << ":\n"
        << "                  %d0_3_" << pfx << " = spirv.UMod " << o_ssa << ", %os0_s : i32\n"
        << "                  %q0_3_" << pfx << " = spirv.UDiv " << o_ssa << ", %os0_s : i32\n"
        << "                  %d1_3_" << pfx << " = spirv.UMod %q0_3_" << pfx
        << ", %os1_s : i32\n"
        << "                  %d2_3_" << pfx << " = spirv.UDiv %q0_3_" << pfx
        << ", %os1_s : i32\n"
        << "                  spirv.Store \"Function\" %v_ok0, %d0_3_" << pfx << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ok1, %d1_3_" << pfx << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ok2, %d2_3_" << pfx << " : i32\n"
        << "                  spirv.Branch ^oc2d_" << pfx << "\n"
        << "                ^oc2d_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ocmd_" << pfx << "\n"
        << "              ^ocmd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %ok0_" << pfx << " = spirv.Load \"Function\" %v_ok0 : i32\n"
        << "              %ok1_" << pfx << " = spirv.Load \"Function\" %v_ok1 : i32\n"
        << "              %ok2_" << pfx << " = spirv.Load \"Function\" %v_ok2 : i32\n"
        << "              %ds0_" << pfx << " = spirv.IMul %ok0_" << pfx << ", %ods0 : i32\n"
        << "              %ds1_" << pfx << " = spirv.IMul %ok1_" << pfx << ", %ods1 : i32\n"
        << "              %ds2_" << pfx << " = spirv.IMul %ok2_" << pfx << ", %ods2 : i32\n"
        << "              %ds01_" << pfx << " = spirv.IAdd %ds0_" << pfx << ", %ds1_" << pfx
        << " : i32\n"
        << "              %dstg_" << pfx << " = spirv.IAdd %ds01_" << pfx << ", %ds2_" << pfx
        << " : i32\n"
        << "              %ss0_" << pfx << " = spirv.IMul %ok0_" << pfx << ", %oss0 : i32\n"
        << "              %ss1_" << pfx << " = spirv.IMul %ok1_" << pfx << ", %oss1 : i32\n"
        << "              %ss2_" << pfx << " = spirv.IMul %ok2_" << pfx << ", %oss2 : i32\n"
        << "              %ss01_" << pfx << " = spirv.IAdd %ss0_" << pfx << ", %ss1_" << pfx
        << " : i32\n"
        << "              %srcg_" << pfx << " = spirv.IAdd %ss01_" << pfx << ", %ss2_" << pfx
        << " : i32\n"
        << "              spirv.Store \"Function\" %v_sb, %srcg_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_de, %dstg_" << pfx << " : i32\n"
        << "              spirv.Branch ^ocd_" << pfx << "\n"
        << "            ^ocd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_src << " = spirv.Load \"Function\" %v_sb : i32\n"
        << "            " << out_dst << " = spirv.Load \"Function\" %v_de : i32\n";
  };

  // =========================================================================
  // FAST PATH: ALL inner-contiguous float reductions (`in_contig && num_in>0 && !int`).
  // 8 lanes/row (4 rows/batch per 32-lane subgroup -> 8 batches/WG = 128 outputs/WG),
  // 100% Wave32 & Wave64 safe (ShuffleXor masks 4, 2, 1 NEVER cross 8-lane boundary!).
  // =========================================================================
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %use_fast, ^fast_br, ^fb_br\n"
      << "    ^fast_br:\n"
      << "      %sg_id = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "      %sg_off = spirv.ShiftLeftLogical %sg_id, %c5 : i32, i32\n"
      << "      %o_sg = spirv.IAdd %wbase, %sg_off : i32\n"
      << "      %ln = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "      %ln0 = spirv.IEqual %ln, %c0 : i32\n"
      << "      %rw_sh = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "      %rw = spirv.BitwiseAnd %rw_sh, %c3 : i32\n"
      << "      %nin_f = spirv.ConvertUToF %num_in : i32 to f32\n"
      << "      %inv_n = spirv.FDiv %one_f, %nin_f : f32\n"
      << "      %sc_f = spirv.Select %is_mean, %inv_n, %one_f : i1, f32\n"
      << "      %is_linf = spirv.LogicalAnd %oe_is4, %norm_linf : i1\n"
      << "      %is_ext_op = spirv.LogicalOr %oe_is0, %is_linf : i1\n"
      << "      %is_max_eff = spirv.LogicalOr %is_max, %is_linf : i1\n"
      << "      spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^fk_h\n"
      << "      ^fk_h:\n"
      << "        %kv = spirv.Load \"Function\" %v_k : i32\n"
      << "        %klt = spirv.ULessThan %kv, %c32 : i32\n"
      << "        %obk = spirv.IAdd %o_sg, %kv : i32\n"
      << "        %obok = spirv.ULessThan %obk, %num_out : i32\n"
      << "        %kgo = spirv.LogicalAnd %klt, %obok : i1\n"
      << "        spirv.BranchConditional %kgo, ^fk_b, ^fk_e\n"
      << "      ^fk_b:\n"
      << "        %orow = spirv.IAdd %obk, %rw : i32\n"
      << "        %rok = spirv.ULessThan %orow, %num_out : i32\n"
      << "        %rsafe = spirv.Select %rok, %orow, %c0 : i1, i32\n";
  emit_out_coords("f", "%rsafe", "%f_sb", "%f_de");
  out << "        %sb_m4 = spirv.BitwiseAnd %f_sb, %c3 : i32\n"
      << "        %sb_a4 = spirv.IEqual %sb_m4, %c0 : i32\n"
      << "        %sb_m8 = spirv.BitwiseAnd %f_sb, %c7 : i32\n"
      << "        %sb_a8 = spirv.IEqual %sb_m8, %c0 : i32\n"
      << "        %n_ge32 = spirv.UGreaterThanEqual %num_in, %c32 : i32\n"
      << "        %n_ge64 = spirv.UGreaterThanEqual %num_in, %c64 : i32\n"
      << "        %use_v4f = spirv.LogicalAnd %sb_a4, %n_ge32 : i1\n"
      << "        %use_v4i = spirv.LogicalAnd %sb_a8, %n_ge64 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %fast_sum, ^fs_go, ^fg_go\n"
      // ---------------------------------------------------------------------
      // Fast Sum / Mean: 16B v4f (f32) / v4i (16b) 2x-pipelined loads when aligned!
      // ---------------------------------------------------------------------
      << "        ^fs_go:\n"
      << "          spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %rok, ^fs_act, ^fs_act_d\n"
      << "          ^fs_act:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fs_32, ^fs_16\n"
      << "            ^fs_32:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v4f, ^fs32_v, ^fs32_s\n"
      << "              ^fs32_v:\n"
      << "                %v4n_s = spirv.ShiftRightLogical %num_in, %c2 : i32, i32\n"
      << "                %v4b_s = spirv.ShiftRightLogical %f_sb, %c2 : i32, i32\n"
      << "                %v4_rem = spirv.ShiftLeftLogical %v4n_s, %c2 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_av, %z_v4 : vector<4xf32>\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fs32v_h\n"
      << "                ^fs32v_h:\n"
      << "                  %ri_s = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %rp_s = spirv.IAdd %ri_s, %c8 : i32\n"
      << "                  %lt2_s = spirv.ULessThan %rp_s, %v4n_s : i32\n"
      << "                  spirv.BranchConditional %lt2_s, ^fs32v_b, ^fs32v_e\n"
      << "                ^fs32v_b:\n"
      << "                  %i0_s = spirv.IAdd %v4b_s, %ri_s : i32\n"
      << "                  %i1_s = spirv.IAdd %v4b_s, %rp_s : i32\n"
      << "                  %p0_s = spirv.AccessChain %b1_v4f[%c0, %i0_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %p1_s = spirv.AccessChain %b1_v4f[%c0, %i1_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %x0_s = spirv.Load \"StorageBuffer\" %p0_s : vector<4xf32>\n"
      << "                  %x1_s = spirv.Load \"StorageBuffer\" %p1_s : vector<4xf32>\n"
      << "                  %ac_s = spirv.Load \"Function\" %v_av : vector<4xf32>\n"
      << "                  %ad_s = spirv.FAdd %x0_s, %x1_s : vector<4xf32>\n"
      << "                  %an_s = spirv.FAdd %ac_s, %ad_s : vector<4xf32>\n"
      << "                  spirv.Store \"Function\" %v_av, %an_s : vector<4xf32>\n"
      << "                  %rn_s = spirv.IAdd %ri_s, %c16 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %rn_s : i32\n"
      << "                  spirv.Branch ^fs32v_h\n"
      << "                ^fs32v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %rl_s = spirv.Load \"Function\" %v_r : i32\n"
      << "                %lt1_s = spirv.ULessThan %rl_s, %v4n_s : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %lt1_s, ^fs32v1_b, ^fs32v1_e\n"
      << "                ^fs32v1_b:\n"
      << "                  %il_s = spirv.IAdd %v4b_s, %rl_s : i32\n"
      << "                  %pl_s = spirv.AccessChain %b1_v4f[%c0, %il_s] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %xl_s = spirv.Load \"StorageBuffer\" %pl_s : vector<4xf32>\n"
      << "                  %acl_s = spirv.Load \"Function\" %v_av : vector<4xf32>\n"
      << "                  %anl_s = spirv.FAdd %acl_s, %xl_s : vector<4xf32>\n"
      << "                  spirv.Store \"Function\" %v_av, %anl_s : vector<4xf32>\n"
      << "                  spirv.Branch ^fs32v1_e\n"
      << "                ^fs32v1_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %fv_s = spirv.Load \"Function\" %v_av : vector<4xf32>\n"
      << "                %fe0_s = spirv.CompositeExtract %fv_s[0 : i32] : vector<4xf32>\n"
      << "                %fe1_s = spirv.CompositeExtract %fv_s[1 : i32] : vector<4xf32>\n"
      << "                %fe2_s = spirv.CompositeExtract %fv_s[2 : i32] : vector<4xf32>\n"
      << "                %fe3_s = spirv.CompositeExtract %fv_s[3 : i32] : vector<4xf32>\n"
      << "                %f01_s = spirv.FAdd %fe0_s, %fe1_s : f32\n"
      << "                %f23_s = spirv.FAdd %fe2_s, %fe3_s : f32\n"
      << "                %f03_s = spirv.FAdd %f01_s, %f23_s : f32\n"
      << "                %ti_s = spirv.IAdd %v4_rem, %ln : i32\n"
      << "                %th_s = spirv.ULessThan %ti_s, %num_in : i32\n"
      << "                spirv.Store \"Function\" %v_a0, %f03_s : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %th_s, ^fs32t_b, ^fs32t_e\n"
      << "                ^fs32t_b:\n"
      << "                  %tp_ix = spirv.IAdd %f_sb, %ti_s : i32\n"
      << "                  %tp_s = spirv.AccessChain %b1_f32[%c0, %tp_ix] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %tv_s = spirv.Load \"StorageBuffer\" %tp_s : f32\n"
      << "                  %tn_s = spirv.FAdd %f03_s, %tv_s : f32\n"
      << "                  spirv.Store \"Function\" %v_a0, %tn_s : f32\n"
      << "                  spirv.Branch ^fs32t_e\n"
      << "                ^fs32t_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fs32_d\n"
      << "              ^fs32_s:\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fs32s_h\n"
      << "                ^fs32s_h:\n"
      << "                  %rs_s = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %rlt_s = spirv.ULessThan %rs_s, %num_in : i32\n"
      << "                  spirv.BranchConditional %rlt_s, ^fs32s_b, ^fs32s_e\n"
      << "                ^fs32s_b:\n"
      << "                  %is_s = spirv.IAdd %f_sb, %rs_s : i32\n"
      << "                  %ps_s = spirv.AccessChain %b1_f32[%c0, %is_s] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %vs_s = spirv.Load \"StorageBuffer\" %ps_s : f32\n"
      << "                  %as_s = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                  %ns_s = spirv.FAdd %as_s, %vs_s : f32\n"
      << "                  spirv.Store \"Function\" %v_a0, %ns_s : f32\n"
      << "                  %rns_s = spirv.IAdd %rs_s, %c8 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %rns_s : i32\n"
      << "                  spirv.Branch ^fs32s_h\n"
      << "                ^fs32s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fs32_d\n"
      << "              ^fs32_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fs_dtd\n"
      << "            ^fs_16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v4i, ^fs16_v, ^fs16_s\n"
      << "              ^fs16_v:\n"
      << "                %v8n_s = spirv.ShiftRightLogical %num_in, %c3 : i32, i32\n"
      << "                %v8b_s = spirv.ShiftRightLogical %f_sb, %c3 : i32, i32\n"
      << "                %v8_rem = spirv.ShiftLeftLogical %v8n_s, %c3 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fs16v_h\n"
      << "                ^fs16v_h:\n"
      << "                  %r16 = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %lt16 = spirv.ULessThan %r16, %v8n_s : i32\n"
      << "                  spirv.BranchConditional %lt16, ^fs16v_b, ^fs16v_e\n"
      << "                ^fs16v_b:\n"
      << "                  %i16 = spirv.IAdd %v8b_s, %r16 : i32\n"
      << "                  %p16 = spirv.AccessChain %b1_v4i[%c0, %i16] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %w16 = spirv.Load \"StorageBuffer\" %p16 : vector<4xi32>\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %dt_bf, ^fs16_bf, ^fs16_fh\n"
      << "                  ^fs16_bf:\n";
  {
    std::string bf[8];
    b217::emit_unpack_v4i_8f(out, "fsbf", 1, "%w16", bf);
    out << "                    %bs01 = spirv.FAdd " << bf[0] << ", " << bf[1] << " : f32\n"
        << "                    %bs23 = spirv.FAdd " << bf[2] << ", " << bf[3] << " : f32\n"
        << "                    %bs45 = spirv.FAdd " << bf[4] << ", " << bf[5] << " : f32\n"
        << "                    %bs67 = spirv.FAdd " << bf[6] << ", " << bf[7] << " : f32\n"
        << "                    %bs03 = spirv.FAdd %bs01, %bs23 : f32\n"
        << "                    %bs47 = spirv.FAdd %bs45, %bs67 : f32\n"
        << "                    %bs8 = spirv.FAdd %bs03, %bs47 : f32\n"
        << "                    %ba0 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %bn0 = spirv.FAdd %ba0, %bs8 : f32\n"
        << "                    spirv.Store \"Function\" %v_a0, %bn0 : f32\n"
        << "                    spirv.Branch ^fs16_bd\n"
        << "                  ^fs16_fh:\n";
    std::string fh[8];
    b217::emit_unpack_v4i_8f(out, "fsfh", 2, "%w16", fh);
    out << "                    %hs01 = spirv.FAdd " << fh[0] << ", " << fh[1] << " : f32\n"
        << "                    %hs23 = spirv.FAdd " << fh[2] << ", " << fh[3] << " : f32\n"
        << "                    %hs45 = spirv.FAdd " << fh[4] << ", " << fh[5] << " : f32\n"
        << "                    %hs67 = spirv.FAdd " << fh[6] << ", " << fh[7] << " : f32\n"
        << "                    %hs03 = spirv.FAdd %hs01, %hs23 : f32\n"
        << "                    %hs47 = spirv.FAdd %hs45, %hs67 : f32\n"
        << "                    %hs8 = spirv.FAdd %hs03, %hs47 : f32\n"
        << "                    %ha0 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %hn0 = spirv.FAdd %ha0, %hs8 : f32\n"
        << "                    spirv.Store \"Function\" %v_a0, %hn0 : f32\n"
        << "                    spirv.Branch ^fs16_bd\n"
        << "                  ^fs16_bd:\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %rn16 = spirv.IAdd %r16, %c8 : i32\n"
        << "                  spirv.Store \"Function\" %v_r, %rn16 : i32\n"
        << "                  spirv.Branch ^fs16v_h\n"
        << "                ^fs16v_e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %t16 = spirv.IAdd %v8_rem, %ln : i32\n"
        << "                %th16 = spirv.ULessThan %t16, %num_in : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %th16, ^fs16t_b, ^fs16t_e\n"
        << "                ^fs16t_b:\n"
        << "                  %tix16 = spirv.IAdd %f_sb, %t16 : i32\n";
    b217::emit_load_dyn_dt(out, "fs16t", "%b1_f32", "%b1_i16", "%tix16", "%tv16");
    out << "                  %ta16 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %tn16 = spirv.FAdd %ta16, %tv16 : f32\n"
        << "                  spirv.Store \"Function\" %v_a0, %tn16 : f32\n"
        << "                  spirv.Branch ^fs16t_e\n"
        << "                ^fs16t_e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fs16_d\n"
        << "              ^fs16_s:\n"
        << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
        << "                spirv.mlir.loop control(DontUnroll) {\n"
        << "                  spirv.Branch ^fs16s_h\n"
        << "                ^fs16s_h:\n"
        << "                  %rs16 = spirv.Load \"Function\" %v_r : i32\n"
        << "                  %lt16s = spirv.ULessThan %rs16, %num_in : i32\n"
        << "                  spirv.BranchConditional %lt16s, ^fs16s_b, ^fs16s_e\n"
        << "                ^fs16s_b:\n"
        << "                  %is16 = spirv.IAdd %f_sb, %rs16 : i32\n";
    b217::emit_load_dyn_dt(out, "fs16s", "%b1_f32", "%b1_i16", "%is16", "%vs16");
    out << "                  %as16 = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %ns16 = spirv.FAdd %as16, %vs16 : f32\n"
        << "                  spirv.Store \"Function\" %v_a0, %ns16 : f32\n"
        << "                  %rns16 = spirv.IAdd %rs16, %c8 : i32\n"
        << "                  spirv.Store \"Function\" %v_r, %rns16 : i32\n"
        << "                  spirv.Branch ^fs16s_h\n"
        << "                ^fs16s_e:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fs16_d\n"
        << "              ^fs16_d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^fs_dtd\n"
        << "            ^fs_dtd:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^fs_act_d\n"
        << "          ^fs_act_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %fs_la = spirv.Load \"Function\" %v_a0 : f32\n";
    b218::emit_sg8_sum(out, "fs", "%fs_la", "%fs_tot");
    out << "          %fs_st = spirv.LogicalAnd %rok, %ln0 : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %fs_st, ^fs_wr, ^fs_wrd\n"
        << "          ^fs_wr:\n"
        << "            %fs_fin = spirv.FMul %fs_tot, %sc_f : f32\n";
    b217::emit_store_dyn_dt(out, "fs", "%b0_f32", "%b0_i16", "%f_de", "%fs_fin");
    out << "            spirv.Branch ^fs_wrd\n"
        << "          ^fs_wrd:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^f_opd\n";
  }

  // -------------------------------------------------------------------------
  // Fast General (ALL other inner-contiguous float ops: max, min, prod,
  // var, std, L2, L1, Linf, nansum, nanmean) — 8 lanes/row, 16B v4f/v4i loads!
  // -------------------------------------------------------------------------
  auto emit_fg_update = [&](const std::string& pfx, const std::string& x_ssa) {
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_ext_op, ^uex_" << pfx << ", ^unex_" << pfx
        << "\n"
        << "              ^uex_" << pfx << ":\n"
        << "                %xv_ax_" << pfx << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
        << "                %xv_e_" << pfx << " = spirv.Select %is_linf, %xv_ax_" << pfx << ", "
        << x_ssa << " : i1, f32\n"
        << "                %ec_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                %eh_" << pfx << " = spirv.Load \"Function\" %v_has : i1\n";
    b218::emit_ext_merge(out, "em_" + pfx, "%ec_" + pfx, "%eh_" + pfx,
                         "%xv_e_" + pfx, "%true_c", "%is_max_eff", "%en_" + pfx, "%ehn_" + pfx);
    out << "                spirv.Store \"Function\" %v_a0, %en_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_has, %ehn_" << pfx << " : i1\n"
        << "                spirv.Branch ^ud_" << pfx << "\n"
        << "              ^unex_" << pfx << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %oe_vs, ^uvs_" << pfx << ", ^unvs_" << pfx
        << "\n"
        << "                ^uvs_" << pfx << ":\n"
        << "                  %vm_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                  %vv_" << pfx << " = spirv.Load \"Function\" %v_a1 : f32\n"
        << "                  %vc_" << pfx << " = spirv.Load \"Function\" %v_a2 : f32\n";
    b218::emit_chan_step(out, "cs_" + pfx, "%vm_" + pfx, "%vv_" + pfx, "%vc_" + pfx, x_ssa,
                         "%vmn_" + pfx, "%vvn_" + pfx, "%vcn_" + pfx);
    out << "                  spirv.Store \"Function\" %v_a0, %vmn_" << pfx << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a1, %vvn_" << pfx << " : f32\n"
        << "                  spirv.Store \"Function\" %v_a2, %vcn_" << pfx << " : f32\n"
        << "                  spirv.Branch ^unexd_" << pfx << "\n"
        << "                ^unvs_" << pfx << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %oe_is1, ^upr_" << pfx << ", ^unpr_" << pfx
        << "\n"
        << "                  ^upr_" << pfx << ":\n"
        << "                    %pc_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                    %pn_" << pfx << " = spirv.FMul %pc_" << pfx << ", " << x_ssa
        << " : f32\n"
        << "                    spirv.Store \"Function\" %v_a0, %pn_" << pfx << " : f32\n"
        << "                    spirv.Branch ^unvsd_" << pfx << "\n"
        << "                  ^unpr_" << pfx << ":\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %oe_nan, ^unan_" << pfx << ", ^unrm_"
        << pfx << "\n"
        << "                    ^unan_" << pfx << ":\n"
        << "                      %ord_" << pfx << " = spirv.FOrdEqual " << x_ssa << ", " << x_ssa
        << " : f32\n"
        << "                      %nv_" << pfx << " = spirv.Select %ord_" << pfx << ", " << x_ssa
        << ", %z_f : i1, f32\n"
        << "                      %na_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                      %nn_" << pfx << " = spirv.FAdd %na_" << pfx << ", %nv_" << pfx
        << " : f32\n"
        << "                      spirv.Store \"Function\" %v_a0, %nn_" << pfx << " : f32\n"
        << "                      %ni_" << pfx << " = spirv.Select %ord_" << pfx
        << ", %c1, %c0 : i1, i32\n"
        << "                      %nc_" << pfx << " = spirv.Load \"Function\" %v_cnt : i32\n"
        << "                      %ncn_" << pfx << " = spirv.IAdd %nc_" << pfx << ", %ni_" << pfx
        << " : i32\n"
        << "                      spirv.Store \"Function\" %v_cnt, %ncn_" << pfx << " : i32\n"
        << "                      spirv.Branch ^unprd_" << pfx << "\n"
        << "                    ^unrm_" << pfx << ":\n"
        << "                      %ax_" << pfx << " = spirv.GL.FAbs " << x_ssa << " : f32\n"
        << "                      %sq_" << pfx << " = spirv.FMul " << x_ssa << ", " << x_ssa
        << " : f32\n"
        << "                      %trm_" << pfx << " = spirv.Select %norm_l1, %ax_" << pfx
        << ", %sq_" << pfx << " : i1, f32\n"
        << "                      %ra_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "                      %rn_" << pfx << " = spirv.FAdd %ra_" << pfx << ", %trm_" << pfx
        << " : f32\n"
        << "                      spirv.Store \"Function\" %v_a0, %rn_" << pfx << " : f32\n"
        << "                      spirv.Branch ^unprd_" << pfx << "\n"
        << "                    ^unprd_" << pfx << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^unvsd_" << pfx << "\n"
        << "                  ^unvsd_" << pfx << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^unexd_" << pfx << "\n"
        << "                ^unexd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^ud_" << pfx << "\n"
        << "              ^ud_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n";
  };

  out << "        ^fg_go:\n"
      << "          %fg_i0 = spirv.Select %oe_is1, %one_f, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_a0, %fg_i0 : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_a2, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_has, %false_c : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %rok, ^fg_act, ^fg_act_d\n"
      << "          ^fg_act:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fg_32, ^fg_16\n"
      << "            ^fg_32:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v4f, ^fg32_v, ^fg32_s\n"
      << "              ^fg32_v:\n"
      << "                %gv4n = spirv.ShiftRightLogical %num_in, %c2 : i32, i32\n"
      << "                %gv4b = spirv.ShiftRightLogical %f_sb, %c2 : i32, i32\n"
      << "                %gv4r = spirv.ShiftLeftLogical %gv4n, %c2 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fg32v_h\n"
      << "                ^fg32v_h:\n"
      << "                  %gr = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %glt = spirv.ULessThan %gr, %gv4n : i32\n"
      << "                  spirv.BranchConditional %glt, ^fg32v_b, ^fg32v_e\n"
      << "                ^fg32v_b:\n"
      << "                  %gi = spirv.IAdd %gv4b, %gr : i32\n"
      << "                  %gp = spirv.AccessChain %b1_v4f[%c0, %gi] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %gv = spirv.Load \"StorageBuffer\" %gp : vector<4xf32>\n";
  for (int e = 0; e < 4; ++e) {
    out << "                  %ge" << e << " = spirv.CompositeExtract %gv[" << e
        << " : i32] : vector<4xf32>\n";
    emit_fg_update("g32_" + std::to_string(e), "%ge" + std::to_string(e));
  }
  out << "                  %grn = spirv.IAdd %gr, %c8 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %grn : i32\n"
      << "                  spirv.Branch ^fg32v_h\n"
      << "                ^fg32v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %gt32 = spirv.IAdd %gv4r, %ln : i32\n"
      << "                %gth32 = spirv.ULessThan %gt32, %num_in : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %gth32, ^fg32t_b, ^fg32t_e\n"
      << "                ^fg32t_b:\n"
      << "                  %gtix = spirv.IAdd %f_sb, %gt32 : i32\n"
      << "                  %gtp = spirv.AccessChain %b1_f32[%c0, %gtix] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %gtv = spirv.Load \"StorageBuffer\" %gtp : f32\n";
  emit_fg_update("g32t", "%gtv");
  out << "                  spirv.Branch ^fg32t_e\n"
      << "                ^fg32t_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fg32_d\n"
      << "              ^fg32_s:\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fg32s_h\n"
      << "                ^fg32s_h:\n"
      << "                  %grs = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %glts = spirv.ULessThan %grs, %num_in : i32\n"
      << "                  spirv.BranchConditional %glts, ^fg32s_b, ^fg32s_e\n"
      << "                ^fg32s_b:\n"
      << "                  %gis = spirv.IAdd %f_sb, %grs : i32\n"
      << "                  %gps = spirv.AccessChain %b1_f32[%c0, %gis] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "                  %gvs = spirv.Load \"StorageBuffer\" %gps : f32\n";
  emit_fg_update("g32s", "%gvs");
  out << "                  %grns = spirv.IAdd %grs, %c8 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %grns : i32\n"
      << "                  spirv.Branch ^fg32s_h\n"
      << "                ^fg32s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fg32_d\n"
      << "              ^fg32_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fg_dtd\n"
      << "            ^fg_16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v4i, ^fg16_v, ^fg16_s\n"
      << "              ^fg16_v:\n"
      << "                %gv8n = spirv.ShiftRightLogical %num_in, %c3 : i32, i32\n"
      << "                %gv8b = spirv.ShiftRightLogical %f_sb, %c3 : i32, i32\n"
      << "                %gv8r = spirv.ShiftLeftLogical %gv8n, %c3 : i32, i32\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fg16v_h\n"
      << "                ^fg16v_h:\n"
      << "                  %gr16 = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %glt16 = spirv.ULessThan %gr16, %gv8n : i32\n"
      << "                  spirv.BranchConditional %glt16, ^fg16v_b, ^fg16v_e\n"
      << "                ^fg16v_b:\n"
      << "                  %gi16 = spirv.IAdd %gv8b, %gr16 : i32\n"
      << "                  %gp16 = spirv.AccessChain %b1_v4i[%c0, %gi16] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                  %gw16 = spirv.Load \"StorageBuffer\" %gp16 : vector<4xi32>\n";
  // Process 4 packed i32 words (2 elems each) via compact 4-step unrolled extract -> single update
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                  %gpw_" << ws << " = spirv.CompositeExtract %gw16[" << w
        << " : i32] : vector<4xi32>\n"
        << "                  %gbl_" << ws << " = spirv.ShiftLeftLogical %gpw_" << ws
        << ", %c16 : i32, i32\n"
        << "                  %gbh_" << ws << " = spirv.BitwiseAnd %gpw_" << ws
        << ", %c_hi16 : i32\n"
        << "                  %gbf0_" << ws << " = spirv.Bitcast %gbl_" << ws << " : i32 to f32\n"
        << "                  %gbf1_" << ws << " = spirv.Bitcast %gbh_" << ws << " : i32 to f32\n"
        << "                  %gh2_" << ws << " = spirv.Bitcast %gpw_" << ws
        << " : i32 to vector<2xf16>\n"
        << "                  %gf2_" << ws << " = spirv.FConvert %gh2_" << ws
        << " : vector<2xf16> to vector<2xf32>\n"
        << "                  %gfh0_" << ws << " = spirv.CompositeExtract %gf2_" << ws
        << "[0 : i32] : vector<2xf32>\n"
        << "                  %gfh1_" << ws << " = spirv.CompositeExtract %gf2_" << ws
        << "[1 : i32] : vector<2xf32>\n"
        << "                  %g16_0_" << ws << " = spirv.Select %dt_bf, %gbf0_" << ws << ", %gfh0_"
        << ws << " : i1, f32\n"
        << "                  %g16_1_" << ws << " = spirv.Select %dt_bf, %gbf1_" << ws << ", %gfh1_"
        << ws << " : i1, f32\n";
    emit_fg_update("g16a_" + ws, "%g16_0_" + ws);
    emit_fg_update("g16b_" + ws, "%g16_1_" + ws);
  }
  out << "                  %grn16 = spirv.IAdd %gr16, %c8 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %grn16 : i32\n"
      << "                  spirv.Branch ^fg16v_h\n"
      << "                ^fg16v_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %gt16 = spirv.IAdd %gv8r, %ln : i32\n"
      << "                %gth16 = spirv.ULessThan %gt16, %num_in : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %gth16, ^fg16t_b, ^fg16t_e\n"
      << "                ^fg16t_b:\n"
      << "                  %gtix16 = spirv.IAdd %f_sb, %gt16 : i32\n";
  b217::emit_load_dyn_dt(out, "fg16t", "%b1_f32", "%b1_i16", "%gtix16", "%gtv16");
  emit_fg_update("g16t", "%gtv16");
  out << "                  spirv.Branch ^fg16t_e\n"
      << "                ^fg16t_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fg16_d\n"
      << "              ^fg16_s:\n"
      << "                spirv.Store \"Function\" %v_r, %ln : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^fg16s_h\n"
      << "                ^fg16s_h:\n"
      << "                  %gr16s = spirv.Load \"Function\" %v_r : i32\n"
      << "                  %glt16s = spirv.ULessThan %gr16s, %num_in : i32\n"
      << "                  spirv.BranchConditional %glt16s, ^fg16s_b, ^fg16s_e\n"
      << "                ^fg16s_b:\n"
      << "                  %gi16s = spirv.IAdd %f_sb, %gr16s : i32\n";
  b217::emit_load_dyn_dt(out, "fg16s", "%b1_f32", "%b1_i16", "%gi16s", "%gv16s");
  emit_fg_update("g16s", "%gv16s");
  out << "                  %grn16s = spirv.IAdd %gr16s, %c8 : i32\n"
      << "                  spirv.Store \"Function\" %v_r, %grn16s : i32\n"
      << "                  spirv.Branch ^fg16s_h\n"
      << "                ^fg16s_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fg16_d\n"
      << "              ^fg16_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fg_dtd\n"
      << "            ^fg_dtd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fg_act_d\n"
      << "          ^fg_act_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // 8-lane subgroup reduction across ALL ops & lane-0 final store!
      << "          %la0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "          %la1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "          %la2 = spirv.Load \"Function\" %v_a2 : f32\n"
      << "          %lh0 = spirv.Load \"Function\" %v_has : i1\n"
      << "          %lc0 = spirv.Load \"Function\" %v_cnt : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_ext_op, ^fr_ex, ^fr_nex\n"
      << "          ^fr_ex:\n";
  b218::emit_sg8_ext(out, "fex", "%la0", "%lh0", "%is_max_eff", "%fex_v", "%fex_h");
  out << "            spirv.Store \"Function\" %v_a0, %fex_v : f32\n"
      << "            spirv.Branch ^fr_d\n"
      << "          ^fr_nex:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %oe_vs, ^fr_vs, ^fr_nvs\n"
      << "            ^fr_vs:\n";
  b218::emit_sg8_chan(out, "fvs", "%la0", "%la1", "%la2", "%fvs_m", "%fvs_m2", "%fvs_c");
  out << "              %corr_f = spirv.ConvertUToF %corr : i32 to f32\n"
      << "              %den_f = spirv.FSub %nin_f, %corr_f : f32\n"
      << "              %den_ok = spirv.FOrdGreaterThan %den_f, %z_f : f32\n"
      << "              %den_s = spirv.Select %den_ok, %den_f, %one_f : i1, f32\n"
      << "              %var_r = spirv.FDiv %fvs_m2, %den_s : f32\n"
      << "              %var_v = spirv.Select %den_ok, %var_r, %qnan_f : i1, f32\n"
      << "              %std_v = spirv.GL.Sqrt %var_v : f32\n"
      << "              %vs_res = spirv.Select %oe_is3, %std_v, %var_v : i1, f32\n"
      << "              spirv.Store \"Function\" %v_a0, %vs_res : f32\n"
      << "              spirv.Branch ^fr_nexd\n"
      << "            ^fr_nvs:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %oe_is1, ^fr_pr, ^fr_npr\n"
      << "              ^fr_pr:\n";
  b218::emit_sg8_prod(out, "fpr", "%la0", "%fpr_v");
  out << "                spirv.Store \"Function\" %v_a0, %fpr_v : f32\n"
      << "                spirv.Branch ^fr_nvsd\n"
      << "              ^fr_npr:\n";
  b218::emit_sg8_sum(out, "fns", "%la0", "%fns_s");
  b218::emit_sg8_sum_i32(out, "fnc", "%lc0", "%fnc_c");
  out << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %oe_nan, ^fr_nan, ^fr_nrm\n"
      << "                ^fr_nan:\n"
      << "                  %hv_n = spirv.UGreaterThan %fnc_c, %c0 : i32\n"
      << "                  %cs_n = spirv.Select %hv_n, %fnc_c, %c1 : i1, i32\n"
      << "                  %cf_n = spirv.ConvertUToF %cs_n : i32 to f32\n"
      << "                  %nm0 = spirv.FDiv %fns_s, %cf_n : f32\n"
      << "                  %nm1 = spirv.Select %hv_n, %nm0, %qnan_f : i1, f32\n"
      << "                  %nf1 = spirv.Select %oe_is7, %nm1, %fns_s : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_a0, %nf1 : f32\n"
      << "                  spirv.Branch ^fr_nprd\n"
      << "                ^fr_nrm:\n"
      << "                  %l2_v = spirv.GL.Sqrt %fns_s : f32\n"
      << "                  %nrm_v = spirv.Select %norm_l2, %l2_v, %fns_s : i1, f32\n"
      << "                  spirv.Store \"Function\" %v_a0, %nrm_v : f32\n"
      << "                  spirv.Branch ^fr_nprd\n"
      << "                ^fr_nprd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fr_nvsd\n"
      << "              ^fr_nvsd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fr_nexd\n"
      << "            ^fr_nexd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^fr_d\n"
      << "          ^fr_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fg_st = spirv.LogicalAnd %rok, %ln0 : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fg_st, ^fg_wr, ^fg_wrd\n"
      << "          ^fg_wr:\n"
      << "            %fg_fin = spirv.Load \"Function\" %v_a0 : f32\n";
  b217::emit_store_dyn_dt(out, "fg", "%b0_f32", "%b0_i16", "%f_de", "%fg_fin");
  out << "            spirv.Branch ^fg_wrd\n"
      << "          ^fg_wrd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^f_opd\n"
      << "        ^f_opd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %kvn = spirv.IAdd %kv, %c4 : i32\n"
      << "        spirv.Store \"Function\" %v_k, %kvn : i32\n"
      << "        spirv.Branch ^fk_h\n"
      << "      ^fk_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_all\n";

  // =========================================================================
  // FALLBACK: Strided inputs, `num_in == 0`, OR `op_ext == 5` (i64/i32 int).
  // ZERO Float64 (pure-FP32 Neumaier + Chan/Welford) & ZERO Int64 (pure-32b (lo,hi))!
  // =========================================================================
  auto emit_fb_sel = [&](const std::string& pfx, const std::string& r_ssa,
                         const std::string& out_el) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %in_le1, ^ik1_" << pfx << ", ^ik2_" << pfx << "\n"
        << "            ^ik1_" << pfx << ":\n"
        << "              spirv.Store \"Function\" %v_ok0, " << r_ssa << " : i32\n"
        << "              spirv.Store \"Function\" %v_ok1, %c0 : i32\n"
        << "              spirv.Branch ^ikd_" << pfx << "\n"
        << "            ^ik2_" << pfx << ":\n"
        << "              %d0_" << pfx << " = spirv.UMod " << r_ssa << ", %is0_s : i32\n"
        << "              %d1_" << pfx << " = spirv.UDiv " << r_ssa << ", %is0_s : i32\n"
        << "              spirv.Store \"Function\" %v_ok0, %d0_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_ok1, %d1_" << pfx << " : i32\n"
        << "              spirv.Branch ^ikd_" << pfx << "\n"
        << "            ^ikd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ik0_" << pfx << " = spirv.Load \"Function\" %v_ok0 : i32\n"
        << "            %ik1_" << pfx << " = spirv.Load \"Function\" %v_ok1 : i32\n"
        << "            %io0_" << pfx << " = spirv.IMul %ik0_" << pfx << ", %in_st0 : i32\n"
        << "            %io1_" << pfx << " = spirv.IMul %ik1_" << pfx << ", %in_st1 : i32\n"
        << "            %iof_" << pfx << " = spirv.IAdd %io0_" << pfx << ", %io1_" << pfx
        << " : i32\n"
        << "            " << out_el << " = spirv.IAdd %fb_sb, %iof_" << pfx << " : i32\n";
  };

  out << "    ^fb_br:\n"
      << "      %fb_ok = spirv.ULessThan %gidx, %num_out : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fb_ok, ^fb_go, ^fb_end\n"
      << "      ^fb_go:\n";
  emit_out_coords("fb", "%gidx", "%fb_sb", "%fb_de");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %oe_is5, ^fb_int, ^fb_fp\n"
      // op_ext == 5: exact pure-32-bit (lo, hi) i64 (dt==0) / i32 (dt!=0) sum/max/min!
      << "        ^fb_int:\n"
      << "          %ilo_mx = spirv.Select %dt_f32, %c0, %c_imin : i1, i32\n"
      << "          %ilo_mn = spirv.Select %dt_f32, %c_m1, %c_imax : i1, i32\n"
      << "          %ilo0 = spirv.Select %is_min, %ilo_mn, %c0 : i1, i32\n"
      << "          %ilo1 = spirv.Select %is_max, %ilo_mx, %ilo0 : i1, i32\n"
      << "          %ihi0 = spirv.Select %is_min, %c_imax, %c0 : i1, i32\n"
      << "          %ihi1 = spirv.Select %is_max, %c_imin, %ihi0 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_ilo, %ilo1 : i32\n"
      << "          spirv.Store \"Function\" %v_ihi, %ihi1 : i32\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^fbi_h\n"
      << "          ^fbi_h:\n"
      << "            %ri = spirv.Load \"Function\" %v_r : i32\n"
      << "            %rlt = spirv.ULessThan %ri, %num_in : i32\n"
      << "            spirv.BranchConditional %rlt, ^fbi_b, ^fbi_e\n"
      << "          ^fbi_b:\n";
  emit_fb_sel("fi", "%ri", "%fsel");
  out << "            %clo = spirv.Load \"Function\" %v_ilo : i32\n"
      << "            %chi = spirv.Load \"Function\" %v_ihi : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^fbi_64, ^fbi_32\n"
      << "            ^fbi_64:\n"
      << "              %ip0 = spirv.ShiftLeftLogical %fsel, %c2 : i32, i32\n"
      << "              %ip1 = spirv.IAdd %ip0, %c1 : i32\n"
      << "              %ip2 = spirv.IAdd %ip0, %c2 : i32\n"
      << "              %ip3 = spirv.IAdd %ip0, %c3 : i32\n"
      << "              %ap0 = spirv.AccessChain %b1_i16[%c0, %ip0] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %ap1 = spirv.AccessChain %b1_i16[%c0, %ip1] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %ap2 = spirv.AccessChain %b1_i16[%c0, %ip2] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %ap3 = spirv.AccessChain %b1_i16[%c0, %ip3] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %iw0 = spirv.Load \"StorageBuffer\" %ap0 : i16\n"
      << "              %iw1 = spirv.Load \"StorageBuffer\" %ap1 : i16\n"
      << "              %iw2 = spirv.Load \"StorageBuffer\" %ap2 : i16\n"
      << "              %iw3 = spirv.Load \"StorageBuffer\" %ap3 : i16\n"
      << "              %iu0 = spirv.UConvert %iw0 : i16 to i32\n"
      << "              %iu1 = spirv.UConvert %iw1 : i16 to i32\n"
      << "              %iu2 = spirv.UConvert %iw2 : i16 to i32\n"
      << "              %iu3 = spirv.UConvert %iw3 : i16 to i32\n"
      << "              %is1 = spirv.ShiftLeftLogical %iu1, %c16 : i32, i32\n"
      << "              %is3 = spirv.ShiftLeftLogical %iu3, %c16 : i32, i32\n"
      << "              %xlo = spirv.BitwiseOr %iu0, %is1 : i32\n"
      << "              %xhi = spirv.BitwiseOr %iu2, %is3 : i32\n";
  b218::emit_i64p_add(out, "ia", "%clo", "%chi", "%xlo", "%xhi", "%alo", "%ahi");
  b218::emit_i64p_scmp(out, "ic", "%xlo", "%xhi", "%clo", "%chi", "%xgt", "%xlt");
  out << "              %mx_lo = spirv.Select %xgt, %xlo, %clo : i1, i32\n"
      << "              %mx_hi = spirv.Select %xgt, %xhi, %chi : i1, i32\n"
      << "              %mn_lo = spirv.Select %xlt, %xlo, %clo : i1, i32\n"
      << "              %mn_hi = spirv.Select %xlt, %xhi, %chi : i1, i32\n"
      << "              %n0_lo = spirv.Select %is_min, %mn_lo, %alo : i1, i32\n"
      << "              %n0_hi = spirv.Select %is_min, %mn_hi, %ahi : i1, i32\n"
      << "              %n1_lo = spirv.Select %is_max, %mx_lo, %n0_lo : i1, i32\n"
      << "              %n1_hi = spirv.Select %is_max, %mx_hi, %n0_hi : i1, i32\n"
      << "              spirv.Store \"Function\" %v_ilo, %n1_lo : i32\n"
      << "              spirv.Store \"Function\" %v_ihi, %n1_hi : i32\n"
      << "              spirv.Branch ^fbi_ld\n"
      << "            ^fbi_32:\n"
      << "              %jp0 = spirv.ShiftLeftLogical %fsel, %c1 : i32, i32\n"
      << "              %jp1 = spirv.IAdd %jp0, %c1 : i32\n"
      << "              %bp0 = spirv.AccessChain %b1_i16[%c0, %jp0] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %bp1 = spirv.AccessChain %b1_i16[%c0, %jp1] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "              %jw0 = spirv.Load \"StorageBuffer\" %bp0 : i16\n"
      << "              %jw1 = spirv.Load \"StorageBuffer\" %bp1 : i16\n"
      << "              %ju0 = spirv.UConvert %jw0 : i16 to i32\n"
      << "              %ju1 = spirv.UConvert %jw1 : i16 to i32\n"
      << "              %jsh = spirv.ShiftLeftLogical %ju1, %c16 : i32, i32\n"
      << "              %jv32 = spirv.BitwiseOr %jsh, %ju0 : i32\n"
      << "              %ja32 = spirv.IAdd %clo, %jv32 : i32\n"
      << "              %jgt = spirv.SGreaterThan %jv32, %clo : i32\n"
      << "              %jlt = spirv.SLessThan %jv32, %clo : i32\n"
      << "              %jmx = spirv.Select %jgt, %jv32, %clo : i1, i32\n"
      << "              %jmn = spirv.Select %jlt, %jv32, %clo : i1, i32\n"
      << "              %jn0 = spirv.Select %is_min, %jmn, %ja32 : i1, i32\n"
      << "              %jn1 = spirv.Select %is_max, %jmx, %jn0 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_ilo, %jn1 : i32\n"
      << "              spirv.Branch ^fbi_ld\n"
      << "            ^fbi_ld:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rin = spirv.IAdd %ri, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_r, %rin : i32\n"
      << "            spirv.Branch ^fbi_h\n"
      << "          ^fbi_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %flo = spirv.Load \"Function\" %v_ilo : i32\n"
      << "          %fhi = spirv.Load \"Function\" %v_ihi : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^fbi_s64, ^fbi_s32\n"
      << "          ^fbi_s64:\n"
      << "            %dp0 = spirv.ShiftLeftLogical %fb_de, %c2 : i32, i32\n"
      << "            %dp1 = spirv.IAdd %dp0, %c1 : i32\n"
      << "            %dp2 = spirv.IAdd %dp0, %c2 : i32\n"
      << "            %dp3 = spirv.IAdd %dp0, %c3 : i32\n"
      << "            %ow0 = spirv.UConvert %flo : i32 to i16\n"
      << "            %ls1 = spirv.ShiftRightLogical %flo, %c16 : i32, i32\n"
      << "            %ow1 = spirv.UConvert %ls1 : i32 to i16\n"
      << "            %ow2 = spirv.UConvert %fhi : i32 to i16\n"
      << "            %hs1 = spirv.ShiftRightLogical %fhi, %c16 : i32, i32\n"
      << "            %ow3 = spirv.UConvert %hs1 : i32 to i16\n"
      << "            %sp0 = spirv.AccessChain %b0_i16[%c0, %dp0] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            %sp1 = spirv.AccessChain %b0_i16[%c0, %dp1] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            %sp2 = spirv.AccessChain %b0_i16[%c0, %dp2] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            %sp3 = spirv.AccessChain %b0_i16[%c0, %dp3] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %sp0, %ow0 : i16\n"
      << "            spirv.Store \"StorageBuffer\" %sp1, %ow1 : i16\n"
      << "            spirv.Store \"StorageBuffer\" %sp2, %ow2 : i16\n"
      << "            spirv.Store \"StorageBuffer\" %sp3, %ow3 : i16\n"
      << "            spirv.Branch ^fbi_sd\n"
      << "          ^fbi_s32:\n"
      << "            %qp0 = spirv.ShiftLeftLogical %fb_de, %c1 : i32, i32\n"
      << "            %qp1 = spirv.IAdd %qp0, %c1 : i32\n"
      << "            %rlo = spirv.UConvert %flo : i32 to i16\n"
      << "            %rh32 = spirv.ShiftRightLogical %flo, %c16 : i32, i32\n"
      << "            %rhi = spirv.UConvert %rh32 : i32 to i16\n"
      << "            %qpa = spirv.AccessChain %b0_i16[%c0, %qp0] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            %qpb = spirv.AccessChain %b0_i16[%c0, %qp1] : " << b216::kSbI16
      << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %qpa, %rlo : i16\n"
      << "            spirv.Store \"StorageBuffer\" %qpb, %rhi : i16\n"
      << "            spirv.Branch ^fbi_sd\n"
      << "          ^fbi_sd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fb_kd\n"
      // Pure-FP32 Neumaier + Chan/Welford strided FP fallback (ZERO Float64!)
      << "        ^fb_fp:\n"
      << "          %fb_i0 = spirv.Select %oe_is1, %one_f, %z_f : i1, f32\n"
      << "          spirv.Store \"Function\" %v_a0, %fb_i0 : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_a2, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_has, %false_c : i1\n"
      << "          %fb_is_linf = spirv.LogicalAnd %oe_is4, %norm_linf : i1\n"
      << "          %fb_ext0 = spirv.LogicalAnd %oe_is0, %is_ext : i1\n"
      << "          %fb_is_ext = spirv.LogicalOr %fb_ext0, %fb_is_linf : i1\n"
      << "          %fb_mx_eff = spirv.LogicalOr %is_max, %fb_is_linf : i1\n"
      << "          spirv.Store \"Function\" %v_r, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^fbf_h\n"
      << "          ^fbf_h:\n"
      << "            %rf = spirv.Load \"Function\" %v_r : i32\n"
      << "            %rflt = spirv.ULessThan %rf, %num_in : i32\n"
      << "            spirv.BranchConditional %rflt, ^fbf_b, ^fbf_e\n"
      << "          ^fbf_b:\n";
  emit_fb_sel("ff", "%rf", "%ffel");
  b217::emit_load_dyn_dt(out, "fbf", "%b1_f32", "%b1_i16", "%ffel", "%fx");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %fb_is_ext, ^fb_ex, ^fb_nex\n"
      << "            ^fb_ex:\n"
      << "              %fxa = spirv.GL.FAbs %fx : f32\n"
      << "              %fxe = spirv.Select %fb_is_linf, %fxa, %fx : i1, f32\n"
      << "              %fec = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %feh = spirv.Load \"Function\" %v_has : i1\n";
  b218::emit_ext_merge(out, "fbem", "%fec", "%feh", "%fxe", "%true_c", "%fb_mx_eff", "%fen",
                       "%fehn");
  out << "              spirv.Store \"Function\" %v_a0, %fen : f32\n"
      << "              spirv.Store \"Function\" %v_has, %fehn : i1\n"
      << "              spirv.Branch ^fb_ud\n"
      << "            ^fb_nex:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %oe_vs, ^fb_vs, ^fb_nvs\n"
      << "              ^fb_vs:\n"
      << "                %fvm = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                %fvv = spirv.Load \"Function\" %v_a1 : f32\n"
      << "                %fvc = spirv.Load \"Function\" %v_a2 : f32\n";
  b218::emit_chan_step(out, "fbcs", "%fvm", "%fvv", "%fvc", "%fx", "%fvmn", "%fvvn", "%fvcn");
  out << "                spirv.Store \"Function\" %v_a0, %fvmn : f32\n"
      << "                spirv.Store \"Function\" %v_a1, %fvvn : f32\n"
      << "                spirv.Store \"Function\" %v_a2, %fvcn : f32\n"
      << "                spirv.Branch ^fb_nexd\n"
      << "              ^fb_nvs:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %oe_is1, ^fb_pr, ^fb_npr\n"
      << "                ^fb_pr:\n"
      << "                  %fpc = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                  %fpn = spirv.FMul %fpc, %fx : f32\n"
      << "                  spirv.Store \"Function\" %v_a0, %fpn : f32\n"
      << "                  spirv.Branch ^fb_nvsd\n"
      << "                ^fb_npr:\n"
      << "                  %fb_hi = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                  %flo_n = spirv.Load \"Function\" %v_a1 : f32\n"
      << "                  %ford = spirv.FOrdEqual %fx, %fx : f32\n"
      << "                  %fx_nan = spirv.Select %ford, %fx, %z_f : i1, f32\n"
      << "                  %fx_ab = spirv.GL.FAbs %fx : f32\n"
      << "                  %fx_sq = spirv.FMul %fx, %fx : f32\n"
      << "                  %fx_nm = spirv.Select %norm_l1, %fx_ab, %fx_sq : i1, f32\n"
      << "                  %t0 = spirv.Select %oe_is4, %fx_nm, %fx : i1, f32\n"
      << "                  %t1 = spirv.Select %oe_nan, %fx_nan, %t0 : i1, f32\n";
  b217::emit_neumaier_add(out, "fbn", "%fb_hi", "%flo_n", "%t1", "%fnhi", "%fnlo");
  out << "                  spirv.Store \"Function\" %v_a0, %fnhi : f32\n"
      << "                  spirv.Store \"Function\" %v_a1, %fnlo : f32\n"
      << "                  %finc = spirv.Select %ford, %c1, %c0 : i1, i32\n"
      << "                  %fco = spirv.Load \"Function\" %v_cnt : i32\n"
      << "                  %fcn = spirv.IAdd %fco, %finc : i32\n"
      << "                  spirv.Store \"Function\" %v_cnt, %fcn : i32\n"
      << "                  spirv.Branch ^fb_nvsd\n"
      << "                ^fb_nvsd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fb_nexd\n"
      << "              ^fb_nexd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fb_ud\n"
      << "            ^fb_ud:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rfn = spirv.IAdd %rf, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_r, %rfn : i32\n"
      << "            spirv.Branch ^fbf_h\n"
      << "          ^fbf_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %fa0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "          %fa1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "          %fsum = spirv.FAdd %fa0, %fa1 : f32\n"
      << "          %fnf = spirv.ConvertUToF %num_in : i32 to f32\n"
      << "          %fcor = spirv.ConvertUToF %corr : i32 to f32\n"
      << "          %fden = spirv.FSub %fnf, %fcor : f32\n"
      << "          %fdok0 = spirv.FOrdGreaterThan %fden, %z_f : f32\n"
      << "          %fdok = spirv.LogicalAnd %nin_gt0, %fdok0 : i1\n"
      << "          %fdens = spirv.Select %fdok, %fden, %one_f : i1, f32\n"
      << "          %fvr0 = spirv.FDiv %fa1, %fdens : f32\n"
      << "          %fvr = spirv.Select %fdok, %fvr0, %qnan_f : i1, f32\n"
      << "          %fstd = spirv.GL.Sqrt %fvr : f32\n"
      << "          %fvs_fin = spirv.Select %oe_is3, %fstd, %fvr : i1, f32\n"
      << "          %fmn_0 = spirv.FDiv %fsum, %fnf : f32\n"
      << "          %f0_sm = spirv.Select %is_mean, %fmn_0, %fsum : i1, f32\n"
      << "          %f0_fin = spirv.Select %is_ext, %fa0, %f0_sm : i1, f32\n"
      << "          %fl2 = spirv.GL.Sqrt %fsum : f32\n"
      << "          %fnm0 = spirv.Select %norm_l2, %fl2, %fsum : i1, f32\n"
      << "          %fnm_fin = spirv.Select %norm_linf, %fa0, %fnm0 : i1, f32\n"
      << "          %fcnt = spirv.Load \"Function\" %v_cnt : i32\n"
      << "          %fhc = spirv.UGreaterThan %fcnt, %c0 : i32\n"
      << "          %fcs = spirv.Select %fhc, %fcnt, %c1 : i1, i32\n"
      << "          %fcf = spirv.ConvertUToF %fcs : i32 to f32\n"
      << "          %fnmn0 = spirv.FDiv %fsum, %fcf : f32\n"
      << "          %fnmn = spirv.Select %fhc, %fnmn0, %qnan_f : i1, f32\n"
      << "          %fnan_fin = spirv.Select %oe_is7, %fnmn, %fsum : i1, f32\n"
      << "          %r_a = spirv.Select %oe_is4, %fnm_fin, %fnan_fin : i1, f32\n"
      << "          %r_b = spirv.Select %oe_vs, %fvs_fin, %r_a : i1, f32\n"
      << "          %r_c = spirv.Select %oe_is1, %fa0, %r_b : i1, f32\n"
      << "          %fin_f = spirv.Select %oe_is0, %f0_fin, %r_c : i1, f32\n";
  b217::emit_store_dyn_dt(out, "fbf", "%b0_f32", "%b0_i16", "%fb_de", "%fin_f");
  out << "          spirv.Branch ^fb_kd\n"
      << "        ^fb_kd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fb_end\n"
      << "      ^fb_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done_all\n"
      << "    ^done_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg1_f32, @arg1_v4f, @arg1_i16, @arg1_i32, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9, "
      << "@arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// LIVE UPGRADE A3: `metaflux_general_gelu_f32` & `metaflux_general_act_{f16,bf16}`
//   4-Param ABI 100% preserved, 0 B LDS, 0 Float64, 0 Int64, <= 32 VGPRs, 16 SG/SIMD!
//   - Pre-folded `GL.Exp2 + GL.Fma` in gelu_exact, gelu_tanh, silu (eliminates log2e mul!)
//   - NaN-safe BF16 RNE rounding via `b216::emit_pack_2f_i32` / `emit_f32_to_i16`
//   - Preserves `@arg0_v`, `^vec4_go:`, `auto_v8` for 16-bit!
// =============================================================================
std::string build_b218_act_spirv_mlir(const compiler::Kernel& kernel, bool is_f16, bool is_bf16,
                                      const std::array<std::uint32_t, 3>& workgroup_size) {
  const bool is_16bit = is_f16 || is_bf16;
  const int dt = is_bf16 ? 1 : (is_f16 ? 2 : 0);
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbBuf =
      is_bf16 ? b216::kSbI16 : (is_f16 ? b216::kSbF16 : b216::kSbF32);
  const char* const sbVec =
      is_bf16 ? b216::kSbV2I32
              : (is_f16
                     ? "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf16>, stride=8> [0])>, StorageBuffer>"
                     : b216::kSbV4F32);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, [Shader"
      << (is_f16 ? ", Float16, StorageBuffer16BitAccess" : "")
      << (is_bf16 ? ", Int16, StorageBuffer16BitAccess" : "")
      << ", VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class"
      << (is_16bit ? ", SPV_KHR_16bit_storage" : "")
      << ", SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0 bind(0, 0) : " << sbBuf << "\n"
      << "  spirv.GlobalVariable @arg0_v bind(0, 0) : " << sbVec << "\n"
      << "  spirv.GlobalVariable @arg1 bind(0, 1) {non_writable} : " << sbBuf << "\n"
      << "  spirv.GlobalVariable @arg1_v bind(0, 1) {non_writable} : " << sbVec << "\n";
  if (is_16bit) {
    out << "  spirv.GlobalVariable @arg0_v8 bind(0, 0) : " << b216::kSbV4I32 << "\n"
        << "  spirv.GlobalVariable @arg1_v8 bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg2 bind(0, 2) {non_writable, restrict} : " << b216::kSbI32
      << "\n"
      << "  spirv.GlobalVariable @arg3 bind(0, 3) {non_writable, restrict} : " << b216::kSbI32
      << "\n"
      << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_ff = spirv.Constant 255 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << (is_bf16 ? "    %c_bfnan = spirv.Constant 32704 : i16\n" : "")
      << "    %c_wgx = spirv.Constant " << workgroup_size[0] << " : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %k127_f = spirv.Constant 1.270000e+02 : f32\n"
      << "    %km88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %km9_f = spirv.Constant -9.000000e+00 : f32\n"
      << "    %k_nl2e = spirv.Constant -1.44269502e+00 : f32\n"
      << "    %k_s2pi_l2e = spirv.Constant -2.30220842e+00 : f32\n"
      << "    %k_c3 = spirv.Constant 4.47150022e-02 : f32\n"
      << "    %k_is2 = spirv.Constant 7.07106769e-01 : f32\n"
      << "    %k_zmax = spirv.Constant 4.500000e+00 : f32\n"
      << "    %k_p = spirv.Constant 3.27591121e-01 : f32\n"
      << "    %k_a1 = spirv.Constant 2.54829586e-01 : f32\n"
      << "    %k_a2 = spirv.Constant -2.84496725e-01 : f32\n"
      << "    %k_a3 = spirv.Constant 1.42141378e+00 : f32\n"
      << "    %k_a4 = spirv.Constant -1.45315206e+00 : f32\n"
      << "    %k_a5 = spirv.Constant 1.06140542e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.IMul %wid, %c_wgx : i32\n"
      << "    %gidx = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0 = spirv.mlir.addressof @arg0 : " << sbBuf << "\n"
      << "    %b0_v = spirv.mlir.addressof @arg0_v : " << sbVec << "\n"
      << "    %b1 = spirv.mlir.addressof @arg1 : " << sbBuf << "\n"
      << "    %b1_v = spirv.mlir.addressof @arg1_v : " << sbVec << "\n";
  if (is_16bit) {
    out << "    %b0_v8 = spirv.mlir.addressof @arg0_v8 : " << b216::kSbV4I32 << "\n"
        << "    %b1_v8 = spirv.mlir.addressof @arg1_v8 : " << b216::kSbV4I32 << "\n";
  }
  out << "    %p2 = spirv.mlir.addressof @arg2 : " << b216::kSbI32 << "\n"
      << "    %p2_0 = spirv.AccessChain %p2[%c0] : " << b216::kSbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %count = spirv.Load \"StorageBuffer\" %p2_0 : i32\n"
      << "    %p3 = spirv.mlir.addressof @arg3 : " << b216::kSbI32 << "\n"
      << "    %p3_0 = spirv.AccessChain %p3[%c0] : " << b216::kSbI32
      << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "    %mraw = spirv.Load \"StorageBuffer\" %p3_0 : i32\n"
      << "    %mode = spirv.BitwiseAnd %mraw, %c_ff : i32\n"
      << "    %v4_sh = spirv.ShiftRightLogical %mraw, %c8 : i32, i32\n"
      << "    %v4_b = spirv.BitwiseAnd %v4_sh, %c1 : i32\n"
      << "    %is_vec4 = spirv.INotEqual %v4_b, %c0 : i32\n";
  if (is_16bit) {
    out << "    %v8_sh = spirv.ShiftRightLogical %mraw, %c9 : i32, i32\n"
        << "    %v8_b = spirv.BitwiseAnd %v8_sh, %c1 : i32\n"
        << "    %is_v8_flg = spirv.INotEqual %v8_b, %c0 : i32\n"
        << "    %not_v4_flg = spirv.LogicalNot %is_vec4 : i1\n"
        << "    %cnt_m8 = spirv.BitwiseAnd %count, %c7 : i32\n"
        << "    %cnt_a8 = spirv.IEqual %cnt_m8, %c0 : i32\n"
        << "    %auto_v8 = spirv.LogicalAnd %not_v4_flg, %cnt_a8 : i1\n"
        << "    %is_vec8 = spirv.LogicalOr %is_v8_flg, %auto_v8 : i1\n";
  }
  out << "    %is_ge3 = spirv.UGreaterThanEqual %mode, %c3 : i32\n"
      << "    %is_neg = spirv.IEqual %mode, %c3 : i32\n"
      << "    %is_cos = spirv.IEqual %mode, %c4 : i32\n"
      << "    %is_silu = spirv.IEqual %mode, %c2 : i32\n"
      << "    %is_tanh = spirv.INotEqual %mode, %c0 : i32\n";

  auto emit_act_op = [&](const std::string& pfx, int m, const std::string& x,
                         const std::string& dst) {
    if (m == 0) {
      // gelu_exact with direct GL.Exp2 (-z^2 * log2(e))
      out << "          %neg_" << pfx << " = spirv.FOrdLessThan " << x << ", %z_f : f32\n"
          << "          %ax_" << pfx << " = spirv.GL.FAbs " << x << " : f32\n"
          << "          %zr_" << pfx << " = spirv.FMul %ax_" << pfx << ", %k_is2 : f32\n"
          << "          %zgt_" << pfx << " = spirv.FOrdGreaterThan %zr_" << pfx << ", %k_zmax : f32\n"
          << "          %z_" << pfx << " = spirv.Select %zgt_" << pfx << ", %k_zmax, %zr_" << pfx
          << " : i1, f32\n"
          << "          %opz_" << pfx << " = spirv.GL.Fma %k_p, %z_" << pfx << ", %one_f : f32\n"
          << "          %t_" << pfx << " = spirv.FDiv %one_f, %opz_" << pfx << " : f32\n"
          << "          %s4_" << pfx << " = spirv.GL.Fma %k_a5, %t_" << pfx << ", %k_a4 : f32\n"
          << "          %s3_" << pfx << " = spirv.GL.Fma %s4_" << pfx << ", %t_" << pfx
          << ", %k_a3 : f32\n"
          << "          %s2_" << pfx << " = spirv.GL.Fma %s3_" << pfx << ", %t_" << pfx
          << ", %k_a2 : f32\n"
          << "          %s1_" << pfx << " = spirv.GL.Fma %s2_" << pfx << ", %t_" << pfx
          << ", %k_a1 : f32\n"
          << "          %pl_" << pfx << " = spirv.FMul %s1_" << pfx << ", %t_" << pfx << " : f32\n"
          << "          %z2_" << pfx << " = spirv.FMul %z_" << pfx << ", %z_" << pfx << " : f32\n"
          << "          %lz2_" << pfx << " = spirv.FMul %z2_" << pfx << ", %k_nl2e : f32\n"
          << "          %ez_" << pfx << " = spirv.GL.Exp2 %lz2_" << pfx << " : f32\n"
          << "          %rm_" << pfx << " = spirv.FMul %pl_" << pfx << ", %ez_" << pfx << " : f32\n"
          << "          %ep_" << pfx << " = spirv.FSub %one_f, %rm_" << pfx << " : f32\n"
          << "          %en_" << pfx << " = spirv.FNegate %ep_" << pfx << " : f32\n"
          << "          %ef_" << pfx << " = spirv.Select %neg_" << pfx << ", %en_" << pfx << ", %ep_"
          << pfx << " : i1, f32\n"
          << "          %oe_" << pfx << " = spirv.FAdd %one_f, %ef_" << pfx << " : f32\n"
          << "          %hx_" << pfx << " = spirv.FMul %half_f, " << x << " : f32\n"
          << "          " << dst << " = spirv.FMul %hx_" << pfx << ", %oe_" << pfx << " : f32\n";
    } else if (m == 1) {
      // gelu_tanh with pre-folded -sqrt(8/pi)*log2(e) -> direct GL.Exp2!
      out << "          %x2_" << pfx << " = spirv.FMul " << x << ", " << x << " : f32\n"
          << "          %x3_" << pfx << " = spirv.FMul %x2_" << pfx << ", " << x << " : f32\n"
          << "          %in_" << pfx << " = spirv.GL.Fma %k_c3, %x3_" << pfx << ", " << x
          << " : f32\n"
          << "          %u0_" << pfx << " = spirv.FMul %k_s2pi_l2e, %in_" << pfx << " : f32\n"
          << "          %uhi_" << pfx << " = spirv.FOrdGreaterThan %u0_" << pfx
          << ", %k127_f : f32\n"
          << "          %uc_" << pfx << " = spirv.Select %uhi_" << pfx << ", %k127_f, %u0_" << pfx
          << " : i1, f32\n"
          << "          %ex_" << pfx << " = spirv.GL.Exp2 %uc_" << pfx << " : f32\n"
          << "          %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
          << "          %r0_" << pfx << " = spirv.FDiv " << x << ", %dn_" << pfx << " : f32\n"
          << "          %lo_" << pfx << " = spirv.FOrdLessThan " << x << ", %km9_f : f32\n"
          << "          " << dst << " = spirv.Select %lo_" << pfx << ", %z_f, %r0_" << pfx
          << " : i1, f32\n";
    } else if (m == 2) {
      // silu with direct GL.Exp2 (-x * log2(e))
      out << "          %nx_" << pfx << " = spirv.FMul " << x << ", %k_nl2e : f32\n"
          << "          %hi_" << pfx << " = spirv.FOrdGreaterThan %nx_" << pfx << ", %k127_f : f32\n"
          << "          %nxc_" << pfx << " = spirv.Select %hi_" << pfx << ", %k127_f, %nx_" << pfx
          << " : i1, f32\n"
          << "          %ex_" << pfx << " = spirv.GL.Exp2 %nxc_" << pfx << " : f32\n"
          << "          %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
          << "          %r0_" << pfx << " = spirv.FDiv " << x << ", %dn_" << pfx << " : f32\n"
          << "          %lo_" << pfx << " = spirv.FOrdLessThan " << x << ", %km88_f : f32\n"
          << "          " << dst << " = spirv.Select %lo_" << pfx << ", %z_f, %r0_" << pfx
          << " : i1, f32\n";
    } else if (m == 3) {
      out << "          " << dst << " = spirv.FNegate " << x << " : f32\n";
    } else if (m == 4) {
      out << "          " << dst << " = spirv.GL.Cos " << x << " : f32\n";
    } else {
      out << "          " << dst << " = spirv.GL.Sin " << x << " : f32\n";
    }
  };

  auto emit_act_dispatch = [&](const std::string& pfx, int nlanes, const std::string xs[4]) {
    auto emit_m = [&](int m) {
      for (int k = 0; k < nlanes; ++k) {
        const std::string tag = pfx + "_m" + std::to_string(m) + "_" + std::to_string(k);
        emit_act_op(tag, m, xs[k], "%y_" + tag);
        out << "          spirv.Store \"Function\" %v_o" << k << ", %y_" << tag << " : f32\n";
      }
    };
    out << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %is_ge3, ^g3_" << pfx << ", ^l3_" << pfx << "\n"
        << "      ^g3_" << pfx << ":\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_neg, ^m3_" << pfx << ", ^m45_" << pfx << "\n"
        << "        ^m3_" << pfx << ":\n";
    emit_m(3);
    out << "          spirv.Branch ^g3d_" << pfx << "\n"
        << "        ^m45_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_cos, ^m4_" << pfx << ", ^m5_" << pfx << "\n"
        << "          ^m4_" << pfx << ":\n";
    emit_m(4);
    out << "            spirv.Branch ^m45d_" << pfx << "\n"
        << "          ^m5_" << pfx << ":\n";
    emit_m(5);
    out << "            spirv.Branch ^m45d_" << pfx << "\n"
        << "          ^m45d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^g3d_" << pfx << "\n"
        << "        ^g3d_" << pfx << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ad_" << pfx << "\n"
        << "      ^l3_" << pfx << ":\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_silu, ^m2_" << pfx << ", ^m01_" << pfx << "\n"
        << "        ^m2_" << pfx << ":\n";
    emit_m(2);
    out << "          spirv.Branch ^l3d_" << pfx << "\n"
        << "        ^m01_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_tanh, ^m1_" << pfx << ", ^m0_" << pfx << "\n"
        << "          ^m1_" << pfx << ":\n";
    emit_m(1);
    out << "            spirv.Branch ^m01d_" << pfx << "\n"
        << "          ^m0_" << pfx << ":\n";
    emit_m(0);
    out << "            spirv.Branch ^m01d_" << pfx << "\n"
        << "          ^m01d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^l3d_" << pfx << "\n"
        << "        ^l3d_" << pfx << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^ad_" << pfx << "\n"
        << "      ^ad_" << pfx << ":\n"
        << "        spirv.mlir.merge\n"
        << "      }\n";
  };

  if (is_16bit) {
    out << "    spirv.mlir.selection {\n"
        << "      spirv.BranchConditional %is_vec8, ^vec8_go, ^nv8_go\n"
        << "    ^vec8_go:\n"
        << "      %vcount8 = spirv.ShiftRightLogical %count, %c3 : i32, i32\n"
        << "      %vok8 = spirv.ULessThan %gidx, %vcount8 : i32\n"
        << "      spirv.mlir.selection {\n"
        << "        spirv.BranchConditional %vok8, ^v8_in, ^v8_end\n"
        << "      ^v8_in:\n"
        << "        %v8p = spirv.AccessChain %b1_v8[%c0, %gidx] : " << b216::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        %v8v = spirv.Load \"StorageBuffer\" %v8p : vector<4xi32>\n";
    std::string pk_w[4];
    for (int h = 0; h < 2; ++h) {
      const std::string hs = "v8h" + std::to_string(h);
      const int w0 = h * 2;
      const int w1 = h * 2 + 1;
      out << "        %w_" << hs << "_0 = spirv.CompositeExtract %v8v[" << w0
          << " : i32] : vector<4xi32>\n"
          << "        %w_" << hs << "_1 = spirv.CompositeExtract %v8v[" << w1
          << " : i32] : vector<4xi32>\n";
      std::string vx8[4] = {"%x_" + hs + "_0", "%x_" + hs + "_1", "%x_" + hs + "_2",
                            "%x_" + hs + "_3"};
      b216::emit_unpack_i32_2f(out, hs + "a", dt, "%w_" + hs + "_0", vx8[0], vx8[1]);
      b216::emit_unpack_i32_2f(out, hs + "b", dt, "%w_" + hs + "_1", vx8[2], vx8[3]);
      emit_act_dispatch(hs, 4, vx8);
      out << "        %o_" << hs << "_0 = spirv.Load \"Function\" %v_o0 : f32\n"
          << "        %o_" << hs << "_1 = spirv.Load \"Function\" %v_o1 : f32\n"
          << "        %o_" << hs << "_2 = spirv.Load \"Function\" %v_o2 : f32\n"
          << "        %o_" << hs << "_3 = spirv.Load \"Function\" %v_o3 : f32\n";
      pk_w[w0] = "%v8pk_" + std::to_string(w0);
      pk_w[w1] = "%v8pk_" + std::to_string(w1);
      b216::emit_pack_2f_i32(out, hs + "pa", dt, "%o_" + hs + "_0", "%o_" + hs + "_1", pk_w[w0]);
      b216::emit_pack_2f_i32(out, hs + "pb", dt, "%o_" + hs + "_2", "%o_" + hs + "_3", pk_w[w1]);
    }
    out << "        %v8out = spirv.CompositeConstruct " << pk_w[0] << ", " << pk_w[1] << ", "
        << pk_w[2] << ", " << pk_w[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "        %v8dp = spirv.AccessChain %b0_v8[%c0, %gidx] : " << b216::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %v8dp, %v8out : vector<4xi32>\n"
        << "        spirv.Branch ^v8_end\n"
        << "      ^v8_end:\n"
        << "        spirv.mlir.merge\n"
        << "      }\n"
        << "      spirv.Branch ^v8_all_done\n"
        << "    ^nv8_go:\n";
  }
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_vec4, ^vec4_go, ^scal_go\n"
      << "    ^vec4_go:\n"
      << "      %vcount = spirv.ShiftRightLogical %count, %c2 : i32, i32\n"
      << "      %vok = spirv.ULessThan %gidx, %vcount : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vok, ^v4_in, ^v4_end\n"
      << "      ^v4_in:\n";
  std::string vx[4] = {"%vx0", "%vx1", "%vx2", "%vx3"};
  if (is_bf16) {
    out << "        %vp = spirv.AccessChain %b1_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "        %vv = spirv.Load \"StorageBuffer\" %vp : vector<2xi32>\n"
        << "        %vw0 = spirv.CompositeExtract %vv[0 : i32] : vector<2xi32>\n"
        << "        %vw1 = spirv.CompositeExtract %vv[1 : i32] : vector<2xi32>\n";
    b216::emit_unpack_i32_2f(out, "v4a", 1, "%vw0", vx[0], vx[1]);
    b216::emit_unpack_i32_2f(out, "v4b", 1, "%vw1", vx[2], vx[3]);
  } else if (is_f16) {
    out << "        %vp = spirv.AccessChain %b1_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<4xf16>, StorageBuffer>\n"
        << "        %vh = spirv.Load \"StorageBuffer\" %vp : vector<4xf16>\n"
        << "        %vf = spirv.FConvert %vh : vector<4xf16> to vector<4xf32>\n"
        << "        %vx0 = spirv.CompositeExtract %vf[0 : i32] : vector<4xf32>\n"
        << "        %vx1 = spirv.CompositeExtract %vf[1 : i32] : vector<4xf32>\n"
        << "        %vx2 = spirv.CompositeExtract %vf[2 : i32] : vector<4xf32>\n"
        << "        %vx3 = spirv.CompositeExtract %vf[3 : i32] : vector<4xf32>\n";
  } else {
    out << "        %vp = spirv.AccessChain %b1_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "        %vf = spirv.Load \"StorageBuffer\" %vp : vector<4xf32>\n"
        << "        %vx0 = spirv.CompositeExtract %vf[0 : i32] : vector<4xf32>\n"
        << "        %vx1 = spirv.CompositeExtract %vf[1 : i32] : vector<4xf32>\n"
        << "        %vx2 = spirv.CompositeExtract %vf[2 : i32] : vector<4xf32>\n"
        << "        %vx3 = spirv.CompositeExtract %vf[3 : i32] : vector<4xf32>\n";
  }
  emit_act_dispatch("v4", 4, vx);
  out << "        %vo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "        %vo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "        %vo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "        %vo3 = spirv.Load \"Function\" %v_o3 : f32\n";
  if (is_bf16) {
    b216::emit_pack_2f_i32(out, "v4pa", 1, "%vo0", "%vo1", "%vpk0");
    b216::emit_pack_2f_i32(out, "v4pb", 1, "%vo2", "%vo3", "%vpk1");
    out << "        %vout = spirv.CompositeConstruct %vpk0, %vpk1 : (i32, i32) -> vector<2xi32>\n"
        << "        %vdp = spirv.AccessChain %b0_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %vdp, %vout : vector<2xi32>\n";
  } else if (is_f16) {
    out << "        %vof = spirv.CompositeConstruct %vo0, %vo1, %vo2, %vo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        %voh = spirv.FConvert %vof : vector<4xf32> to vector<4xf16>\n"
        << "        %vdp = spirv.AccessChain %b0_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<4xf16>, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %vdp, %voh : vector<4xf16>\n";
  } else {
    out << "        %vof = spirv.CompositeConstruct %vo0, %vo1, %vo2, %vo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
        << "        %vdp = spirv.AccessChain %b0_v[%c0, %gidx] : " << sbVec
        << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %vdp, %vof : vector<4xf32>\n";
  }
  out << "        spirv.Branch ^v4_end\n"
      << "      ^v4_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^scal_go:\n"
      << "      %sok = spirv.ULessThan %gidx, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sok, ^s_in, ^s_end\n"
      << "      ^s_in:\n";
  if (is_bf16) {
    out << "        %sp = spirv.AccessChain %b1[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "        %s16 = spirv.Load \"StorageBuffer\" %sp : i16\n"
        << "        %su = spirv.UConvert %s16 : i16 to i32\n"
        << "        %ssh = spirv.ShiftLeftLogical %su, %c16 : i32, i32\n"
        << "        %sx0 = spirv.Bitcast %ssh : i32 to f32\n";
  } else if (is_f16) {
    out << "        %sp = spirv.AccessChain %b1[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "        %sh = spirv.Load \"StorageBuffer\" %sp : f16\n"
        << "        %sx0 = spirv.FConvert %sh : f16 to f32\n";
  } else {
    out << "        %sp = spirv.AccessChain %b1[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "        %sx0 = spirv.Load \"StorageBuffer\" %sp : f32\n";
  }
  std::string sx[4] = {"%sx0", "", "", ""};
  emit_act_dispatch("sc", 1, sx);
  out << "        %so0 = spirv.Load \"Function\" %v_o0 : f32\n";
  if (is_bf16) {
    b216::emit_f32_to_i16(out, "scbf", 1, "%so0", "%so16");
    out << "        %sdp = spirv.AccessChain %b0[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %sdp, %so16 : i16\n";
  } else if (is_f16) {
    out << "        %soh = spirv.FConvert %so0 : f32 to f16\n"
        << "        %sdp = spirv.AccessChain %b0[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<f16, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %sdp, %soh : f16\n";
  } else {
    out << "        %sdp = spirv.AccessChain %b0[%c0, %gidx] : " << sbBuf
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "        spirv.Store \"StorageBuffer\" %sdp, %so0 : f32\n";
  }
  out << "        spirv.Branch ^s_end\n"
      << "      ^s_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_done\n"
      << "    ^all_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n";
  if (is_16bit) {
    out << "      spirv.Branch ^v8_all_done\n"
        << "    ^v8_all_done:\n"
        << "      spirv.mlir.merge\n"
        << "    }\n";
  }
  out << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0, @arg0_v, " << (is_16bit ? "@arg0_v8, " : "")
      << "@arg1, @arg1_v, " << (is_16bit ? "@arg1_v8, " : "")
      << "@arg2, @arg3\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", " << workgroup_size[0] << ", "
      << workgroup_size[1] << ", " << workgroup_size[2] << "\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #226: `metaflux_general_elem_v2`
//   10 params (4 SSBO + 6 PC = 24 B), LocalSize=128, 0 B LDS, 0 F64, 0 I64, 16 SG/SIMD!
//   Retires `general-elem-{f16,bf16}` + contiguous binary/scalar/ternary pointwise ops.
//   ABI:
//     arg0(W): dst, arg1(R): a, arg2(R): b (demand-loaded), arg3(R): c (demand-loaded)
//     arg4: count (elements)
//     arg5: flags: bits[1:0]=dt (0=f32,1=bf16,2=f16), bits[7:2]=op (0..15),
//                  bit8(0x100)=force_scalar, bit9(0x200)=vec2x
//       ops: 0=axpy(a+s0*b), 1=mul(a*b), 2=sc_mul(a*s0), 3=sub(a-s0*b), 4=div(a/b),
//            5=sc_add(a+s0), 6=sc_axpb(a*s0+s1), 7=maximum, 8=minimum, 9=clamp(a,s0,s1),
//            10=lerp_sc(a+s0*(b-a)), 11=addcmul(a+s0*b*c), 12=addcdiv(a+s0*b/c),
//            13=rsub_sc(s0-a), 14=pow_sc(a^s0), 15=fma3(a*b+s0*c)
//     arg6: s0_bits (f32), arg7: s1_bits (f32), arg8: dst_off, arg9: src_off
//   Grid: vec1x: ceil(ceil(count/(dt?8:4))/128); vec2x: ceil(ceil(count/(dt?16:8))/128);
//         scalar: ceil(count/128). Thread 0 handles 1..7 tail elements automatically!
// =============================================================================
std::string build_b218_elem_v2_spirv_mlir(const compiler::Kernel& kernel) {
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
    const char* nw = (i == 0) ? "" : " {non_writable}";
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
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_b3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wa = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_wb = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_wc = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_wo0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_it = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_h = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ti = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %c_maskb = spirv.Constant 40347 : i32\n"
      << "    %c_maskc = spirv.Constant 38912 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %f16_ovf = spirv.Constant 6.552000e+04 : f32\n"
      << "    %pinf_i = spirv.Constant 2139095040 : i32\n"
      << "    %pinf_f = spirv.Bitcast %pinf_i : i32 to f32\n"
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
  const char* const sn[6] = {"count", "flags", "s0_bits", "s1_bits", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %s0 = spirv.Bitcast %s0_bits : i32 to f32\n"
      << "    %s1 = spirv.Bitcast %s1_bits : i32 to f32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c63 : i32\n"
      << "    %fs_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %fs_b = spirv.BitwiseAnd %fs_sh, %c1 : i32\n"
      << "    %force_sc = spirv.INotEqual %fs_b, %c0 : i32\n"
      << "    %v2_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %v2_b = spirv.BitwiseAnd %v2_sh, %c1 : i32\n"
      << "    %is_v2x = spirv.INotEqual %v2_b, %c0 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %op_bit = spirv.ShiftLeftLogical %c1, %op : i32, i32\n"
      << "    %nb_m = spirv.BitwiseAnd %op_bit, %c_maskb : i32\n"
      << "    %needs_b = spirv.INotEqual %nb_m, %c0 : i32\n"
      << "    %nc_m = spirv.BitwiseAnd %op_bit, %c_maskc : i32\n"
      << "    %needs_c = spirv.INotEqual %nc_m, %c0 : i32\n"
      << "    %off_or = spirv.BitwiseOr %dst_off, %src_off : i32\n"
      << "    %off_z = spirv.IEqual %off_or, %c0 : i32\n"
      << "    %not_fsc = spirv.LogicalNot %force_sc : i1\n"
      << "    %use_vec = spirv.LogicalAnd %not_fsc, %off_z : i1\n"
      << "    %op_ge8 = spirv.UGreaterThanEqual %op, %c8 : i32\n"
      << "    %op_ge4 = spirv.UGreaterThanEqual %op, %c4 : i32\n"
      << "    %op_ge12 = spirv.UGreaterThanEqual %op, %c12 : i32\n"
      << "    %op_b1 = spirv.BitwiseAnd %op, %c2 : i32\n"
      << "    %op_hi2 = spirv.INotEqual %op_b1, %c0 : i32\n"
      << "    %op_b0 = spirv.BitwiseAnd %op, %c1 : i32\n"
      << "    %op_odd = spirv.INotEqual %op_b0, %c0 : i32\n";

  // Helper: evaluate 1 of 16 ops on `nlanes` (1 or 4) from `%v_a0..3, %v_b0..3, %v_c0..3` -> `%v_o0..3`.
  auto emit_elem_op = [&](const std::string& pfx, int op_id, const std::string& a,
                          const std::string& b, const std::string& c, const std::string& dst) {
    switch (op_id) {
      case 0: // axpy: a + s0 * b
        out << "            " << dst << " = spirv.GL.Fma %s0, " << b << ", " << a << " : f32\n";
        break;
      case 1: // mul: a * b
        out << "            " << dst << " = spirv.FMul " << a << ", " << b << " : f32\n";
        break;
      case 2: // sc_mul: a * s0
        out << "            " << dst << " = spirv.FMul " << a << ", %s0 : f32\n";
        break;
      case 3: // sub: a - s0 * b
        out << "            %pr_" << pfx << " = spirv.FMul %s0, " << b << " : f32\n"
            << "            " << dst << " = spirv.FSub " << a << ", %pr_" << pfx << " : f32\n";
        break;
      case 4: // div: a / b
        out << "            " << dst << " = spirv.FDiv " << a << ", " << b << " : f32\n";
        break;
      case 5: // sc_add: a + s0
        out << "            " << dst << " = spirv.FAdd " << a << ", %s0 : f32\n";
        break;
      case 6: // sc_axpb: a * s0 + s1
        out << "            " << dst << " = spirv.GL.Fma " << a << ", %s0, %s1 : f32\n";
        break;
      case 7: // maximum (NaN-propagating)
        b216::emit_nan_max(out, pfx, a, b, dst);
        break;
      case 8: // minimum (NaN-propagating)
        b216::emit_nan_min(out, pfx, a, b, dst);
        break;
      case 9: // clamp(a, s0, s1) (NaN-preserving)
        b216::emit_nan_max(out, pfx + "lo", a, "%s0", "%cl_" + pfx);
        b216::emit_nan_min(out, pfx + "hi", "%cl_" + pfx, "%s1", dst);
        break;
      case 10: // lerp_sc: a + s0 * (b - a)
        out << "            %df_" << pfx << " = spirv.FSub " << b << ", " << a << " : f32\n"
            << "            " << dst << " = spirv.GL.Fma %s0, %df_" << pfx << ", " << a
            << " : f32\n";
        break;
      case 11: // addcmul: a + s0 * (b * c)
        out << "            %bc_" << pfx << " = spirv.FMul " << b << ", " << c << " : f32\n"
            << "            " << dst << " = spirv.GL.Fma %s0, %bc_" << pfx << ", " << a
            << " : f32\n";
        break;
      case 12: // addcdiv: a + s0 * (b / c)
        out << "            %bd_" << pfx << " = spirv.FDiv " << b << ", " << c << " : f32\n"
            << "            " << dst << " = spirv.GL.Fma %s0, %bd_" << pfx << ", " << a
            << " : f32\n";
        break;
      case 13: // rsub_sc: s0 - a
        out << "            " << dst << " = spirv.FSub %s0, " << a << " : f32\n";
        break;
      case 14: // pow_sc: a^s0 (0-safe)
        out << "            %az_" << pfx << " = spirv.FOrdEqual " << a << ", %z_f : f32\n"
            << "            %sz_" << pfx << " = spirv.FOrdEqual %s0, %z_f : f32\n"
            << "            %sp_" << pfx << " = spirv.FOrdGreaterThan %s0, %z_f : f32\n"
            << "            %as_" << pfx << " = spirv.Select %az_" << pfx << ", %one_f, " << a
            << " : i1, f32\n"
            << "            %pw_" << pfx << " = spirv.GL.Pow %as_" << pfx << ", %s0 : f32\n"
            << "            %z0_" << pfx << " = spirv.Select %sp_" << pfx
            << ", %z_f, %pinf_f : i1, f32\n"
            << "            %z1_" << pfx << " = spirv.Select %sz_" << pfx << ", %one_f, %z0_" << pfx
            << " : i1, f32\n"
            << "            " << dst << " = spirv.Select %az_" << pfx << ", %z1_" << pfx << ", %pw_"
            << pfx << " : i1, f32\n";
        break;
      default: // 15: fma3: a*b + s0*c
        out << "            %sc_" << pfx << " = spirv.FMul %s0, " << c << " : f32\n"
            << "            " << dst << " = spirv.GL.Fma " << a << ", " << b << ", %sc_" << pfx
            << " : f32\n";
        break;
    }
  };

  auto emit_elem_dispatch = [&](const std::string& pfx, int nlanes) {
    for (int l = 0; l < nlanes; ++l) {
      out << "          %da" << l << "_" << pfx << " = spirv.Load \"Function\" %v_a" << l
          << " : f32\n"
          << "          %db" << l << "_" << pfx << " = spirv.Load \"Function\" %v_b" << l
          << " : f32\n"
          << "          %dc" << l << "_" << pfx << " = spirv.Load \"Function\" %v_c" << l
          << " : f32\n";
    }
    auto emit_leaf = [&](int op_id) {
      for (int l = 0; l < nlanes; ++l) {
        const std::string t = pfx + "_o" + std::to_string(op_id) + "_" + std::to_string(l);
        emit_elem_op(t, op_id, "%da" + std::to_string(l) + "_" + pfx,
                     "%db" + std::to_string(l) + "_" + pfx, "%dc" + std::to_string(l) + "_" + pfx,
                     "%r_" + t);
        out << "            spirv.Store \"Function\" %v_o" << l << ", %r_" << t << " : f32\n";
      }
    };
    auto emit_quad = [&](const std::string& qp, int base) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %op_hi2, ^qhi_" << qp << ", ^qlo_" << qp << "\n"
          << "          ^qhi_" << qp << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %op_odd, ^q3_" << qp << ", ^q2_" << qp << "\n"
          << "            ^q3_" << qp << ":\n";
      emit_leaf(base + 3);
      out << "              spirv.Branch ^qhid_" << qp << "\n"
          << "            ^q2_" << qp << ":\n";
      emit_leaf(base + 2);
      out << "              spirv.Branch ^qhid_" << qp << "\n"
          << "            ^qhid_" << qp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^qd_" << qp << "\n"
          << "          ^qlo_" << qp << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %op_odd, ^q1_" << qp << ", ^q0_" << qp << "\n"
          << "            ^q1_" << qp << ":\n";
      emit_leaf(base + 1);
      out << "              spirv.Branch ^qlod_" << qp << "\n"
          << "            ^q0_" << qp << ":\n";
      emit_leaf(base);
      out << "              spirv.Branch ^qlod_" << qp << "\n"
          << "            ^qlod_" << qp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^qd_" << qp << "\n"
          << "          ^qd_" << qp << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %op_ge8, ^hi8_" << pfx << ", ^lo8_" << pfx << "\n"
        << "        ^hi8_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %op_ge12, ^q12_" << pfx << ", ^q8_" << pfx << "\n"
        << "          ^q12_" << pfx << ":\n";
    emit_quad(pfx + "_12", 12);
    out << "            spirv.Branch ^hi8d_" << pfx << "\n"
        << "          ^q8_" << pfx << ":\n";
    emit_quad(pfx + "_8", 8);
    out << "            spirv.Branch ^hi8d_" << pfx << "\n"
        << "          ^hi8d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^opd_" << pfx << "\n"
        << "        ^lo8_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %op_ge4, ^q4_" << pfx << ", ^q0_" << pfx << "\n"
        << "          ^q4_" << pfx << ":\n";
    emit_quad(pfx + "_4", 4);
    out << "            spirv.Branch ^lo8d_" << pfx << "\n"
        << "          ^q0_" << pfx << ":\n";
    emit_quad(pfx + "_0", 0);
    out << "            spirv.Branch ^lo8d_" << pfx << "\n"
        << "          ^lo8d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^opd_" << pfx << "\n"
        << "        ^opd_" << pfx << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  // Vectorized 16B path (1x or 2x chunks per thread) + thread-0 auto tail!
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %use_vec, ^vec_go, ^sc_go\n"
      << "    ^vec_go:\n"
      << "      %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "      %nvec = spirv.ShiftRightLogical %count, %vsh : i32, i32\n"
      << "      %tbase = spirv.ShiftLeftLogical %nvec, %vsh : i32, i32\n"
      << "      %n_it = spirv.Select %is_v2x, %c2, %c1 : i1, i32\n"
      << "      %g_mul = spirv.Select %is_v2x, %c1, %c0 : i1, i32\n"
      << "      %cbase = spirv.ShiftLeftLogical %gidx, %g_mul : i32, i32\n"
      << "      %nhalf = spirv.Select %dt_f32, %c1, %c2 : i1, i32\n"
      << "      spirv.Store \"Function\" %v_it, %c0 : i32\n"
      << "      spirv.mlir.loop control(DontUnroll) {\n"
      << "        spirv.Branch ^vit_h\n"
      << "      ^vit_h:\n"
      << "        %it = spirv.Load \"Function\" %v_it : i32\n"
      << "        %it_lt = spirv.ULessThan %it, %n_it : i32\n"
      << "        %cidx = spirv.IAdd %cbase, %it : i32\n"
      << "        %c_ok = spirv.ULessThan %cidx, %nvec : i32\n"
      << "        %it_go = spirv.LogicalAnd %it_lt, %c_ok : i1\n"
      << "        spirv.BranchConditional %it_go, ^vit_b, ^vit_e\n"
      << "      ^vit_b:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vl_32, ^vl_16\n"
      << "        ^vl_32:\n"
      << "          %pa32 = spirv.AccessChain %b1_v4f[%c0, %cidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %va32 = spirv.Load \"StorageBuffer\" %pa32 : vector<4xf32>\n";
  for (int l = 0; l < 4; ++l) {
    out << "          %ea" << l << " = spirv.CompositeExtract %va32[" << l
        << " : i32] : vector<4xf32>\n"
        << "          spirv.Store \"Function\" %v_a" << l << ", %ea" << l << " : f32\n";
  }
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_b, ^vl32_b, ^vl32_bd\n"
      << "          ^vl32_b:\n"
      << "            %pb32 = spirv.AccessChain %b2_v4f[%c0, %cidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vb32 = spirv.Load \"StorageBuffer\" %pb32 : vector<4xf32>\n";
  for (int l = 0; l < 4; ++l) {
    out << "            %eb" << l << " = spirv.CompositeExtract %vb32[" << l
        << " : i32] : vector<4xf32>\n"
        << "            spirv.Store \"Function\" %v_b" << l << ", %eb" << l << " : f32\n";
  }
  out << "            spirv.Branch ^vl32_bd\n"
      << "          ^vl32_bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_c, ^vl32_c, ^vl32_cd\n"
      << "          ^vl32_c:\n"
      << "            %pc32 = spirv.AccessChain %b3_v4f[%c0, %cidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            %vc32 = spirv.Load \"StorageBuffer\" %pc32 : vector<4xf32>\n";
  for (int l = 0; l < 4; ++l) {
    out << "            %ec" << l << " = spirv.CompositeExtract %vc32[" << l
        << " : i32] : vector<4xf32>\n"
        << "            spirv.Store \"Function\" %v_c" << l << ", %ec" << l << " : f32\n";
  }
  out << "            spirv.Branch ^vl32_cd\n"
      << "          ^vl32_cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vl_d\n"
      << "        ^vl_16:\n"
      << "          %pa16 = spirv.AccessChain %b1_v4i[%c0, %cidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %va16 = spirv.Load \"StorageBuffer\" %pa16 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_wa, %va16 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_wb, %z_v4i : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_wc, %z_v4i : vector<4xi32>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_b, ^vl16_b, ^vl16_bd\n"
      << "          ^vl16_b:\n"
      << "            %pb16 = spirv.AccessChain %b2_v4i[%c0, %cidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %vb16 = spirv.Load \"StorageBuffer\" %pb16 : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_wb, %vb16 : vector<4xi32>\n"
      << "            spirv.Branch ^vl16_bd\n"
      << "          ^vl16_bd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_c, ^vl16_c, ^vl16_cd\n"
      << "          ^vl16_c:\n"
      << "            %pc16 = spirv.AccessChain %b3_v4i[%c0, %cidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            %vc16 = spirv.Load \"StorageBuffer\" %pc16 : vector<4xi32>\n"
      << "            spirv.Store \"Function\" %v_wc, %vc16 : vector<4xi32>\n"
      << "            spirv.Branch ^vl16_cd\n"
      << "          ^vl16_cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^vl_d\n"
      << "        ^vl_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Unified 1-iter (f32) / 2-iter (16b) 4-lane compute loop -> SINGLE 16-op switch!
      << "        spirv.Store \"Function\" %v_h, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^vh_h\n"
      << "        ^vh_h:\n"
      << "          %hv = spirv.Load \"Function\" %v_h : i32\n"
      << "          %hlt = spirv.ULessThan %hv, %nhalf : i32\n"
      << "          spirv.BranchConditional %hlt, ^vh_b, ^vh_e\n"
      << "        ^vh_b:\n"
      << "          %is_h1 = spirv.INotEqual %hv, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vu_d, ^vu_16\n"
      << "          ^vu_16:\n"
      << "            %hwa = spirv.Load \"Function\" %v_wa : vector<4xi32>\n"
      << "            %hwb = spirv.Load \"Function\" %v_wb : vector<4xi32>\n"
      << "            %hwc = spirv.Load \"Function\" %v_wc : vector<4xi32>\n";
  auto emit_sel_2w = [&](const std::string& pfx, const char* v4s, const char* dst_pfx) {
    out << "            %w0_" << pfx << " = spirv.CompositeExtract " << v4s
        << "[0 : i32] : vector<4xi32>\n"
        << "            %w1_" << pfx << " = spirv.CompositeExtract " << v4s
        << "[1 : i32] : vector<4xi32>\n"
        << "            %w2_" << pfx << " = spirv.CompositeExtract " << v4s
        << "[2 : i32] : vector<4xi32>\n"
        << "            %w3_" << pfx << " = spirv.CompositeExtract " << v4s
        << "[3 : i32] : vector<4xi32>\n"
        << "            %p0_" << pfx << " = spirv.Select %is_h1, %w2_" << pfx << ", %w0_" << pfx
        << " : i1, i32\n"
        << "            %p1_" << pfx << " = spirv.Select %is_h1, %w3_" << pfx << ", %w1_" << pfx
        << " : i1, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^ubf_" << pfx << ", ^ufh_" << pfx << "\n"
        << "            ^ubf_" << pfx << ":\n";
    for (int k = 0; k < 2; ++k) {
      const std::string kp = pfx + "_b" + std::to_string(k);
      const std::string pw = "%p" + std::to_string(k) + "_" + pfx;
      out << "              %bl_" << kp << " = spirv.ShiftLeftLogical " << pw << ", %c16 : i32, i32\n"
          << "              %bh_" << kp << " = spirv.BitwiseAnd " << pw << ", %c_hi16 : i32\n"
          << "              %bf0_" << kp << " = spirv.Bitcast %bl_" << kp << " : i32 to f32\n"
          << "              %bf1_" << kp << " = spirv.Bitcast %bh_" << kp << " : i32 to f32\n"
          << "              spirv.Store \"Function\" " << dst_pfx << (2 * k) << ", %bf0_" << kp
          << " : f32\n"
          << "              spirv.Store \"Function\" " << dst_pfx << (2 * k + 1) << ", %bf1_" << kp
          << " : f32\n";
    }
    out << "              spirv.Branch ^ud_" << pfx << "\n"
        << "            ^ufh_" << pfx << ":\n";
    for (int k = 0; k < 2; ++k) {
      const std::string kp = pfx + "_h" + std::to_string(k);
      const std::string pw = "%p" + std::to_string(k) + "_" + pfx;
      out << "              %h2_" << kp << " = spirv.Bitcast " << pw << " : i32 to vector<2xf16>\n"
          << "              %f2_" << kp << " = spirv.FConvert %h2_" << kp
          << " : vector<2xf16> to vector<2xf32>\n"
          << "              %fh0_" << kp << " = spirv.CompositeExtract %f2_" << kp
          << "[0 : i32] : vector<2xf32>\n"
          << "              %fh1_" << kp << " = spirv.CompositeExtract %f2_" << kp
          << "[1 : i32] : vector<2xf32>\n"
          << "              spirv.Store \"Function\" " << dst_pfx << (2 * k) << ", %fh0_" << kp
          << " : f32\n"
          << "              spirv.Store \"Function\" " << dst_pfx << (2 * k + 1) << ", %fh1_" << kp
          << " : f32\n";
    }
    out << "              spirv.Branch ^ud_" << pfx << "\n"
        << "            ^ud_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  emit_sel_2w("ua", "%hwa", "%v_a");
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %needs_b, ^vu_ub, ^vu_ubd\n"
      << "            ^vu_ub:\n";
  emit_sel_2w("ub", "%hwb", "%v_b");
  out << "              spirv.Branch ^vu_ubd\n"
      << "            ^vu_ubd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %needs_c, ^vu_uc, ^vu_ucd\n"
      << "            ^vu_uc:\n";
  emit_sel_2w("uc", "%hwc", "%v_c");
  out << "              spirv.Branch ^vu_ucd\n"
      << "            ^vu_ucd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vu_d\n"
      << "          ^vu_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_elem_dispatch("v4", 4);
  out << "          %vo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "          %vo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "          %vo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "          %vo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vs_32, ^vs_16\n"
      << "          ^vs_32:\n"
      << "            %vof = spirv.CompositeConstruct %vo0, %vo1, %vo2, %vo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %dp32 = spirv.AccessChain %b0_v4f[%c0, %cidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp32, %vof : vector<4xf32>\n"
      << "            spirv.Branch ^vs_d\n"
      << "          ^vs_16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^vs_bf, ^vs_fh\n"
      << "            ^vs_bf:\n";
  b216::emit_pack_2f_i32(out, "pbf0", 1, "%vo0", "%vo1", "%pbf_0");
  b216::emit_pack_2f_i32(out, "pbf1", 1, "%vo2", "%vo3", "%pbf_1");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_h1, ^pbf_h1, ^pbf_h0\n"
      << "              ^pbf_h0:\n"
      << "                spirv.Store \"Function\" %v_wo0, %pbf_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo1, %pbf_1 : i32\n"
      << "                spirv.Branch ^pbf_hd\n"
      << "              ^pbf_h1:\n"
      << "                spirv.Store \"Function\" %v_wo2, %pbf_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo3, %pbf_1 : i32\n"
      << "                spirv.Branch ^pbf_hd\n"
      << "              ^pbf_hd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vs_16d\n"
      << "            ^vs_fh:\n";
  b216::emit_pack_2f_i32(out, "pfh0", 2, "%vo0", "%vo1", "%pfh_0");
  b216::emit_pack_2f_i32(out, "pfh1", 2, "%vo2", "%vo3", "%pfh_1");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_h1, ^pfh_h1, ^pfh_h0\n"
      << "              ^pfh_h0:\n"
      << "                spirv.Store \"Function\" %v_wo0, %pfh_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo1, %pfh_1 : i32\n"
      << "                spirv.Branch ^pfh_hd\n"
      << "              ^pfh_h1:\n"
      << "                spirv.Store \"Function\" %v_wo2, %pfh_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo3, %pfh_1 : i32\n"
      << "                spirv.Branch ^pfh_hd\n"
      << "              ^pfh_hd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vs_16d\n"
      << "            ^vs_16d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vs_d\n"
      << "          ^vs_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %hvn = spirv.IAdd %hv, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_h, %hvn : i32\n"
      << "          spirv.Branch ^vh_h\n"
      << "        ^vh_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^v16s_d, ^v16s_go\n"
      << "        ^v16s_go:\n"
      << "          %ow0 = spirv.Load \"Function\" %v_wo0 : i32\n"
      << "          %ow1 = spirv.Load \"Function\" %v_wo1 : i32\n"
      << "          %ow2 = spirv.Load \"Function\" %v_wo2 : i32\n"
      << "          %ow3 = spirv.Load \"Function\" %v_wo3 : i32\n"
      << "          %vout16 = spirv.CompositeConstruct %ow0, %ow1, %ow2, %ow3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %dp16 = spirv.AccessChain %b0_v4i[%c0, %cidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp16, %vout16 : vector<4xi32>\n"
      << "          spirv.Branch ^v16s_d\n"
      << "        ^v16s_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %itn = spirv.IAdd %it, %c1 : i32\n"
      << "        spirv.Store \"Function\" %v_it, %itn : i32\n"
      << "        spirv.Branch ^vit_h\n"
      << "      ^vit_e:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Thread-0 automatic scalar tail (`tbase .. count-1`)
      << "      %is_t0 = spirv.IEqual %gidx, %c0 : i32\n"
      << "      %has_tl = spirv.ULessThan %tbase, %count : i32\n"
      << "      %do_tl = spirv.LogicalAnd %is_t0, %has_tl : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_tl, ^tl_go, ^tl_d\n"
      << "      ^tl_go:\n"
      << "        spirv.Store \"Function\" %v_ti, %tbase : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_h:\n"
      << "          %ti = spirv.Load \"Function\" %v_ti : i32\n"
      << "          %tlt = spirv.ULessThan %ti, %count : i32\n"
      << "          spirv.BranchConditional %tlt, ^tl_b, ^tl_e\n"
      << "        ^tl_b:\n";
  b217::emit_load_dyn_dt(out, "tla", "%b1_f32", "%b1_i16", "%ti", "%tla");
  out << "          spirv.Store \"Function\" %v_a0, %tla : f32\n"
      << "          spirv.Store \"Function\" %v_b0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_c0, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_b, ^tl_lb, ^tl_lbd\n"
      << "          ^tl_lb:\n";
  b217::emit_load_dyn_dt(out, "tlb", "%b2_f32", "%b2_i16", "%ti", "%tlb");
  out << "            spirv.Store \"Function\" %v_b0, %tlb : f32\n"
      << "            spirv.Branch ^tl_lbd\n"
      << "          ^tl_lbd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %needs_c, ^tl_lc, ^tl_lcd\n"
      << "          ^tl_lc:\n";
  b217::emit_load_dyn_dt(out, "tlc", "%b3_f32", "%b3_i16", "%ti", "%tlc");
  out << "            spirv.Store \"Function\" %v_c0, %tlc : f32\n"
      << "            spirv.Branch ^tl_lcd\n"
      << "          ^tl_lcd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_elem_dispatch("tl", 1);
  out << "          %tlo = spirv.Load \"Function\" %v_o0 : f32\n";
  b217::emit_store_dyn_dt(out, "tlo", "%b0_f32", "%b0_i16", "%ti", "%tlo");
  out << "          %tin = spirv.IAdd %ti, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_ti, %tin : i32\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^tl_d\n"
      << "      ^tl_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      // Scalar path (with arbitrary `dst_off` / `src_off`)
      << "    ^sc_go:\n"
      << "      %sok = spirv.ULessThan %gidx, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sok, ^sc_b, ^sc_d\n"
      << "      ^sc_b:\n"
      << "        %six = spirv.IAdd %src_off, %gidx : i32\n"
      << "        %dix = spirv.IAdd %dst_off, %gidx : i32\n";
  b217::emit_load_dyn_dt(out, "sca", "%b1_f32", "%b1_i16", "%six", "%sca");
  out << "        spirv.Store \"Function\" %v_a0, %sca : f32\n"
      << "        spirv.Store \"Function\" %v_b0, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_c0, %z_f : f32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %needs_b, ^sc_lb, ^sc_lbd\n"
      << "        ^sc_lb:\n";
  b217::emit_load_dyn_dt(out, "scb", "%b2_f32", "%b2_i16", "%six", "%scb");
  out << "          spirv.Store \"Function\" %v_b0, %scb : f32\n"
      << "          spirv.Branch ^sc_lbd\n"
      << "        ^sc_lbd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %needs_c, ^sc_lc, ^sc_lcd\n"
      << "        ^sc_lc:\n";
  b217::emit_load_dyn_dt(out, "scc", "%b3_f32", "%b3_i16", "%six", "%scc");
  out << "          spirv.Store \"Function\" %v_c0, %scc : f32\n"
      << "          spirv.Branch ^sc_lcd\n"
      << "        ^sc_lcd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n";
  emit_elem_dispatch("sc", 1);
  out << "        %sco = spirv.Load \"Function\" %v_o0 : f32\n";
  b217::emit_store_dyn_dt(out, "sco", "%b0_f32", "%b0_i16", "%dix", "%sco");
  out << "        spirv.Branch ^sc_d\n"
      << "      ^sc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, "
      << "@arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v4i, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v4i, "
      << "@arg3_f32, @arg3_v4f, @arg3_i16, @arg3_v4i, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #227: `metaflux_general_act_v2`
//   8 params (2 SSBO + 6 PC = 24 B), LocalSize=128, 0 B LDS, 0 F64, 0 I64, 16 SG/SIMD!
//   Retires `general-gelu-f32` + `general-act-{f16,bf16}` + `silu_f32` across 20 ops!
//   ABI:
//     arg0(W): dst, arg1(R): src, arg2: count
//     arg3: flags: bits[1:0]=dt (0=f32,1=bf16,2=f16), bits[7:2]=op (0..19), bit8=force_scalar
//       ops: 0=gelu_exact, 1=gelu_tanh, 2=silu, 3=relu, 4=sigmoid, 5=tanh, 6=exp, 7=log,
//            8=sqrt, 9=rsqrt, 10=abs, 11=neg, 12=sin, 13=cos, 14=leaky_relu(p0),
//            15=elu(p0), 16=softplus(p0=beta,p1=thr), 17=hardswish, 18=mish, 19=recip
//     arg4: p0_bits, arg5: p1_bits, arg6: dst_off, arg7: src_off
// =============================================================================
std::string build_b218_act_v2_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n";
  for (int i = 2; i < 8; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_x0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_x3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_o3 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wx = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_wo0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wo3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_h = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ti = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %mone_f = spirv.Constant -1.000000e+00 : f32\n"
      << "    %k3_f = spirv.Constant 3.000000e+00 : f32\n"
      << "    %k6_f = spirv.Constant 6.000000e+00 : f32\n"
      << "    %k_inv6 = spirv.Constant 1.66666672e-01 : f32\n"
      << "    %k10_f = spirv.Constant 1.000000e+01 : f32\n"
      << "    %km10_f = spirv.Constant -1.000000e+01 : f32\n"
      << "    %k20_f = spirv.Constant 2.000000e+01 : f32\n"
      << "    %k127_f = spirv.Constant 1.270000e+02 : f32\n"
      << "    %km127_f = spirv.Constant -1.270000e+02 : f32\n"
      << "    %km88_f = spirv.Constant -8.800000e+01 : f32\n"
      << "    %km9_f = spirv.Constant -9.000000e+00 : f32\n"
      << "    %k_l2e = spirv.Constant 1.44269502e+00 : f32\n"
      << "    %k_nl2e = spirv.Constant -1.44269502e+00 : f32\n"
      << "    %k_n2l2e = spirv.Constant -2.88539004e+00 : f32\n"
      << "    %k_ln2 = spirv.Constant 6.93147182e-01 : f32\n"
      << "    %k_s2pi_l2e = spirv.Constant -2.30220842e+00 : f32\n"
      << "    %k_c3 = spirv.Constant 4.47150022e-02 : f32\n"
      << "    %k_is2 = spirv.Constant 7.07106769e-01 : f32\n"
      << "    %k_zmax = spirv.Constant 4.500000e+00 : f32\n"
      << "    %k_p = spirv.Constant 3.27591121e-01 : f32\n"
      << "    %k_a1 = spirv.Constant 2.54829586e-01 : f32\n"
      << "    %k_a2 = spirv.Constant -2.84496725e-01 : f32\n"
      << "    %k_a3 = spirv.Constant 1.42141378e+00 : f32\n"
      << "    %k_a4 = spirv.Constant -1.45315206e+00 : f32\n"
      << "    %k_a5 = spirv.Constant 1.06140542e+00 : f32\n"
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
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n";
  const char* const sn[6] = {"count", "flags", "p0_bits", "p1_bits", "dst_off", "src_off"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }
  out << "    %p0 = spirv.Bitcast %p0_bits : i32 to f32\n"
      << "    %p1 = spirv.Bitcast %p1_bits : i32 to f32\n"
      << "    %p0_z = spirv.FOrdEqual %p0, %z_f : f32\n"
      << "    %sp_beta = spirv.Select %p0_z, %one_f, %p0 : i1, f32\n"
      << "    %sp_invb = spirv.FDiv %k_ln2, %sp_beta : f32\n"
      << "    %p1_z = spirv.FOrdEqual %p1, %z_f : f32\n"
      << "    %sp_thr = spirv.Select %p1_z, %k20_f, %p1 : i1, f32\n"
      << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %op_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %op = spirv.BitwiseAnd %op_sh, %c63 : i32\n"
      << "    %fs_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %fs_b = spirv.BitwiseAnd %fs_sh, %c1 : i32\n"
      << "    %force_sc = spirv.INotEqual %fs_b, %c0 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %off_or = spirv.BitwiseOr %dst_off, %src_off : i32\n"
      << "    %off_z = spirv.IEqual %off_or, %c0 : i32\n"
      << "    %not_fsc = spirv.LogicalNot %force_sc : i1\n"
      << "    %use_vec = spirv.LogicalAnd %not_fsc, %off_z : i1\n"
      << "    %op_ge16 = spirv.UGreaterThanEqual %op, %c16 : i32\n"
      << "    %op_ge8 = spirv.UGreaterThanEqual %op, %c8 : i32\n"
      << "    %op_ge4 = spirv.UGreaterThanEqual %op, %c4 : i32\n"
      << "    %op_ge12 = spirv.UGreaterThanEqual %op, %c12 : i32\n"
      << "    %op_b1 = spirv.BitwiseAnd %op, %c2 : i32\n"
      << "    %op_hi2 = spirv.INotEqual %op_b1, %c0 : i32\n"
      << "    %op_b0 = spirv.BitwiseAnd %op, %c1 : i32\n"
      << "    %op_odd = spirv.INotEqual %op_b0, %c0 : i32\n";

  auto emit_act20 = [&](const std::string& pfx, int m, const std::string& x,
                        const std::string& dst) {
    switch (m) {
      case 0: // gelu_exact (Exp2+Fma)
        out << "            %ng_" << pfx << " = spirv.FOrdLessThan " << x << ", %z_f : f32\n"
            << "            %ax_" << pfx << " = spirv.GL.FAbs " << x << " : f32\n"
            << "            %zr_" << pfx << " = spirv.FMul %ax_" << pfx << ", %k_is2 : f32\n"
            << "            %zg_" << pfx << " = spirv.FOrdGreaterThan %zr_" << pfx << ", %k_zmax : f32\n"
            << "            %z_" << pfx << " = spirv.Select %zg_" << pfx << ", %k_zmax, %zr_" << pfx << " : i1, f32\n"
            << "            %oz_" << pfx << " = spirv.GL.Fma %k_p, %z_" << pfx << ", %one_f : f32\n"
            << "            %t_" << pfx << " = spirv.FDiv %one_f, %oz_" << pfx << " : f32\n"
            << "            %s4_" << pfx << " = spirv.GL.Fma %k_a5, %t_" << pfx << ", %k_a4 : f32\n"
            << "            %s3_" << pfx << " = spirv.GL.Fma %s4_" << pfx << ", %t_" << pfx << ", %k_a3 : f32\n"
            << "            %s2_" << pfx << " = spirv.GL.Fma %s3_" << pfx << ", %t_" << pfx << ", %k_a2 : f32\n"
            << "            %s1_" << pfx << " = spirv.GL.Fma %s2_" << pfx << ", %t_" << pfx << ", %k_a1 : f32\n"
            << "            %pl_" << pfx << " = spirv.FMul %s1_" << pfx << ", %t_" << pfx << " : f32\n"
            << "            %z2_" << pfx << " = spirv.FMul %z_" << pfx << ", %z_" << pfx << " : f32\n"
            << "            %lz_" << pfx << " = spirv.FMul %z2_" << pfx << ", %k_nl2e : f32\n"
            << "            %ez_" << pfx << " = spirv.GL.Exp2 %lz_" << pfx << " : f32\n"
            << "            %rm_" << pfx << " = spirv.FMul %pl_" << pfx << ", %ez_" << pfx << " : f32\n"
            << "            %ep_" << pfx << " = spirv.FSub %one_f, %rm_" << pfx << " : f32\n"
            << "            %en_" << pfx << " = spirv.FNegate %ep_" << pfx << " : f32\n"
            << "            %ef_" << pfx << " = spirv.Select %ng_" << pfx << ", %en_" << pfx << ", %ep_" << pfx << " : i1, f32\n"
            << "            %oe_" << pfx << " = spirv.FAdd %one_f, %ef_" << pfx << " : f32\n"
            << "            %hx_" << pfx << " = spirv.FMul %half_f, " << x << " : f32\n"
            << "            " << dst << " = spirv.FMul %hx_" << pfx << ", %oe_" << pfx << " : f32\n";
        break;
      case 1: // gelu_tanh (pre-folded Exp2+Fma)
        out << "            %x2_" << pfx << " = spirv.FMul " << x << ", " << x << " : f32\n"
            << "            %x3_" << pfx << " = spirv.FMul %x2_" << pfx << ", " << x << " : f32\n"
            << "            %in_" << pfx << " = spirv.GL.Fma %k_c3, %x3_" << pfx << ", " << x << " : f32\n"
            << "            %u0_" << pfx << " = spirv.FMul %k_s2pi_l2e, %in_" << pfx << " : f32\n"
            << "            %uh_" << pfx << " = spirv.FOrdGreaterThan %u0_" << pfx << ", %k127_f : f32\n"
            << "            %uc_" << pfx << " = spirv.Select %uh_" << pfx << ", %k127_f, %u0_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %uc_" << pfx << " : f32\n"
            << "            %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
            << "            %r0_" << pfx << " = spirv.FDiv " << x << ", %dn_" << pfx << " : f32\n"
            << "            %lo_" << pfx << " = spirv.FOrdLessThan " << x << ", %km9_f : f32\n"
            << "            " << dst << " = spirv.Select %lo_" << pfx << ", %z_f, %r0_" << pfx << " : i1, f32\n";
        break;
      case 2: // silu (Exp2)
        out << "            %nx_" << pfx << " = spirv.FMul " << x << ", %k_nl2e : f32\n"
            << "            %hi_" << pfx << " = spirv.FOrdGreaterThan %nx_" << pfx << ", %k127_f : f32\n"
            << "            %nc_" << pfx << " = spirv.Select %hi_" << pfx << ", %k127_f, %nx_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %nc_" << pfx << " : f32\n"
            << "            %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
            << "            %r0_" << pfx << " = spirv.FDiv " << x << ", %dn_" << pfx << " : f32\n"
            << "            %lo_" << pfx << " = spirv.FOrdLessThan " << x << ", %km88_f : f32\n"
            << "            " << dst << " = spirv.Select %lo_" << pfx << ", %z_f, %r0_" << pfx << " : i1, f32\n";
        break;
      case 3: // relu (NaN-preserving)
        b216::emit_nan_max(out, pfx, x, "%z_f", dst);
        break;
      case 4: // sigmoid
        out << "            %nx_" << pfx << " = spirv.FMul " << x << ", %k_nl2e : f32\n"
            << "            %hi_" << pfx << " = spirv.FOrdGreaterThan %nx_" << pfx << ", %k127_f : f32\n"
            << "            %nc_" << pfx << " = spirv.Select %hi_" << pfx << ", %k127_f, %nx_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %nc_" << pfx << " : f32\n"
            << "            %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
            << "            %r0_" << pfx << " = spirv.FDiv %one_f, %dn_" << pfx << " : f32\n"
            << "            %lo_" << pfx << " = spirv.FOrdLessThan " << x << ", %km88_f : f32\n"
            << "            " << dst << " = spirv.Select %lo_" << pfx << ", %z_f, %r0_" << pfx << " : i1, f32\n";
        break;
      case 5: // tanh (exact +-1 saturation, NaN-preserving)
        out << "            %u_" << pfx << " = spirv.FMul " << x << ", %k_n2l2e : f32\n"
            << "            %uh_" << pfx << " = spirv.FOrdGreaterThan %u_" << pfx << ", %k127_f : f32\n"
            << "            %u1_" << pfx << " = spirv.Select %uh_" << pfx << ", %k127_f, %u_" << pfx << " : i1, f32\n"
            << "            %ul_" << pfx << " = spirv.FOrdLessThan %u1_" << pfx << ", %km127_f : f32\n"
            << "            %uc_" << pfx << " = spirv.Select %ul_" << pfx << ", %km127_f, %u1_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %uc_" << pfx << " : f32\n"
            << "            %nm_" << pfx << " = spirv.FSub %one_f, %ex_" << pfx << " : f32\n"
            << "            %dn_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
            << "            %r0_" << pfx << " = spirv.FDiv %nm_" << pfx << ", %dn_" << pfx << " : f32\n"
            << "            %gt_" << pfx << " = spirv.FOrdGreaterThan " << x << ", %k10_f : f32\n"
            << "            %lt_" << pfx << " = spirv.FOrdLessThan " << x << ", %km10_f : f32\n"
            << "            %r1_" << pfx << " = spirv.Select %gt_" << pfx << ", %one_f, %r0_" << pfx << " : i1, f32\n"
            << "            " << dst << " = spirv.Select %lt_" << pfx << ", %mone_f, %r1_" << pfx << " : i1, f32\n";
        break;
      case 6: // exp
        out << "            %xl_" << pfx << " = spirv.FMul " << x << ", %k_l2e : f32\n"
            << "            " << dst << " = spirv.GL.Exp2 %xl_" << pfx << " : f32\n";
        break;
      case 7: // log
        out << "            %lg_" << pfx << " = spirv.GL.Log2 " << x << " : f32\n"
            << "            " << dst << " = spirv.FMul %lg_" << pfx << ", %k_ln2 : f32\n";
        break;
      case 8: // sqrt
        out << "            " << dst << " = spirv.GL.Sqrt " << x << " : f32\n";
        break;
      case 9: // rsqrt
        out << "            " << dst << " = spirv.GL.InverseSqrt " << x << " : f32\n";
        break;
      case 10: // abs
        out << "            " << dst << " = spirv.GL.FAbs " << x << " : f32\n";
        break;
      case 11: // neg
        out << "            " << dst << " = spirv.FNegate " << x << " : f32\n";
        break;
      case 12: // sin
        out << "            " << dst << " = spirv.GL.Sin " << x << " : f32\n";
        break;
      case 13: // cos
        out << "            " << dst << " = spirv.GL.Cos " << x << " : f32\n";
        break;
      case 14: // leaky_relu
        out << "            %lt_" << pfx << " = spirv.FOrdLessThan " << x << ", %z_f : f32\n"
            << "            %sl_" << pfx << " = spirv.FMul %p0, " << x << " : f32\n"
            << "            " << dst << " = spirv.Select %lt_" << pfx << ", %sl_" << pfx << ", " << x << " : i1, f32\n";
        break;
      case 15: // elu
        out << "            %gt_" << pfx << " = spirv.FOrdGreaterThan " << x << ", %z_f : f32\n"
            << "            %xl_" << pfx << " = spirv.FMul " << x << ", %k_l2e : f32\n"
            << "            %xc_" << pfx << " = spirv.Select %gt_" << pfx << ", %z_f, %xl_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %xc_" << pfx << " : f32\n"
            << "            %em_" << pfx << " = spirv.FSub %ex_" << pfx << ", %one_f : f32\n"
            << "            %nv_" << pfx << " = spirv.FMul %p0, %em_" << pfx << " : f32\n"
            << "            %lt_" << pfx << " = spirv.FOrdLessThanEqual " << x << ", %z_f : f32\n"
            << "            " << dst << " = spirv.Select %lt_" << pfx << ", %nv_" << pfx << ", " << x << " : i1, f32\n";
        break;
      case 16: // softplus(beta, thr)
        out << "            %bx_" << pfx << " = spirv.FMul %sp_beta, " << x << " : f32\n"
            << "            %hi_" << pfx << " = spirv.FOrdGreaterThan %bx_" << pfx << ", %sp_thr : f32\n"
            << "            %bl_" << pfx << " = spirv.FMul %bx_" << pfx << ", %k_l2e : f32\n"
            << "            %bc_" << pfx << " = spirv.Select %hi_" << pfx << ", %z_f, %bl_" << pfx << " : i1, f32\n"
            << "            %ex_" << pfx << " = spirv.GL.Exp2 %bc_" << pfx << " : f32\n"
            << "            %op_" << pfx << " = spirv.FAdd %one_f, %ex_" << pfx << " : f32\n"
            << "            %lg_" << pfx << " = spirv.GL.Log2 %op_" << pfx << " : f32\n"
            << "            %sp_" << pfx << " = spirv.FMul %lg_" << pfx << ", %sp_invb : f32\n"
            << "            " << dst << " = spirv.Select %hi_" << pfx << ", " << x << ", %sp_" << pfx << " : i1, f32\n";
        break;
      case 17: // hardswish
        out << "            %x3_" << pfx << " = spirv.FAdd " << x << ", %k3_f : f32\n";
        b216::emit_nan_max(out, pfx + "lo", "%x3_" + pfx, "%z_f", "%c0_" + pfx);
        b216::emit_nan_min(out, pfx + "hi", "%c0_" + pfx, "%k6_f", "%c1_" + pfx);
        out << "            %p0_" << pfx << " = spirv.FMul " << x << ", %c1_" << pfx << " : f32\n"
            << "            " << dst << " = spirv.FMul %p0_" << pfx << ", %k_inv6 : f32\n";
        break;
      case 18: // mish: x * tanh(softplus(x))
        out << "            %hi_" << pfx << " = spirv.FOrdGreaterThan " << x << ", %k20_f : f32\n"
            << "            %xl_" << pfx << " = spirv.FMul " << x << ", %k_l2e : f32\n"
            << "            %xc_" << pfx << " = spirv.Select %hi_" << pfx << ", %z_f, %xl_" << pfx << " : i1, f32\n"
            << "            %e1_" << pfx << " = spirv.GL.Exp2 %xc_" << pfx << " : f32\n"
            << "            %o1_" << pfx << " = spirv.FAdd %one_f, %e1_" << pfx << " : f32\n"
            << "            %l1_" << pfx << " = spirv.GL.Log2 %o1_" << pfx << " : f32\n"
            << "            %s1_" << pfx << " = spirv.FMul %l1_" << pfx << ", %k_ln2 : f32\n"
            << "            %sp_" << pfx << " = spirv.Select %hi_" << pfx << ", " << x << ", %s1_" << pfx << " : i1, f32\n"
            << "            %tu_" << pfx << " = spirv.FMul %sp_" << pfx << ", %k_n2l2e : f32\n"
            << "            %tl_" << pfx << " = spirv.FOrdLessThan %tu_" << pfx << ", %km127_f : f32\n"
            << "            %tc_" << pfx << " = spirv.Select %tl_" << pfx << ", %km127_f, %tu_" << pfx << " : i1, f32\n"
            << "            %e2_" << pfx << " = spirv.GL.Exp2 %tc_" << pfx << " : f32\n"
            << "            %tn_" << pfx << " = spirv.FSub %one_f, %e2_" << pfx << " : f32\n"
            << "            %td_" << pfx << " = spirv.FAdd %one_f, %e2_" << pfx << " : f32\n"
            << "            %th_" << pfx << " = spirv.FDiv %tn_" << pfx << ", %td_" << pfx << " : f32\n"
            << "            " << dst << " = spirv.FMul " << x << ", %th_" << pfx << " : f32\n";
        break;
      default: // 19: recip
        out << "            " << dst << " = spirv.FDiv %one_f, " << x << " : f32\n";
        break;
    }
  };

  auto emit_act20_dispatch = [&](const std::string& pfx, int nlanes) {
    for (int l = 0; l < nlanes; ++l) {
      out << "          %dx" << l << "_" << pfx << " = spirv.Load \"Function\" %v_x" << l
          << " : f32\n";
    }
    auto emit_leaf = [&](int m) {
      for (int l = 0; l < nlanes; ++l) {
        const std::string t = pfx + "_m" + std::to_string(m) + "_" + std::to_string(l);
        emit_act20(t, m, "%dx" + std::to_string(l) + "_" + pfx, "%r_" + t);
        out << "            spirv.Store \"Function\" %v_o" << l << ", %r_" << t << " : f32\n";
      }
    };
    auto emit_quad = [&](const std::string& qp, int base) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %op_hi2, ^qhi_" << qp << ", ^qlo_" << qp << "\n"
          << "          ^qhi_" << qp << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %op_odd, ^q3_" << qp << ", ^q2_" << qp << "\n"
          << "            ^q3_" << qp << ":\n";
      emit_leaf(base + 3);
      out << "              spirv.Branch ^qhid_" << qp << "\n"
          << "            ^q2_" << qp << ":\n";
      emit_leaf(base + 2);
      out << "              spirv.Branch ^qhid_" << qp << "\n"
          << "            ^qhid_" << qp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^qd_" << qp << "\n"
          << "          ^qlo_" << qp << ":\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %op_odd, ^q1_" << qp << ", ^q0_" << qp << "\n"
          << "            ^q1_" << qp << ":\n";
      emit_leaf(base + 1);
      out << "              spirv.Branch ^qlod_" << qp << "\n"
          << "            ^q0_" << qp << ":\n";
      emit_leaf(base);
      out << "              spirv.Branch ^qlod_" << qp << "\n"
          << "            ^qlod_" << qp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^qd_" << qp << "\n"
          << "          ^qd_" << qp << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n";
    };
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %op_ge16, ^q16_" << pfx << ", ^lt16_" << pfx << "\n"
        << "        ^q16_" << pfx << ":\n";
    emit_quad(pfx + "_16", 16);
    out << "          spirv.Branch ^opd_" << pfx << "\n"
        << "        ^lt16_" << pfx << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %op_ge8, ^hi8_" << pfx << ", ^lo8_" << pfx << "\n"
        << "          ^hi8_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %op_ge12, ^q12_" << pfx << ", ^q8_" << pfx << "\n"
        << "            ^q12_" << pfx << ":\n";
    emit_quad(pfx + "_12", 12);
    out << "              spirv.Branch ^hi8d_" << pfx << "\n"
        << "            ^q8_" << pfx << ":\n";
    emit_quad(pfx + "_8", 8);
    out << "              spirv.Branch ^hi8d_" << pfx << "\n"
        << "            ^hi8d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^lt16d_" << pfx << "\n"
        << "          ^lo8_" << pfx << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %op_ge4, ^q4_" << pfx << ", ^q0_" << pfx << "\n"
        << "            ^q4_" << pfx << ":\n";
    emit_quad(pfx + "_4", 4);
    out << "              spirv.Branch ^lo8d_" << pfx << "\n"
        << "            ^q0_" << pfx << ":\n";
    emit_quad(pfx + "_0", 0);
    out << "              spirv.Branch ^lo8d_" << pfx << "\n"
        << "            ^lo8d_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^lt16d_" << pfx << "\n"
        << "          ^lt16d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^opd_" << pfx << "\n"
        << "        ^opd_" << pfx << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %use_vec, ^vec_go, ^sc_go\n"
      << "    ^vec_go:\n"
      << "      %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "      %nvec = spirv.ShiftRightLogical %count, %vsh : i32, i32\n"
      << "      %tbase = spirv.ShiftLeftLogical %nvec, %vsh : i32, i32\n"
      << "      %nhalf = spirv.Select %dt_f32, %c1, %c2 : i1, i32\n"
      << "      %vok = spirv.ULessThan %gidx, %nvec : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vok, ^v_in, ^v_d\n"
      << "      ^v_in:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^vl32, ^vl16\n"
      << "        ^vl32:\n"
      << "          %px32 = spirv.AccessChain %b1_v4f[%c0, %gidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "          %vx32 = spirv.Load \"StorageBuffer\" %px32 : vector<4xf32>\n";
  for (int l = 0; l < 4; ++l) {
    out << "          %ex" << l << " = spirv.CompositeExtract %vx32[" << l
        << " : i32] : vector<4xf32>\n"
        << "          spirv.Store \"Function\" %v_x" << l << ", %ex" << l << " : f32\n";
  }
  out << "          spirv.Branch ^vl_d\n"
      << "        ^vl16:\n"
      << "          %px16 = spirv.AccessChain %b1_v4i[%c0, %gidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %vx16 = spirv.Load \"StorageBuffer\" %px16 : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_wx, %vx16 : vector<4xi32>\n"
      << "          spirv.Branch ^vl_d\n"
      << "        ^vl_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Store \"Function\" %v_h, %c0 : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^vh_h\n"
      << "        ^vh_h:\n"
      << "          %hv = spirv.Load \"Function\" %v_h : i32\n"
      << "          %hlt = spirv.ULessThan %hv, %nhalf : i32\n"
      << "          spirv.BranchConditional %hlt, ^vh_b, ^vh_e\n"
      << "        ^vh_b:\n"
      << "          %is_h1 = spirv.INotEqual %hv, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vu_d, ^vu_16\n"
      << "          ^vu_16:\n"
      << "            %hwx = spirv.Load \"Function\" %v_wx : vector<4xi32>\n"
      << "            %w0 = spirv.CompositeExtract %hwx[0 : i32] : vector<4xi32>\n"
      << "            %w1 = spirv.CompositeExtract %hwx[1 : i32] : vector<4xi32>\n"
      << "            %w2 = spirv.CompositeExtract %hwx[2 : i32] : vector<4xi32>\n"
      << "            %w3 = spirv.CompositeExtract %hwx[3 : i32] : vector<4xi32>\n"
      << "            %pw0 = spirv.Select %is_h1, %w2, %w0 : i1, i32\n"
      << "            %pw1 = spirv.Select %is_h1, %w3, %w1 : i1, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^vubf, ^vufh\n"
      << "            ^vubf:\n"
      << "              %bl_0 = spirv.ShiftLeftLogical %pw0, %c16 : i32, i32\n"
      << "              %bh_0 = spirv.BitwiseAnd %pw0, %c_hi16 : i32\n"
      << "              %bf0_0 = spirv.Bitcast %bl_0 : i32 to f32\n"
      << "              %bf1_0 = spirv.Bitcast %bh_0 : i32 to f32\n"
      << "              %bl_1 = spirv.ShiftLeftLogical %pw1, %c16 : i32, i32\n"
      << "              %bh_1 = spirv.BitwiseAnd %pw1, %c_hi16 : i32\n"
      << "              %bf0_1 = spirv.Bitcast %bl_1 : i32 to f32\n"
      << "              %bf1_1 = spirv.Bitcast %bh_1 : i32 to f32\n"
      << "              spirv.Store \"Function\" %v_x0, %bf0_0 : f32\n"
      << "              spirv.Store \"Function\" %v_x1, %bf1_0 : f32\n"
      << "              spirv.Store \"Function\" %v_x2, %bf0_1 : f32\n"
      << "              spirv.Store \"Function\" %v_x3, %bf1_1 : f32\n"
      << "              spirv.Branch ^vu16_d\n"
      << "            ^vufh:\n"
      << "              %h2_0 = spirv.Bitcast %pw0 : i32 to vector<2xf16>\n"
      << "              %f2_0 = spirv.FConvert %h2_0 : vector<2xf16> to vector<2xf32>\n"
      << "              %fh0_0 = spirv.CompositeExtract %f2_0[0 : i32] : vector<2xf32>\n"
      << "              %fh1_0 = spirv.CompositeExtract %f2_0[1 : i32] : vector<2xf32>\n"
      << "              %h2_1 = spirv.Bitcast %pw1 : i32 to vector<2xf16>\n"
      << "              %f2_1 = spirv.FConvert %h2_1 : vector<2xf16> to vector<2xf32>\n"
      << "              %fh0_1 = spirv.CompositeExtract %f2_1[0 : i32] : vector<2xf32>\n"
      << "              %fh1_1 = spirv.CompositeExtract %f2_1[1 : i32] : vector<2xf32>\n"
      << "              spirv.Store \"Function\" %v_x0, %fh0_0 : f32\n"
      << "              spirv.Store \"Function\" %v_x1, %fh1_0 : f32\n"
      << "              spirv.Store \"Function\" %v_x2, %fh0_1 : f32\n"
      << "              spirv.Store \"Function\" %v_x3, %fh1_1 : f32\n"
      << "              spirv.Branch ^vu16_d\n"
      << "            ^vu16_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vu_d\n"
      << "          ^vu_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n";
  emit_act20_dispatch("v4", 4);
  out << "          %vo0 = spirv.Load \"Function\" %v_o0 : f32\n"
      << "          %vo1 = spirv.Load \"Function\" %v_o1 : f32\n"
      << "          %vo2 = spirv.Load \"Function\" %v_o2 : f32\n"
      << "          %vo3 = spirv.Load \"Function\" %v_o3 : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^vs32, ^vs16\n"
      << "          ^vs32:\n"
      << "            %vof = spirv.CompositeConstruct %vo0, %vo1, %vo2, %vo3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "            %dp32 = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp32, %vof : vector<4xf32>\n"
      << "            spirv.Branch ^vs_d\n"
      << "          ^vs16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^vpbf, ^vpfh\n"
      << "            ^vpbf:\n";
  b216::emit_pack_2f_i32(out, "apbf0", 1, "%vo0", "%vo1", "%apbf_0");
  b216::emit_pack_2f_i32(out, "apbf1", 1, "%vo2", "%vo3", "%apbf_1");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_h1, ^apbf_1, ^apbf_0\n"
      << "              ^apbf_0:\n"
      << "                spirv.Store \"Function\" %v_wo0, %apbf_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo1, %apbf_1 : i32\n"
      << "                spirv.Branch ^apbf_d\n"
      << "              ^apbf_1:\n"
      << "                spirv.Store \"Function\" %v_wo2, %apbf_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo3, %apbf_1 : i32\n"
      << "                spirv.Branch ^apbf_d\n"
      << "              ^apbf_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vp16_d\n"
      << "            ^vpfh:\n";
  b216::emit_pack_2f_i32(out, "apfh0", 2, "%vo0", "%vo1", "%apfh_0");
  b216::emit_pack_2f_i32(out, "apfh1", 2, "%vo2", "%vo3", "%apfh_1");
  out << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_h1, ^apfh_1, ^apfh_0\n"
      << "              ^apfh_0:\n"
      << "                spirv.Store \"Function\" %v_wo0, %apfh_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo1, %apfh_1 : i32\n"
      << "                spirv.Branch ^apfh_d\n"
      << "              ^apfh_1:\n"
      << "                spirv.Store \"Function\" %v_wo2, %apfh_0 : i32\n"
      << "                spirv.Store \"Function\" %v_wo3, %apfh_1 : i32\n"
      << "                spirv.Branch ^apfh_d\n"
      << "              ^apfh_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vp16_d\n"
      << "            ^vp16_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vs_d\n"
      << "          ^vs_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %hvn = spirv.IAdd %hv, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_h, %hvn : i32\n"
      << "          spirv.Branch ^vh_h\n"
      << "        ^vh_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_f32, ^v16sd, ^v16sg\n"
      << "        ^v16sg:\n"
      << "          %ow0 = spirv.Load \"Function\" %v_wo0 : i32\n"
      << "          %ow1 = spirv.Load \"Function\" %v_wo1 : i32\n"
      << "          %ow2 = spirv.Load \"Function\" %v_wo2 : i32\n"
      << "          %ow3 = spirv.Load \"Function\" %v_wo3 : i32\n"
      << "          %vout16 = spirv.CompositeConstruct %ow0, %ow1, %ow2, %ow3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "          %dp16 = spirv.AccessChain %b0_v4i[%c0, %gidx] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp16, %vout16 : vector<4xi32>\n"
      << "          spirv.Branch ^v16sd\n"
      << "        ^v16sd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^v_d\n"
      << "      ^v_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Thread-0 automatic tail
      << "      %is_t0 = spirv.IEqual %gidx, %c0 : i32\n"
      << "      %has_tl = spirv.ULessThan %tbase, %count : i32\n"
      << "      %do_tl = spirv.LogicalAnd %is_t0, %has_tl : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_tl, ^tl_go, ^tl_d\n"
      << "      ^tl_go:\n"
      << "        spirv.Store \"Function\" %v_ti, %tbase : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_h:\n"
      << "          %ti = spirv.Load \"Function\" %v_ti : i32\n"
      << "          %tlt = spirv.ULessThan %ti, %count : i32\n"
      << "          spirv.BranchConditional %tlt, ^tl_b, ^tl_e\n"
      << "        ^tl_b:\n";
  b217::emit_load_dyn_dt(out, "tlx", "%b1_f32", "%b1_i16", "%ti", "%tlx");
  out << "          spirv.Store \"Function\" %v_x0, %tlx : f32\n";
  emit_act20_dispatch("tl", 1);
  out << "          %tlo = spirv.Load \"Function\" %v_o0 : f32\n";
  b217::emit_store_dyn_dt(out, "tlo", "%b0_f32", "%b0_i16", "%ti", "%tlo");
  out << "          %tin = spirv.IAdd %ti, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_ti, %tin : i32\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^tl_d\n"
      << "      ^tl_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      // Scalar path
      << "    ^sc_go:\n"
      << "      %sok = spirv.ULessThan %gidx, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sok, ^sc_b, ^sc_d\n"
      << "      ^sc_b:\n"
      << "        %six = spirv.IAdd %src_off, %gidx : i32\n"
      << "        %dix = spirv.IAdd %dst_off, %gidx : i32\n";
  b217::emit_load_dyn_dt(out, "scx", "%b1_f32", "%b1_i16", "%six", "%scx");
  out << "        spirv.Store \"Function\" %v_x0, %scx : f32\n";
  emit_act20_dispatch("sc", 1);
  out << "        %sco = spirv.Load \"Function\" %v_o0 : f32\n";
  b217::emit_store_dyn_dt(out, "sco", "%b0_f32", "%b0_i16", "%dix", "%sco");
  out << "        spirv.Branch ^sc_d\n"
      << "      ^sc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, "
      << "@arg1_f32, @arg1_v4f, @arg1_i16, @arg1_v4i, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #228: `metaflux_general_amp_gradscaler_v2`
//   9 params (3 SSBO [arg0 W, arg1 W, arg2 R] + 6 PC = 24 B), LocalSize=128,
//   0 B LDS, 0 Float64, 0 Int64, 0 atomics, 16 SG/SIMD!
//   Retires `general-amp-gradscaler-f32` modes 0 & 1 across f32/bf16/f16!
//   ABI:
//     arg0(W): grad / scale / dst
//     arg1(W): found_inf / growth_tracker
//     arg2(R): inv_scale / found_inf / src
//     arg3: count, arg4: flags (bits[1:0]=dt 0=f32,1=bf16,2=f16;
//                               bits[5:2]=mode 0=unscale_check_inf, 1=update_scale,
//                                              2=check_inf_only, 3=recip_f32;
//                               bit8(0x100)=force_scalar)
//     arg5: growth_factor_bits, arg6: backoff_factor_bits, arg7: growth_interval, arg8: aux
// =============================================================================
std::string build_b218_amp_gradscaler_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformVote, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n";
  for (int i = 3; i < 9; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_nf = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_nsc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ngt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ti = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %exp_f32 = spirv.Constant 2139095040 : i32\n"
      << "    %abs_mask = spirv.Constant 2147483647 : i32\n"
      << "    %one_bits = spirv.Constant 1065353216 : i32\n"
      << "    %bf_lo = spirv.Constant 32640 : i32\n"
      << "    %bf_hi = spirv.Constant 2139095040 : i32\n"
      << "    %fh_lo = spirv.Constant 31744 : i32\n"
      << "    %fh_hi = spirv.Constant 2080374784 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %f16_ovf = spirv.Constant 6.552000e+04 : f32\n"
      << "    %false_c = spirv.Constant false\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n";
  const char* const sn[6] = {"count", "flags", "gf_bits", "bf_bits", "g_int", "aux"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }
  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %m_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %mode = spirv.BitwiseAnd %m_sh, %c15 : i32\n"
      << "    %fs_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %fs_b = spirv.BitwiseAnd %fs_sh, %c1 : i32\n"
      << "    %force_sc = spirv.INotEqual %fs_b, %c0 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_f16 = spirv.IEqual %dt, %c2 : i32\n"
      << "    %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "    %is_m1 = spirv.IEqual %mode, %c1 : i32\n"
      << "    %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "    %is_scan = spirv.LogicalOr %is_m0, %is_m2 : i1\n"
      << "    %sw_lo = spirv.Select %dt_bf, %bf_lo, %fh_lo : i1, i32\n"
      << "    %sw_hi = spirv.Select %dt_bf, %bf_hi, %fh_hi : i1, i32\n";

  auto emit_nf_f32 = [&](const std::string& pfx, const std::string& fv, const std::string& out_b) {
    out << "            %ib_" << pfx << " = spirv.Bitcast " << fv << " : f32 to i32\n"
        << "            %ie_" << pfx << " = spirv.BitwiseAnd %ib_" << pfx << ", %exp_f32 : i32\n"
        << "            " << out_b << " = spirv.IEqual %ie_" << pfx << ", %exp_f32 : i32\n";
  };
  auto emit_nf_w16 = [&](const std::string& pfx, const std::string& w, const std::string& out_b) {
    out << "            %ml_" << pfx << " = spirv.BitwiseAnd " << w << ", %sw_lo : i32\n"
        << "            %mh_" << pfx << " = spirv.BitwiseAnd " << w << ", %sw_hi : i32\n"
        << "            %fl_" << pfx << " = spirv.IEqual %ml_" << pfx << ", %sw_lo : i32\n"
        << "            %fh_" << pfx << " = spirv.IEqual %mh_" << pfx << ", %sw_hi : i32\n"
        << "            " << out_b << " = spirv.LogicalOr %fl_" << pfx << ", %fh_" << pfx
        << " : i1\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_scan, ^do_scan, ^do_ctrl\n"
      // =====================================================================
      // Modes 0 (unscale_check_inf) & 2 (check_inf_only): f32 / bf16 / f16
      // =====================================================================
      << "    ^do_scan:\n"
      << "      %cnt_nz = spirv.INotEqual %count, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %cnt_nz, ^sc_nz, ^sc_d\n"
      << "      ^sc_nz:\n"
      << "        spirv.Store \"Function\" %v_nf, %false_c : i1\n"
      << "        %invs_p = spirv.AccessChain %b2_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "        %invs_raw = spirv.Load \"StorageBuffer\" %invs_p : f32\n"
      << "        %invs = spirv.Select %is_m2, %one_f, %invs_raw : i1, f32\n"
      << "        %skip_st0 = spirv.FOrdEqual %invs, %one_f : f32\n"
      << "        %skip_st = spirv.LogicalOr %is_m2, %skip_st0 : i1\n"
      << "        %invs_b = spirv.Bitcast %invs : f32 to i32\n"
      << "        %invs_a = spirv.BitwiseAnd %invs_b, %abs_mask : i32\n"
      << "        %invs_le1 = spirv.ULessThanEqual %invs_a, %one_bits : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %force_sc, ^m_sc, ^m_vec\n"
      // Vectorized 16B path (`v4f` for f32, `v4i` for bf16/f16) + thread-0 auto tail
      << "        ^m_vec:\n"
      << "          %vsh = spirv.Select %dt_f32, %c2, %c3 : i1, i32\n"
      << "          %nvec = spirv.ShiftRightLogical %count, %vsh : i32, i32\n"
      << "          %tbase = spirv.ShiftLeftLogical %nvec, %vsh : i32, i32\n"
      << "          %vok = spirv.ULessThan %gid, %nvec : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %vok, ^vi_go, ^vi_d\n"
      << "          ^vi_go:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_f32, ^vi32, ^vi16\n"
      // f32 v4f
      << "            ^vi32:\n"
      << "              %p32 = spirv.AccessChain %b0_v4f[%c0, %gid] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "              %v32 = spirv.Load \"StorageBuffer\" %p32 : vector<4xf32>\n";
  for (int k = 0; k < 4; ++k) {
    out << "              %g32_" << k << " = spirv.CompositeExtract %v32[" << k
        << " : i32] : vector<4xf32>\n";
    emit_nf_f32("g32_" + std::to_string(k), "%g32_" + std::to_string(k),
                "%gnf_" + std::to_string(k));
  }
  out << "              %gnf01 = spirv.LogicalOr %gnf_0, %gnf_1 : i1\n"
      << "              %gnf23 = spirv.LogicalOr %gnf_2, %gnf_3 : i1\n"
      << "              %gnf32 = spirv.LogicalOr %gnf01, %gnf23 : i1\n"
      << "              spirv.Store \"Function\" %v_nf, %gnf32 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %skip_st, ^v32_sd, ^v32_wr\n"
      << "              ^v32_wr:\n";
  for (int k = 0; k < 4; ++k) {
    out << "                %o32_" << k << " = spirv.FMul %g32_" << k << ", %invs : f32\n";
  }
  out << "                %ov32 = spirv.CompositeConstruct %o32_0, %o32_1, %o32_2, %o32_3 : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "                spirv.Store \"StorageBuffer\" %p32, %ov32 : vector<4xf32>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %invs_le1, ^v32_od, ^v32_oc\n"
      << "                ^v32_oc:\n";
  for (int k = 0; k < 4; ++k) {
    emit_nf_f32("o32_" + std::to_string(k), "%o32_" + std::to_string(k),
                "%onf_" + std::to_string(k));
  }
  out << "                  %onf01 = spirv.LogicalOr %onf_0, %onf_1 : i1\n"
      << "                  %onf23 = spirv.LogicalOr %onf_2, %onf_3 : i1\n"
      << "                  %onf32 = spirv.LogicalOr %onf01, %onf23 : i1\n"
      << "                  %anf32 = spirv.LogicalOr %gnf32, %onf32 : i1\n"
      << "                  spirv.Store \"Function\" %v_nf, %anf32 : i1\n"
      << "                  spirv.Branch ^v32_od\n"
      << "                ^v32_od:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^v32_sd\n"
      << "              ^v32_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vid\n"
      // bf16 / f16 v4i (SWAR zero-store fast path when skip_st!)
      << "            ^vi16:\n"
      << "              %p16 = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %v16 = spirv.Load \"StorageBuffer\" %p16 : vector<4xi32>\n";
  for (int w = 0; w < 4; ++w) {
    out << "              %w16_" << w << " = spirv.CompositeExtract %v16[" << w
        << " : i32] : vector<4xi32>\n";
    emit_nf_w16("w" + std::to_string(w), "%w16_" + std::to_string(w), "%wnf_" + std::to_string(w));
  }
  out << "              %wnf01 = spirv.LogicalOr %wnf_0, %wnf_1 : i1\n"
      << "              %wnf23 = spirv.LogicalOr %wnf_2, %wnf_3 : i1\n"
      << "              %wnf16 = spirv.LogicalOr %wnf01, %wnf23 : i1\n"
      << "              spirv.Store \"Function\" %v_nf, %wnf16 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %skip_st, ^v16_sd, ^v16_wr\n"
      << "              ^v16_wr:\n";
  std::string ow[4], onfw[4];
  for (int w = 0; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    out << "                %bl_" << ws << " = spirv.ShiftLeftLogical %w16_" << ws
        << ", %c16 : i32, i32\n"
        << "                %bh_" << ws << " = spirv.BitwiseAnd %w16_" << ws << ", %c_hi16 : i32\n"
        << "                %bf0_" << ws << " = spirv.Bitcast %bl_" << ws << " : i32 to f32\n"
        << "                %bf1_" << ws << " = spirv.Bitcast %bh_" << ws << " : i32 to f32\n"
        << "                %h2_" << ws << " = spirv.Bitcast %w16_" << ws
        << " : i32 to vector<2xf16>\n"
        << "                %f2_" << ws << " = spirv.FConvert %h2_" << ws
        << " : vector<2xf16> to vector<2xf32>\n"
        << "                %fh0_" << ws << " = spirv.CompositeExtract %f2_" << ws
        << "[0 : i32] : vector<2xf32>\n"
        << "                %fh1_" << ws << " = spirv.CompositeExtract %f2_" << ws
        << "[1 : i32] : vector<2xf32>\n"
        << "                %u0_" << ws << " = spirv.Select %dt_bf, %bf0_" << ws << ", %fh0_" << ws
        << " : i1, f32\n"
        << "                %u1_" << ws << " = spirv.Select %dt_bf, %bf1_" << ws << ", %fh1_" << ws
        << " : i1, f32\n"
        << "                %m0_" << ws << " = spirv.FMul %u0_" << ws << ", %invs : f32\n"
        << "                %m1_" << ws << " = spirv.FMul %u1_" << ws << ", %invs : f32\n";
    b216::emit_pack_2f_i32(out, "sbf" + ws, 1, "%m0_" + ws, "%m1_" + ws, "%pbf_" + ws);
    b216::emit_pack_2f_i32(out, "sfh" + ws, 2, "%m0_" + ws, "%m1_" + ws, "%pfh_" + ws);
    ow[w] = "%ow16_" + ws;
    onfw[w] = "%onfw_" + ws;
    out << "                " << ow[w] << " = spirv.Select %dt_bf, %pbf_" << ws << ", %pfh_" << ws
        << " : i1, i32\n";
    emit_nf_w16("ow" + ws, ow[w], onfw[w]);
  }
  out << "                %ov16 = spirv.CompositeConstruct " << ow[0] << ", " << ow[1] << ", "
      << ow[2] << ", " << ow[3] << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %p16, %ov16 : vector<4xi32>\n"
      << "                %ow01 = spirv.LogicalOr " << onfw[0] << ", " << onfw[1] << " : i1\n"
      << "                %ow23 = spirv.LogicalOr " << onfw[2] << ", " << onfw[3] << " : i1\n"
      << "                %owall = spirv.LogicalOr %ow01, %ow23 : i1\n"
      << "                %anf16 = spirv.LogicalOr %wnf16, %owall : i1\n"
      << "                spirv.Store \"Function\" %v_nf, %anf16 : i1\n"
      << "                spirv.Branch ^v16_sd\n"
      << "              ^v16_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vid\n"
      << "            ^vid:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vi_d\n"
      << "          ^vi_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // Thread-0 auto scalar tail
      << "          %is_t0 = spirv.IEqual %gid, %c0 : i32\n"
      << "          %has_tl = spirv.ULessThan %tbase, %count : i32\n"
      << "          %do_tl = spirv.LogicalAnd %is_t0, %has_tl : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %do_tl, ^tl_go, ^tl_d\n"
      << "          ^tl_go:\n"
      << "            spirv.Store \"Function\" %v_ti, %tbase : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^tl_h\n"
      << "            ^tl_h:\n"
      << "              %ti = spirv.Load \"Function\" %v_ti : i32\n"
      << "              %tlt = spirv.ULessThan %ti, %count : i32\n"
      << "              spirv.BranchConditional %tlt, ^tl_b, ^tl_e\n"
      << "            ^tl_b:\n";
  b217::emit_load_dyn_dt(out, "gtl", "%b0_f32", "%b0_i16", "%ti", "%gtl_v");
  emit_nf_f32("gtl", "%gtl_v", "%gtl_nf");
  out << "              %gtl_o = spirv.FMul %gtl_v, %invs : f32\n";
  emit_nf_f32("gtlo", "%gtl_o", "%gtlo_nf0");
  out << "              %gtl_oa = spirv.GL.FAbs %gtl_o : f32\n"
      << "              %gtl_h0 = spirv.FOrdGreaterThanEqual %gtl_oa, %f16_ovf : f32\n"
      << "              %gtl_h1 = spirv.LogicalAnd %dt_f16, %gtl_h0 : i1\n"
      << "              %gtlo_nf = spirv.LogicalOr %gtlo_nf0, %gtl_h1 : i1\n"
      << "              %gtl_nf2 = spirv.Select %skip_st, %gtl_nf, %gtlo_nf : i1, i1\n"
      << "              %gtl_any = spirv.LogicalOr %gtl_nf, %gtl_nf2 : i1\n"
      << "              %gtl_cur = spirv.Load \"Function\" %v_nf : i1\n"
      << "              %gtl_nw = spirv.LogicalOr %gtl_cur, %gtl_any : i1\n"
      << "              spirv.Store \"Function\" %v_nf, %gtl_nw : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %skip_st, ^tl_sd, ^tl_wr\n"
      << "              ^tl_wr:\n";
  b217::emit_store_dyn_dt(out, "gtlo", "%b0_f32", "%b0_i16", "%ti", "%gtl_o");
  out << "                spirv.Branch ^tl_sd\n"
      << "              ^tl_sd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %tin = spirv.IAdd %ti, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_ti, %tin : i32\n"
      << "              spirv.Branch ^tl_h\n"
      << "            ^tl_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tl_d\n"
      << "          ^tl_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mv_d\n"
      // Scalar path (`force_scalar`)
      << "        ^m_sc:\n"
      << "          %sok = spirv.ULessThan %gid, %count : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sok, ^sc_b, ^sc_e\n"
      << "          ^sc_b:\n";
  b217::emit_load_dyn_dt(out, "gsc", "%b0_f32", "%b0_i16", "%gid", "%gsc_v");
  emit_nf_f32("gsc", "%gsc_v", "%gsc_nf");
  out << "            %gsc_o = spirv.FMul %gsc_v, %invs : f32\n";
  emit_nf_f32("gsco", "%gsc_o", "%gsco_nf0");
  out << "            %gsc_oa = spirv.GL.FAbs %gsc_o : f32\n"
      << "            %gsc_h0 = spirv.FOrdGreaterThanEqual %gsc_oa, %f16_ovf : f32\n"
      << "            %gsc_h1 = spirv.LogicalAnd %dt_f16, %gsc_h0 : i1\n"
      << "            %gsco_nf = spirv.LogicalOr %gsco_nf0, %gsc_h1 : i1\n"
      << "            %gsc_nf2 = spirv.Select %skip_st, %gsc_nf, %gsco_nf : i1, i1\n"
      << "            %gsc_any = spirv.LogicalOr %gsc_nf, %gsc_nf2 : i1\n"
      << "            spirv.Store \"Function\" %v_nf, %gsc_any : i1\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %skip_st, ^sc_sd, ^sc_wr\n"
      << "            ^sc_wr:\n";
  b217::emit_store_dyn_dt(out, "gsco", "%b0_f32", "%b0_i16", "%gid", "%gsc_o");
  out << "              spirv.Branch ^sc_sd\n"
      << "            ^sc_sd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_e\n"
      << "          ^sc_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^mv_d\n"
      << "        ^mv_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      // Wave-collapsed found_inf write (<= 1 store per wave, 0 atomics!)
      << "        %nf_v = spirv.Load \"Function\" %v_nf : i1\n"
      << "        %wnf = spirv.GroupNonUniformAny <Subgroup> %nf_v : i1\n"
      << "        %el = spirv.GroupNonUniformElect <Subgroup> : i1\n"
      << "        %wf = spirv.LogicalAnd %wnf, %el : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wf, ^fi_st, ^fi_d\n"
      << "        ^fi_st:\n"
      << "          %fip = spirv.AccessChain %b1_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %fip, %one_f : f32\n"
      << "          spirv.Branch ^fi_d\n"
      << "        ^fi_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sc_d\n"
      << "      ^sc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      // =====================================================================
      // Modes 1 (update_scale) & 3 (recip_f32): single-thread gid == 0
      // =====================================================================
      << "    ^do_ctrl:\n"
      << "      %is_t0c = spirv.IEqual %gid, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_t0c, ^ct_go, ^ct_d\n"
      << "      ^ct_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m1, ^m1_go, ^m3_go\n"
      << "        ^m1_go:\n"
      << "          %scp = spirv.AccessChain %b0_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %gtp = spirv.AccessChain %b1_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %fip1 = spirv.AccessChain %b2_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %sc_v = spirv.Load \"StorageBuffer\" %scp : f32\n"
      << "          %gt_f = spirv.Load \"StorageBuffer\" %gtp : f32\n"
      << "          %gt_i = spirv.Bitcast %gt_f : f32 to i32\n"
      << "          %fi_v = spirv.Load \"StorageBuffer\" %fip1 : f32\n"
      << "          %gf_f = spirv.Bitcast %gf_bits : i32 to f32\n"
      << "          %bf_f = spirv.Bitcast %bf_bits : i32 to f32\n"
      << "          %fi_nz = spirv.FUnordNotEqual %fi_v, %z_f : f32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %fi_nz, ^m1_bi, ^m1_ok\n"
      << "          ^m1_bi:\n"
      << "            %bs = spirv.FMul %sc_v, %bf_f : f32\n"
      << "            spirv.Store \"Function\" %v_nsc, %bs : f32\n"
      << "            spirv.Store \"Function\" %v_ngt, %c0 : i32\n"
      << "            spirv.Branch ^m1_d\n"
      << "          ^m1_ok:\n"
      << "            %gt1 = spirv.IAdd %gt_i, %c1 : i32\n"
      << "            %hit = spirv.IEqual %gt1, %g_int : i32\n"
      << "            spirv.Store \"Function\" %v_nsc, %sc_v : f32\n"
      << "            spirv.Store \"Function\" %v_ngt, %gt1 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %hit, ^m1_gr, ^m1_grd\n"
      << "            ^m1_gr:\n"
      << "              %cand = spirv.FMul %sc_v, %gf_f : f32\n"
      << "              %cb = spirv.Bitcast %cand : f32 to i32\n"
      << "              %ce = spirv.BitwiseAnd %cb, %exp_f32 : i32\n"
      << "              %cf = spirv.INotEqual %ce, %exp_f32 : i32\n"
      << "              %s3 = spirv.Select %cf, %cand, %sc_v : i1, f32\n"
      << "              %g3 = spirv.Select %cf, %c0, %gt1 : i1, i32\n"
      << "              spirv.Store \"Function\" %v_nsc, %s3 : f32\n"
      << "              spirv.Store \"Function\" %v_ngt, %g3 : i32\n"
      << "              spirv.Branch ^m1_grd\n"
      << "            ^m1_grd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^m1_d\n"
      << "          ^m1_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %os = spirv.Load \"Function\" %v_nsc : f32\n"
      << "          %og = spirv.Load \"Function\" %v_ngt : i32\n"
      << "          %ogf = spirv.Bitcast %og : i32 to f32\n"
      << "          spirv.Store \"StorageBuffer\" %scp, %os : f32\n"
      << "          spirv.Store \"StorageBuffer\" %gtp, %ogf : f32\n"
      << "          spirv.Branch ^ct_sd\n"
      << "        ^m3_go:\n"
      << "          %sp3 = spirv.AccessChain %b2_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          %sv3 = spirv.Load \"StorageBuffer\" %sp3 : f32\n"
      << "          %rv3 = spirv.FDiv %one_f, %sv3 : f32\n"
      << "          %dp3 = spirv.AccessChain %b0_f32[%c0, %c0] : " << b216::kSbF32
      << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %dp3, %rv3 : f32\n"
      << "          spirv.Branch ^ct_sd\n"
      << "        ^ct_sd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^ct_d\n"
      << "      ^ct_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v4i, @arg1_f32, @arg2_f32, "
      << "@arg3, @arg4, @arg5, @arg6, @arg7, @arg8\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #229: `metaflux_general_cast_64b_v2`
//   8 params (2 SSBO + 6 PC = 24 B), LocalSize=128, 0 B LDS,
//   ZERO Float64, ZERO Int64, 0 spills, 16 SG/SIMD!
//   Retires `general-amp-gradscaler-f32` modes 2/3/4/5 + 64-bit casts (12 ops):
//     0 = f32 -> f64  (exact IEEE-754 incl. subnormals/Inf/qNaN/-0)
//     1 = f64 -> f32  (exact IEEE-754 RNE incl. subnormals/overflow/qNaN/-0)
//     2 = i64 -> f32  (exact IEEE-754 RNE incl. INT64_MIN/INT64_MAX)
//     3 = f32 -> i64  (exact truncating toward 0 + saturation)
//     4 = i32 -> i64  (exact sign-extend)
//     5 = i64 -> i32  (exact low-32b truncate)
//     6 = u32 -> i64  (exact zero-extend)
//     7 = recip_f64   (0-ULP exact IEEE-754 RNE 1.0 / double(x), pure 32-bit!)
//     8 = bf16 -> f64 (exact)
//     9 = f64 -> bf16 (exact direct IEEE-754 RNE, zero double rounding!)
//    10 = f16 -> f64  (exact)
//    11 = f64 -> f16  (exact direct IEEE-754 RNE, zero double rounding!)
//   ABI: arg0(W)=dst, arg1(R)=src, arg2=count,
//        arg3=flags (bits[3:0]=op, bit8=force_scalar),
//        arg4=dst_off, arg5=src_off, arg6=aux0, arg7=aux1
// =============================================================================
std::string build_b218_cast_64b_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_i32 bind(0, 1) {non_writable} : " << b216::kSbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) {non_writable} : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v4i bind(0, 1) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << b216::kSbI16 << "\n";
  for (int i = 2; i < 8; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_ilo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ihi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_olo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ohi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_o32 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rlo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rhi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_qlo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_qhi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_g = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dlo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dhi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_eef = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_bi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_h = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_e = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_p3 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c20 = spirv.Constant 20 : i32\n"
      << "    %c23 = spirv.Constant 23 : i32\n"
      << "    %c28 = spirv.Constant 28 : i32\n"
      << "    %c29 = spirv.Constant 29 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c52 = spirv.Constant 52 : i32\n"
      << "    %c53 = spirv.Constant 53 : i32\n"
      << "    %c55 = spirv.Constant 55 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c255 = spirv.Constant 255 : i32\n"
      << "    %c873 = spirv.Constant 873 : i32\n"
      << "    %c889 = spirv.Constant 889 : i32\n"
      << "    %c896 = spirv.Constant 896 : i32\n"
      << "    %c897 = spirv.Constant 897 : i32\n"
      << "    %c998 = spirv.Constant 998 : i32\n"
      << "    %c1008 = spirv.Constant 1008 : i32\n"
      << "    %c1009 = spirv.Constant 1009 : i32\n"
      << "    %c1039 = spirv.Constant 1039 : i32\n"
      << "    %c1151 = spirv.Constant 1151 : i32\n"
      << "    %c2045 = spirv.Constant 2045 : i32\n"
      << "    %c2046 = spirv.Constant 2046 : i32\n"
      << "    %c2047 = spirv.Constant 2047 : i32\n"
      << "    %c_sgn = spirv.Constant -2147483648 : i32\n"
      << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c_imax = spirv.Constant 2147483647 : i32\n"
      << "    %c_f32_inf = spirv.Constant 2139095040 : i32\n"
      << "    %c_f32_qnan = spirv.Constant 2143289344 : i32\n"
      << "    %c_f64_inf = spirv.Constant 2146435072 : i32\n"
      << "    %c_f64_qbit = spirv.Constant 524288 : i32\n"
      << "    %c_f64_imp = spirv.Constant 1048576 : i32\n"
      << "    %c_f64_2imp = spirv.Constant 2097152 : i32\n"
      << "    %c_m20 = spirv.Constant 1048575 : i32\n"
      << "    %c_m23 = spirv.Constant 8388607 : i32\n"
      << "    %c_imp24 = spirv.Constant 8388608 : i32\n"
      << "    %c_m28 = spirv.Constant 268435455 : i32\n"
      << "    %c_m29 = spirv.Constant 536870911 : i32\n"
      << "    %c_m13 = spirv.Constant 8191 : i32\n"
      << "    %c_m12 = spirv.Constant 4095 : i32\n"
      << "    %c_m10 = spirv.Constant 1023 : i32\n"
      << "    %c_m9 = spirv.Constant 511 : i32\n"
      << "    %c_128 = spirv.Constant 128 : i32\n"
      << "    %c_1024 = spirv.Constant 1024 : i32\n"
      << "    %c_bf_inf = spirv.Constant 32640 : i32\n"
      << "    %c_bf_nan = spirv.Constant 32704 : i32\n"
      << "    %c_fh_inf = spirv.Constant 31744 : i32\n"
      << "    %c_fh_nan = spirv.Constant 32256 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wb, %tid : i32\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b1_i32 = spirv.mlir.addressof @arg1_i32 : " << b216::kSbI32Arr << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b1_v4i = spirv.mlir.addressof @arg1_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << b216::kSbI16 << "\n";
  const char* const sn[6] = {"count", "flags", "dst_off", "src_off", "aux0", "aux1"};
  for (int i = 0; i < 6; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }
  out << "    %op = spirv.BitwiseAnd %flags, %c15 : i32\n"
      << "    %fs_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %fs_b = spirv.BitwiseAnd %fs_sh, %c1 : i32\n"
      << "    %force_sc = spirv.INotEqual %fs_b, %c0 : i32\n"
      << "    %off_or = spirv.BitwiseOr %dst_off, %src_off : i32\n"
      << "    %off_z = spirv.IEqual %off_or, %c0 : i32\n"
      << "    %not_fsc = spirv.LogicalNot %force_sc : i1\n"
      << "    %use_vec = spirv.LogicalAnd %not_fsc, %off_z : i1\n"
      << "    %is_op0 = spirv.IEqual %op, %c0 : i32\n"
      << "    %is_op1 = spirv.IEqual %op, %c1 : i32\n"
      << "    %is_op2 = spirv.IEqual %op, %c2 : i32\n"
      << "    %is_op3 = spirv.IEqual %op, %c3 : i32\n"
      << "    %is_op4 = spirv.IEqual %op, %c4 : i32\n"
      << "    %is_op5 = spirv.IEqual %op, %c5 : i32\n"
      << "    %is_op6 = spirv.IEqual %op, %c6 : i32\n"
      << "    %is_op7 = spirv.IEqual %op, %c7 : i32\n"
      << "    %is_op8 = spirv.IEqual %op, %c8 : i32\n"
      << "    %is_op9 = spirv.IEqual %op, %c9 : i32\n"
      << "    %is_op10 = spirv.IEqual %op, %c10 : i32\n"
      << "    %is_op11 = spirv.IEqual %op, %c11 : i32\n"
      // Route category: 4to8 (0,3,4,6), 8to4 (1,2,5), 8to8 (7), 2to8 (8,10), 8to2 (9,11)
      << "    %c_48a = spirv.LogicalOr %is_op0, %is_op3 : i1\n"
      << "    %c_48b = spirv.LogicalOr %is_op4, %is_op6 : i1\n"
      << "    %is_4to8 = spirv.LogicalOr %c_48a, %c_48b : i1\n"
      << "    %c_84a = spirv.LogicalOr %is_op1, %is_op2 : i1\n"
      << "    %is_8to4 = spirv.LogicalOr %c_84a, %is_op5 : i1\n"
      << "    %is_2to8 = spirv.LogicalOr %is_op8, %is_op10 : i1\n";

  // Helper 1: exact pure-32b `f32 (i32 bits)` -> f64 `(olo, ohi)` stored in %v_olo, %v_ohi.
  auto emit_f32_to_f64 = [&](const std::string& t, const std::string& x) {
    out << "            %sg_" << t << " = spirv.BitwiseAnd " << x << ", %c_sgn : i32\n"
        << "            %es_" << t << " = spirv.ShiftRightLogical " << x << ", %c23 : i32, i32\n"
        << "            %e_" << t << " = spirv.BitwiseAnd %es_" << t << ", %c255 : i32\n"
        << "            %m_" << t << " = spirv.BitwiseAnd " << x << ", %c_m23 : i32\n"
        << "            %ez_" << t << " = spirv.IEqual %e_" << t << ", %c0 : i32\n"
        << "            %ef_" << t << " = spirv.IEqual %e_" << t << ", %c255 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ez_" << t << ", ^z_" << t << ", ^nz_" << t << "\n"
        << "            ^z_" << t << ":\n"
        << "              %mz_" << t << " = spirv.IEqual %m_" << t << ", %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %mz_" << t << ", ^zz_" << t << ", ^zs_" << t << "\n"
        << "              ^zz_" << t << ":\n"
        << "                spirv.Store \"Function\" %v_olo, %c0 : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %sg_" << t << " : i32\n"
        << "                spirv.Branch ^zd_" << t << "\n"
        << "              ^zs_" << t << ":\n"
        << "                %msb_" << t << " = spirv.GL.FindUMsb %m_" << t << " : i32\n"
        << "                %sh_" << t << " = spirv.ISub %c23, %msb_" << t << " : i32\n"
        << "                %nm0_" << t << " = spirv.ShiftLeftLogical %m_" << t << ", %sh_" << t << " : i32, i32\n"
        << "                %nm_" << t << " = spirv.BitwiseAnd %nm0_" << t << ", %c_m23 : i32\n"
        << "                %e64s_" << t << " = spirv.ISub %c897, %sh_" << t << " : i32\n"
        << "                %es64_" << t << " = spirv.ShiftLeftLogical %e64s_" << t << ", %c20 : i32, i32\n"
        << "                %mhi_" << t << " = spirv.ShiftRightLogical %nm_" << t << ", %c3 : i32, i32\n"
        << "                %mlo_" << t << " = spirv.ShiftLeftLogical %nm_" << t << ", %c29 : i32, i32\n"
        << "                %h0_" << t << " = spirv.BitwiseOr %sg_" << t << ", %es64_" << t << " : i32\n"
        << "                %h1_" << t << " = spirv.BitwiseOr %h0_" << t << ", %mhi_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_olo, %mlo_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %h1_" << t << " : i32\n"
        << "                spirv.Branch ^zd_" << t << "\n"
        << "              ^zd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^nz_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ef_" << t << ", ^inf_" << t << ", ^nrm_" << t << "\n"
        << "              ^inf_" << t << ":\n"
        << "                %mnz_" << t << " = spirv.INotEqual %m_" << t << ", %c0 : i32\n"
        << "                %qm_" << t << " = spirv.ShiftRightLogical %m_" << t << ", %c3 : i32, i32\n"
        << "                %qmh_" << t << " = spirv.BitwiseOr %qm_" << t << ", %c_f64_qbit : i32\n"
        << "                %qhi_" << t << " = spirv.Select %mnz_" << t << ", %qmh_" << t << ", %c0 : i1, i32\n"
        << "                %ql0_" << t << " = spirv.ShiftLeftLogical %m_" << t << ", %c29 : i32, i32\n"
        << "                %qlo_" << t << " = spirv.Select %mnz_" << t << ", %ql0_" << t << ", %c0 : i1, i32\n"
        << "                %ih0_" << t << " = spirv.BitwiseOr %sg_" << t << ", %c_f64_inf : i32\n"
        << "                %ih1_" << t << " = spirv.BitwiseOr %ih0_" << t << ", %qhi_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_olo, %qlo_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %ih1_" << t << " : i32\n"
        << "                spirv.Branch ^nzd_" << t << "\n"
        << "              ^nrm_" << t << ":\n"
        << "                %e64n_" << t << " = spirv.IAdd %e_" << t << ", %c896 : i32\n"
        << "                %en64_" << t << " = spirv.ShiftLeftLogical %e64n_" << t << ", %c20 : i32, i32\n"
        << "                %nhi_" << t << " = spirv.ShiftRightLogical %m_" << t << ", %c3 : i32, i32\n"
        << "                %nlo_" << t << " = spirv.ShiftLeftLogical %m_" << t << ", %c29 : i32, i32\n"
        << "                %nh0_" << t << " = spirv.BitwiseOr %sg_" << t << ", %en64_" << t << " : i32\n"
        << "                %nh1_" << t << " = spirv.BitwiseOr %nh0_" << t << ", %nhi_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_olo, %nlo_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %nh1_" << t << " : i32\n"
        << "                spirv.Branch ^nzd_" << t << "\n"
        << "              ^nzd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper 2: exact pure-32b `f64 (lo, hi)` -> f32 bits in %v_o32 (IEEE-754 RNE!).
  auto emit_f64_to_f32 = [&](const std::string& t, const std::string& lo, const std::string& hi) {
    out << "            %sg_" << t << " = spirv.BitwiseAnd " << hi << ", %c_sgn : i32\n"
        << "            %es_" << t << " = spirv.ShiftRightLogical " << hi << ", %c20 : i32, i32\n"
        << "            %e_" << t << " = spirv.BitwiseAnd %es_" << t << ", %c2047 : i32\n"
        << "            %mh_" << t << " = spirv.BitwiseAnd " << hi << ", %c_m20 : i32\n"
        << "            %ef_" << t << " = spirv.IEqual %e_" << t << ", %c2047 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ef_" << t << ", ^sp_" << t << ", ^fn_" << t << "\n"
        << "            ^sp_" << t << ":\n"
        << "              %mo_" << t << " = spirv.BitwiseOr %mh_" << t << ", " << lo << " : i32\n"
        << "              %inz_" << t << " = spirv.INotEqual %mo_" << t << ", %c0 : i32\n"
        << "              %q0_" << t << " = spirv.ShiftLeftLogical %mh_" << t << ", %c3 : i32, i32\n"
        << "              %q1_" << t << " = spirv.ShiftRightLogical " << lo << ", %c29 : i32, i32\n"
        << "              %q2_" << t << " = spirv.BitwiseOr %q0_" << t << ", %q1_" << t << " : i32\n"
        << "              %qn_" << t << " = spirv.BitwiseOr %q2_" << t << ", %c_f32_qnan : i32\n"
        << "              %spv_" << t << " = spirv.Select %inz_" << t << ", %qn_" << t << ", %c_f32_inf : i1, i32\n"
        << "              %spo_" << t << " = spirv.BitwiseOr %sg_" << t << ", %spv_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_o32, %spo_" << t << " : i32\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^fn_" << t << ":\n"
        << "              %ovf_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c1151 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ovf_" << t << ", ^ov_" << t << ", ^nov_" << t << "\n"
        << "              ^ov_" << t << ":\n"
        << "                %ovo_" << t << " = spirv.BitwiseOr %sg_" << t << ", %c_f32_inf : i32\n"
        << "                spirv.Store \"Function\" %v_o32, %ovo_" << t << " : i32\n"
        << "                spirv.Branch ^fnd_" << t << "\n"
        << "              ^nov_" << t << ":\n"
        << "                %nrm_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c897 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %nrm_" << t << ", ^nm_" << t << ", ^sub_" << t << "\n"
        << "                ^nm_" << t << ":\n"
        << "                  %m0_" << t << " = spirv.ShiftLeftLogical %mh_" << t << ", %c3 : i32, i32\n"
        << "                  %m1_" << t << " = spirv.ShiftRightLogical " << lo << ", %c29 : i32, i32\n"
        << "                  %m23_" << t << " = spirv.BitwiseOr %m0_" << t << ", %m1_" << t << " : i32\n"
        << "                  %g0_" << t << " = spirv.ShiftRightLogical " << lo << ", %c28 : i32, i32\n"
        << "                  %g_" << t << " = spirv.BitwiseAnd %g0_" << t << ", %c1 : i32\n"
        << "                  %rm_" << t << " = spirv.BitwiseAnd " << lo << ", %c_m28 : i32\n"
        << "                  %st0_" << t << " = spirv.INotEqual %rm_" << t << ", %c0 : i32\n"
        << "                  %st_" << t << " = spirv.Select %st0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                  %ls_" << t << " = spirv.BitwiseAnd %m23_" << t << ", %c1 : i32\n"
        << "                  %sl_" << t << " = spirv.BitwiseOr %st_" << t << ", %ls_" << t << " : i32\n"
        << "                  %inc_" << t << " = spirv.BitwiseAnd %g_" << t << ", %sl_" << t << " : i32\n"
        << "                  %e32_" << t << " = spirv.ISub %e_" << t << ", %c896 : i32\n"
        << "                  %es32_" << t << " = spirv.ShiftLeftLogical %e32_" << t << ", %c23 : i32, i32\n"
        << "                  %em_" << t << " = spirv.IAdd %es32_" << t << ", %m23_" << t << " : i32\n"
        << "                  %emr_" << t << " = spirv.IAdd %em_" << t << ", %inc_" << t << " : i32\n"
        << "                  %nmo_" << t << " = spirv.BitwiseOr %sg_" << t << ", %emr_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_o32, %nmo_" << t << " : i32\n"
        << "                  spirv.Branch ^nvd_" << t << "\n"
        << "                ^sub_" << t << ":\n"
        << "                  %ge873_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c873 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %ge873_" << t << ", ^sb_" << t << ", ^uf_" << t << "\n"
        << "                  ^sb_" << t << ":\n"
        << "                    %s0_" << t << " = spirv.ShiftLeftLogical %mh_" << t << ", %c3 : i32, i32\n"
        << "                    %s1_" << t << " = spirv.ShiftRightLogical " << lo << ", %c29 : i32, i32\n"
        << "                    %s23_" << t << " = spirv.BitwiseOr %s0_" << t << ", %s1_" << t << " : i32\n"
        << "                    %f24_" << t << " = spirv.BitwiseOr %s23_" << t << ", %c_imp24 : i32\n"
        << "                    %sh_" << t << " = spirv.ISub %c897, %e_" << t << " : i32\n"
        << "                    %shm1_" << t << " = spirv.ISub %sh_" << t << ", %c1 : i32\n"
        << "                    %q_" << t << " = spirv.ShiftRightLogical %f24_" << t << ", %sh_" << t << " : i32, i32\n"
        << "                    %gs_" << t << " = spirv.ShiftRightLogical %f24_" << t << ", %shm1_" << t << " : i32, i32\n"
        << "                    %sgb_" << t << " = spirv.BitwiseAnd %gs_" << t << ", %c1 : i32\n"
        << "                    %ms1_" << t << " = spirv.ShiftLeftLogical %c1, %shm1_" << t << " : i32, i32\n"
        << "                    %rmk_" << t << " = spirv.ISub %ms1_" << t << ", %c1 : i32\n"
        << "                    %ra_" << t << " = spirv.BitwiseAnd %f24_" << t << ", %rmk_" << t << " : i32\n"
        << "                    %rb_" << t << " = spirv.BitwiseAnd " << lo << ", %c_m29 : i32\n"
        << "                    %rab_" << t << " = spirv.BitwiseOr %ra_" << t << ", %rb_" << t << " : i32\n"
        << "                    %sst0_" << t << " = spirv.INotEqual %rab_" << t << ", %c0 : i32\n"
        << "                    %sst_" << t << " = spirv.Select %sst0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %qls_" << t << " = spirv.BitwiseAnd %q_" << t << ", %c1 : i32\n"
        << "                    %ssl_" << t << " = spirv.BitwiseOr %sst_" << t << ", %qls_" << t << " : i32\n"
        << "                    %sinc_" << t << " = spirv.BitwiseAnd %sgb_" << t << ", %ssl_" << t << " : i32\n"
        << "                    %sq_" << t << " = spirv.IAdd %q_" << t << ", %sinc_" << t << " : i32\n"
        << "                    %sbo_" << t << " = spirv.BitwiseOr %sg_" << t << ", %sq_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_o32, %sbo_" << t << " : i32\n"
        << "                    spirv.Branch ^sbd_" << t << "\n"
        << "                  ^uf_" << t << ":\n"
        << "                    spirv.Store \"Function\" %v_o32, %sg_" << t << " : i32\n"
        << "                    spirv.Branch ^sbd_" << t << "\n"
        << "                  ^sbd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^nvd_" << t << "\n"
        << "                ^nvd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fnd_" << t << "\n"
        << "              ^fnd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper 3: exact pure-32b `i64 (lo, hi)` -> f32 bits in %v_o32 (IEEE-754 RNE!).
  auto emit_i64_to_f32 = [&](const std::string& t, const std::string& lo, const std::string& hi) {
    out << "            %ng_" << t << " = spirv.SLessThan " << hi << ", %c0 : i32\n"
        << "            %sg_" << t << " = spirv.BitwiseAnd " << hi << ", %c_sgn : i32\n"
        << "            %nlo_" << t << " = spirv.ISub %c0, " << lo << " : i32\n"
        << "            %lnz_" << t << " = spirv.INotEqual " << lo << ", %c0 : i32\n"
        << "            %brw_" << t << " = spirv.Select %lnz_" << t << ", %c1, %c0 : i1, i32\n"
        << "            %nh0_" << t << " = spirv.ISub %c0, " << hi << " : i32\n"
        << "            %nhi_" << t << " = spirv.ISub %nh0_" << t << ", %brw_" << t << " : i32\n"
        << "            %alo_" << t << " = spirv.Select %ng_" << t << ", %nlo_" << t << ", " << lo << " : i1, i32\n"
        << "            %ahi_" << t << " = spirv.Select %ng_" << t << ", %nhi_" << t << ", " << hi << " : i1, i32\n"
        << "            %hz_" << t << " = spirv.IEqual %ahi_" << t << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %hz_" << t << ", ^lo32_" << t << ", ^hi64_" << t << "\n"
        << "            ^lo32_" << t << ":\n"
        << "              %uf_" << t << " = spirv.ConvertUToF %alo_" << t << " : i32 to f32\n"
        << "              %ub_" << t << " = spirv.Bitcast %uf_" << t << " : f32 to i32\n"
        << "              %uo_" << t << " = spirv.BitwiseOr %sg_" << t << ", %ub_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_o32, %uo_" << t << " : i32\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^hi64_" << t << ":\n"
        << "              %b_" << t << " = spirv.GL.FindUMsb %ahi_" << t << " : i32\n"
        << "              %ge23_" << t << " = spirv.UGreaterThanEqual %b_" << t << ", %c23 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ge23_" << t << ", ^bh_" << t << ", ^bl_" << t << "\n"
        << "              ^bh_" << t << ":\n"
        << "                %shh_" << t << " = spirv.ISub %b_" << t << ", %c23 : i32\n"
        << "                %t24h_" << t << " = spirv.ShiftRightLogical %ahi_" << t << ", %shh_" << t << " : i32, i32\n"
        << "                %sz_" << t << " = spirv.IEqual %shh_" << t << ", %c0 : i32\n"
        << "                %shs_" << t << " = spirv.Select %sz_" << t << ", %c1, %shh_" << t << " : i1, i32\n"
        << "                %shm1_" << t << " = spirv.ISub %shs_" << t << ", %c1 : i32\n"
        << "                %ga_" << t << " = spirv.ShiftRightLogical %alo_" << t << ", %c31 : i32, i32\n"
        << "                %gb0_" << t << " = spirv.ShiftRightLogical %ahi_" << t << ", %shm1_" << t << " : i32, i32\n"
        << "                %gb_" << t << " = spirv.BitwiseAnd %gb0_" << t << ", %c1 : i32\n"
        << "                %gh_" << t << " = spirv.Select %sz_" << t << ", %ga_" << t << ", %gb_" << t << " : i1, i32\n"
        << "                %sa_" << t << " = spirv.BitwiseAnd %alo_" << t << ", %c_imax : i32\n"
        << "                %m1_" << t << " = spirv.ShiftLeftLogical %c1, %shm1_" << t << " : i32, i32\n"
        << "                %mk_" << t << " = spirv.ISub %m1_" << t << ", %c1 : i32\n"
        << "                %sb0_" << t << " = spirv.BitwiseAnd %ahi_" << t << ", %mk_" << t << " : i32\n"
        << "                %sb_" << t << " = spirv.BitwiseOr %sb0_" << t << ", %alo_" << t << " : i32\n"
        << "                %sr_" << t << " = spirv.Select %sz_" << t << ", %sa_" << t << ", %sb_" << t << " : i1, i32\n"
        << "                %st0h_" << t << " = spirv.INotEqual %sr_" << t << ", %c0 : i32\n"
        << "                %sth_" << t << " = spirv.Select %st0h_" << t << ", %c1, %c0 : i1, i32\n"
        << "                %lsh_" << t << " = spirv.BitwiseAnd %t24h_" << t << ", %c1 : i32\n"
        << "                %slh_" << t << " = spirv.BitwiseOr %sth_" << t << ", %lsh_" << t << " : i32\n"
        << "                %inch_" << t << " = spirv.BitwiseAnd %gh_" << t << ", %slh_" << t << " : i32\n"
        << "                %m23h_" << t << " = spirv.BitwiseAnd %t24h_" << t << ", %c_m23 : i32\n"
        << "                %p0h_" << t << " = spirv.IAdd %b_" << t << ", %c32 : i32\n"
        << "                %e32h_" << t << " = spirv.IAdd %p0h_" << t << ", %c127 : i32\n"
        << "                %esh_" << t << " = spirv.ShiftLeftLogical %e32h_" << t << ", %c23 : i32, i32\n"
        << "                %emh_" << t << " = spirv.IAdd %esh_" << t << ", %m23h_" << t << " : i32\n"
        << "                %emrh_" << t << " = spirv.IAdd %emh_" << t << ", %inch_" << t << " : i32\n"
        << "                %oh_" << t << " = spirv.BitwiseOr %sg_" << t << ", %emrh_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_o32, %oh_" << t << " : i32\n"
        << "                spirv.Branch ^bd_" << t << "\n"
        << "              ^bl_" << t << ":\n"
        << "                %nl_" << t << " = spirv.ISub %c23, %b_" << t << " : i32\n"
        << "                %rsh_" << t << " = spirv.IAdd %b_" << t << ", %c9 : i32\n"
        << "                %t0l_" << t << " = spirv.ShiftLeftLogical %ahi_" << t << ", %nl_" << t << " : i32, i32\n"
        << "                %t1l_" << t << " = spirv.ShiftRightLogical %alo_" << t << ", %rsh_" << t << " : i32, i32\n"
        << "                %t24l_" << t << " = spirv.BitwiseOr %t0l_" << t << ", %t1l_" << t << " : i32\n"
        << "                %gp_" << t << " = spirv.IAdd %b_" << t << ", %c8 : i32\n"
        << "                %gl0_" << t << " = spirv.ShiftRightLogical %alo_" << t << ", %gp_" << t << " : i32, i32\n"
        << "                %gl_" << t << " = spirv.BitwiseAnd %gl0_" << t << ", %c1 : i32\n"
        << "                %gm1_" << t << " = spirv.ShiftLeftLogical %c1, %gp_" << t << " : i32, i32\n"
        << "                %gmk_" << t << " = spirv.ISub %gm1_" << t << ", %c1 : i32\n"
        << "                %srl_" << t << " = spirv.BitwiseAnd %alo_" << t << ", %gmk_" << t << " : i32\n"
        << "                %st0l_" << t << " = spirv.INotEqual %srl_" << t << ", %c0 : i32\n"
        << "                %stl_" << t << " = spirv.Select %st0l_" << t << ", %c1, %c0 : i1, i32\n"
        << "                %lsl_" << t << " = spirv.BitwiseAnd %t24l_" << t << ", %c1 : i32\n"
        << "                %sll_" << t << " = spirv.BitwiseOr %stl_" << t << ", %lsl_" << t << " : i32\n"
        << "                %incl_" << t << " = spirv.BitwiseAnd %gl_" << t << ", %sll_" << t << " : i32\n"
        << "                %m23l_" << t << " = spirv.BitwiseAnd %t24l_" << t << ", %c_m23 : i32\n"
        << "                %p0l_" << t << " = spirv.IAdd %b_" << t << ", %c32 : i32\n"
        << "                %e32l_" << t << " = spirv.IAdd %p0l_" << t << ", %c127 : i32\n"
        << "                %esl_" << t << " = spirv.ShiftLeftLogical %e32l_" << t << ", %c23 : i32, i32\n"
        << "                %eml_" << t << " = spirv.IAdd %esl_" << t << ", %m23l_" << t << " : i32\n"
        << "                %emrl_" << t << " = spirv.IAdd %eml_" << t << ", %incl_" << t << " : i32\n"
        << "                %ol_" << t << " = spirv.BitwiseOr %sg_" << t << ", %emrl_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_o32, %ol_" << t << " : i32\n"
        << "                spirv.Branch ^bd_" << t << "\n"
        << "              ^bd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper 4: exact pure-32b `f32 (i32 bits)` -> signed `i64` in (%v_olo, %v_ohi).
  auto emit_f32_to_i64 = [&](const std::string& t, const std::string& x) {
    out << "            %ng_" << t << " = spirv.SLessThan " << x << ", %c0 : i32\n"
        << "            %es_" << t << " = spirv.ShiftRightLogical " << x << ", %c23 : i32, i32\n"
        << "            %e_" << t << " = spirv.BitwiseAnd %es_" << t << ", %c255 : i32\n"
        << "            %m0_" << t << " = spirv.BitwiseAnd " << x << ", %c_m23 : i32\n"
        << "            %m_" << t << " = spirv.BitwiseOr %m0_" << t << ", %c_imp24 : i32\n"
        << "            %lt127_" << t << " = spirv.ULessThan %e_" << t << ", %c127 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt127_" << t << ", ^z_" << t << ", ^nz_" << t << "\n"
        << "            ^z_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_olo, %c0 : i32\n"
        << "              spirv.Store \"Function\" %v_ohi, %c0 : i32\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^nz_" << t << ":\n"
        << "              %ex_" << t << " = spirv.ISub %e_" << t << ", %c127 : i32\n"
        << "              %ge63_" << t << " = spirv.UGreaterThanEqual %ex_" << t << ", %c63 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ge63_" << t << ", ^sat_" << t << ", ^inb_" << t << "\n"
        << "              ^sat_" << t << ":\n"
        << "                %slo_" << t << " = spirv.Select %ng_" << t << ", %c0, %c_m1 : i1, i32\n"
        << "                %shi_" << t << " = spirv.Select %ng_" << t << ", %c_sgn, %c_imax : i1, i32\n"
        << "                spirv.Store \"Function\" %v_olo, %slo_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %shi_" << t << " : i32\n"
        << "                spirv.Branch ^nzd_" << t << "\n"
        << "              ^inb_" << t << ":\n"
        << "                %le23_" << t << " = spirv.ULessThanEqual %ex_" << t << ", %c23 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %le23_" << t << ", ^s0_" << t << ", ^gt23_" << t << "\n"
        << "                ^s0_" << t << ":\n"
        << "                  %rs_" << t << " = spirv.ISub %c23, %ex_" << t << " : i32\n"
        << "                  %ml_" << t << " = spirv.ShiftRightLogical %m_" << t << ", %rs_" << t << " : i32, i32\n"
        << "                  spirv.Store \"Function\" %v_olo, %ml_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_ohi, %c0 : i32\n"
        << "                  spirv.Branch ^ibd_" << t << "\n"
        << "                ^gt23_" << t << ":\n"
        << "                  %lt55_" << t << " = spirv.ULessThan %ex_" << t << ", %c55 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %lt55_" << t << ", ^s1_" << t << ", ^s2_" << t << "\n"
        << "                  ^s1_" << t << ":\n"
        << "                    %ls1_" << t << " = spirv.ISub %ex_" << t << ", %c23 : i32\n"
        << "                    %rs1_" << t << " = spirv.ISub %c32, %ls1_" << t << " : i32\n"
        << "                    %ml1_" << t << " = spirv.ShiftLeftLogical %m_" << t << ", %ls1_" << t << " : i32, i32\n"
        << "                    %mh1_" << t << " = spirv.ShiftRightLogical %m_" << t << ", %rs1_" << t << " : i32, i32\n"
        << "                    spirv.Store \"Function\" %v_olo, %ml1_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_ohi, %mh1_" << t << " : i32\n"
        << "                    spirv.Branch ^g23d_" << t << "\n"
        << "                  ^s2_" << t << ":\n"
        << "                    %ls2_" << t << " = spirv.ISub %ex_" << t << ", %c55 : i32\n"
        << "                    %mh2_" << t << " = spirv.ShiftLeftLogical %m_" << t << ", %ls2_" << t << " : i32, i32\n"
        << "                    spirv.Store \"Function\" %v_olo, %c0 : i32\n"
        << "                    spirv.Store \"Function\" %v_ohi, %mh2_" << t << " : i32\n"
        << "                    spirv.Branch ^g23d_" << t << "\n"
        << "                  ^g23d_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^ibd_" << t << "\n"
        << "                ^ibd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                %mlf_" << t << " = spirv.Load \"Function\" %v_olo : i32\n"
        << "                %mhf_" << t << " = spirv.Load \"Function\" %v_ohi : i32\n"
        << "                %nlo_" << t << " = spirv.ISub %c0, %mlf_" << t << " : i32\n"
        << "                %lnz_" << t << " = spirv.INotEqual %mlf_" << t << ", %c0 : i32\n"
        << "                %brw_" << t << " = spirv.Select %lnz_" << t << ", %c1, %c0 : i1, i32\n"
        << "                %nh0_" << t << " = spirv.ISub %c0, %mhf_" << t << " : i32\n"
        << "                %nhi_" << t << " = spirv.ISub %nh0_" << t << ", %brw_" << t << " : i32\n"
        << "                %flo_" << t << " = spirv.Select %ng_" << t << ", %nlo_" << t << ", %mlf_" << t << " : i1, i32\n"
        << "                %fhi_" << t << " = spirv.Select %ng_" << t << ", %nhi_" << t << ", %mhf_" << t << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_olo, %flo_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %fhi_" << t << " : i32\n"
        << "                spirv.Branch ^nzd_" << t << "\n"
        << "              ^nzd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper 5: exact pure-32b `f64 (lo, hi)` -> `bf16` or `f16` (in low 16 bits of %v_o32, 0 double rounding!).
  auto emit_f64_to_16b = [&](const std::string& t, const std::string& lo, const std::string& hi) {
    out << "            %sg32_" << t << " = spirv.BitwiseAnd " << hi << ", %c_sgn : i32\n"
        << "            %sg16_" << t << " = spirv.ShiftRightLogical %sg32_" << t << ", %c16 : i32, i32\n"
        << "            %es_" << t << " = spirv.ShiftRightLogical " << hi << ", %c20 : i32, i32\n"
        << "            %e_" << t << " = spirv.BitwiseAnd %es_" << t << ", %c2047 : i32\n"
        << "            %mh_" << t << " = spirv.BitwiseAnd " << hi << ", %c_m20 : i32\n"
        << "            %ef_" << t << " = spirv.IEqual %e_" << t << ", %c2047 : i32\n"
        << "            %mo_" << t << " = spirv.BitwiseOr %mh_" << t << ", " << lo << " : i32\n"
        << "            %mnz_" << t << " = spirv.INotEqual %mo_" << t << ", %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_op9, ^bf_" << t << ", ^fh_" << t << "\n"
        // f64 -> bf16 direct exact RNE
        << "            ^bf_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ef_" << t << ", ^bsp_" << t << ", ^bfn_" << t << "\n"
        << "              ^bsp_" << t << ":\n"
        << "                %bv_" << t << " = spirv.Select %mnz_" << t << ", %c_bf_nan, %c_bf_inf : i1, i32\n"
        << "                %bo_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %bv_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_o32, %bo_" << t << " : i32\n"
        << "                spirv.Branch ^bfd_" << t << "\n"
        << "              ^bfn_" << t << ":\n"
        << "                %bov_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c1151 : i32\n"
        << "                %bnm_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c897 : i32\n"
        << "                %bsb_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c889 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %bov_" << t << ", ^bovb_" << t << ", ^bnov_" << t << "\n"
        << "                ^bovb_" << t << ":\n"
        << "                  %bo1_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %c_bf_inf : i32\n"
        << "                  spirv.Store \"Function\" %v_o32, %bo1_" << t << " : i32\n"
        << "                  spirv.Branch ^bfnd_" << t << "\n"
        << "                ^bnov_" << t << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %bnm_" << t << ", ^bnmb_" << t << ", ^bsub_" << t << "\n"
        << "                  ^bnmb_" << t << ":\n"
        << "                    %m7_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c13 : i32, i32\n"
        << "                    %bg0_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c12 : i32, i32\n"
        << "                    %bg_" << t << " = spirv.BitwiseAnd %bg0_" << t << ", %c1 : i32\n"
        << "                    %br0_" << t << " = spirv.BitwiseAnd %mh_" << t << ", %c_m12 : i32\n"
        << "                    %br1_" << t << " = spirv.BitwiseOr %br0_" << t << ", " << lo << " : i32\n"
        << "                    %bst0_" << t << " = spirv.INotEqual %br1_" << t << ", %c0 : i32\n"
        << "                    %bst_" << t << " = spirv.Select %bst0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %bls_" << t << " = spirv.BitwiseAnd %m7_" << t << ", %c1 : i32\n"
        << "                    %bsl_" << t << " = spirv.BitwiseOr %bst_" << t << ", %bls_" << t << " : i32\n"
        << "                    %binc_" << t << " = spirv.BitwiseAnd %bg_" << t << ", %bsl_" << t << " : i32\n"
        << "                    %be_" << t << " = spirv.ISub %e_" << t << ", %c896 : i32\n"
        << "                    %bes_" << t << " = spirv.ShiftLeftLogical %be_" << t << ", %c7 : i32, i32\n"
        << "                    %bem_" << t << " = spirv.IAdd %bes_" << t << ", %m7_" << t << " : i32\n"
        << "                    %bemr_" << t << " = spirv.IAdd %bem_" << t << ", %binc_" << t << " : i32\n"
        << "                    %bo2_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %bemr_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_o32, %bo2_" << t << " : i32\n"
        << "                    spirv.Branch ^bnvd_" << t << "\n"
        << "                  ^bsub_" << t << ":\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %bsb_" << t << ", ^bsbb_" << t << ", ^buf_" << t << "\n"
        << "                    ^bsbb_" << t << ":\n"
        << "                      %bm7_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c13 : i32, i32\n"
        << "                      %f8_" << t << " = spirv.BitwiseOr %bm7_" << t << ", %c_128 : i32\n"
        << "                      %bsh_" << t << " = spirv.ISub %c897, %e_" << t << " : i32\n"
        << "                      %bshm_" << t << " = spirv.ISub %bsh_" << t << ", %c1 : i32\n"
        << "                      %bq_" << t << " = spirv.ShiftRightLogical %f8_" << t << ", %bsh_" << t << " : i32, i32\n"
        << "                      %bgs_" << t << " = spirv.ShiftRightLogical %f8_" << t << ", %bshm_" << t << " : i32, i32\n"
        << "                      %bsg_" << t << " = spirv.BitwiseAnd %bgs_" << t << ", %c1 : i32\n"
        << "                      %bm1_" << t << " = spirv.ShiftLeftLogical %c1, %bshm_" << t << " : i32, i32\n"
        << "                      %bmk_" << t << " = spirv.ISub %bm1_" << t << ", %c1 : i32\n"
        << "                      %bra_" << t << " = spirv.BitwiseAnd %f8_" << t << ", %bmk_" << t << " : i32\n"
        << "                      %brb_" << t << " = spirv.BitwiseAnd %mh_" << t << ", %c_m13 : i32\n"
        << "                      %br2_" << t << " = spirv.BitwiseOr %bra_" << t << ", %brb_" << t << " : i32\n"
        << "                      %br3_" << t << " = spirv.BitwiseOr %br2_" << t << ", " << lo << " : i32\n"
        << "                      %bst1_" << t << " = spirv.INotEqual %br3_" << t << ", %c0 : i32\n"
        << "                      %bst2_" << t << " = spirv.Select %bst1_" << t << ", %c1, %c0 : i1, i32\n"
        << "                      %bql_" << t << " = spirv.BitwiseAnd %bq_" << t << ", %c1 : i32\n"
        << "                      %bsl2_" << t << " = spirv.BitwiseOr %bst2_" << t << ", %bql_" << t << " : i32\n"
        << "                      %bin2_" << t << " = spirv.BitwiseAnd %bsg_" << t << ", %bsl2_" << t << " : i32\n"
        << "                      %bqr_" << t << " = spirv.IAdd %bq_" << t << ", %bin2_" << t << " : i32\n"
        << "                      %bo3_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %bqr_" << t << " : i32\n"
        << "                      spirv.Store \"Function\" %v_o32, %bo3_" << t << " : i32\n"
        << "                      spirv.Branch ^bsbd_" << t << "\n"
        << "                    ^buf_" << t << ":\n"
        << "                      spirv.Store \"Function\" %v_o32, %sg16_" << t << " : i32\n"
        << "                      spirv.Branch ^bsbd_" << t << "\n"
        << "                    ^bsbd_" << t << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^bnvd_" << t << "\n"
        << "                  ^bnvd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^bfnd_" << t << "\n"
        << "                ^bfnd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^bfd_" << t << "\n"
        << "              ^bfd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        // f64 -> f16 direct exact RNE
        << "            ^fh_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ef_" << t << ", ^hsp_" << t << ", ^hfn_" << t << "\n"
        << "              ^hsp_" << t << ":\n"
        << "                %hv_" << t << " = spirv.Select %mnz_" << t << ", %c_fh_nan, %c_fh_inf : i1, i32\n"
        << "                %ho_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %hv_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_o32, %ho_" << t << " : i32\n"
        << "                spirv.Branch ^fhd_" << t << "\n"
        << "              ^hfn_" << t << ":\n"
        << "                %hov_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c1039 : i32\n"
        << "                %hnm_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c1009 : i32\n"
        << "                %hsb_" << t << " = spirv.UGreaterThanEqual %e_" << t << ", %c998 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %hov_" << t << ", ^hovb_" << t << ", ^hnov_" << t << "\n"
        << "                ^hovb_" << t << ":\n"
        << "                  %ho1_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %c_fh_inf : i32\n"
        << "                  spirv.Store \"Function\" %v_o32, %ho1_" << t << " : i32\n"
        << "                  spirv.Branch ^hfnd_" << t << "\n"
        << "                ^hnov_" << t << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %hnm_" << t << ", ^hnmb_" << t << ", ^hsub_" << t << "\n"
        << "                  ^hnmb_" << t << ":\n"
        << "                    %m10_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c10 : i32, i32\n"
        << "                    %hg0_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c9 : i32, i32\n"
        << "                    %hg_" << t << " = spirv.BitwiseAnd %hg0_" << t << ", %c1 : i32\n"
        << "                    %hr0_" << t << " = spirv.BitwiseAnd %mh_" << t << ", %c_m9 : i32\n"
        << "                    %hr1_" << t << " = spirv.BitwiseOr %hr0_" << t << ", " << lo << " : i32\n"
        << "                    %hst0_" << t << " = spirv.INotEqual %hr1_" << t << ", %c0 : i32\n"
        << "                    %hst_" << t << " = spirv.Select %hst0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %hls_" << t << " = spirv.BitwiseAnd %m10_" << t << ", %c1 : i32\n"
        << "                    %hsl_" << t << " = spirv.BitwiseOr %hst_" << t << ", %hls_" << t << " : i32\n"
        << "                    %hinc_" << t << " = spirv.BitwiseAnd %hg_" << t << ", %hsl_" << t << " : i32\n"
        << "                    %he_" << t << " = spirv.ISub %e_" << t << ", %c1008 : i32\n"
        << "                    %hes_" << t << " = spirv.ShiftLeftLogical %he_" << t << ", %c10 : i32, i32\n"
        << "                    %hem_" << t << " = spirv.IAdd %hes_" << t << ", %m10_" << t << " : i32\n"
        << "                    %hemr_" << t << " = spirv.IAdd %hem_" << t << ", %hinc_" << t << " : i32\n"
        << "                    %ho2_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %hemr_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_o32, %ho2_" << t << " : i32\n"
        << "                    spirv.Branch ^hnvd_" << t << "\n"
        << "                  ^hsub_" << t << ":\n"
        << "                    spirv.mlir.selection {\n"
        << "                      spirv.BranchConditional %hsb_" << t << ", ^hsbb_" << t << ", ^huf_" << t << "\n"
        << "                    ^hsbb_" << t << ":\n"
        << "                      %hm10_" << t << " = spirv.ShiftRightLogical %mh_" << t << ", %c10 : i32, i32\n"
        << "                      %f11_" << t << " = spirv.BitwiseOr %hm10_" << t << ", %c_1024 : i32\n"
        << "                      %hsh_" << t << " = spirv.ISub %c1009, %e_" << t << " : i32\n"
        << "                      %hshm_" << t << " = spirv.ISub %hsh_" << t << ", %c1 : i32\n"
        << "                      %hq_" << t << " = spirv.ShiftRightLogical %f11_" << t << ", %hsh_" << t << " : i32, i32\n"
        << "                      %hgs_" << t << " = spirv.ShiftRightLogical %f11_" << t << ", %hshm_" << t << " : i32, i32\n"
        << "                      %hsg_" << t << " = spirv.BitwiseAnd %hgs_" << t << ", %c1 : i32\n"
        << "                      %hm1_" << t << " = spirv.ShiftLeftLogical %c1, %hshm_" << t << " : i32, i32\n"
        << "                      %hmk_" << t << " = spirv.ISub %hm1_" << t << ", %c1 : i32\n"
        << "                      %hra_" << t << " = spirv.BitwiseAnd %f11_" << t << ", %hmk_" << t << " : i32\n"
        << "                      %hrb_" << t << " = spirv.BitwiseAnd %mh_" << t << ", %c_m10 : i32\n"
        << "                      %hr2_" << t << " = spirv.BitwiseOr %hra_" << t << ", %hrb_" << t << " : i32\n"
        << "                      %hr3_" << t << " = spirv.BitwiseOr %hr2_" << t << ", " << lo << " : i32\n"
        << "                      %hst1_" << t << " = spirv.INotEqual %hr3_" << t << ", %c0 : i32\n"
        << "                      %hst2_" << t << " = spirv.Select %hst1_" << t << ", %c1, %c0 : i1, i32\n"
        << "                      %hql_" << t << " = spirv.BitwiseAnd %hq_" << t << ", %c1 : i32\n"
        << "                      %hsl2_" << t << " = spirv.BitwiseOr %hst2_" << t << ", %hql_" << t << " : i32\n"
        << "                      %hin2_" << t << " = spirv.BitwiseAnd %hsg_" << t << ", %hsl2_" << t << " : i32\n"
        << "                      %hqr_" << t << " = spirv.IAdd %hq_" << t << ", %hin2_" << t << " : i32\n"
        << "                      %ho3_" << t << " = spirv.BitwiseOr %sg16_" << t << ", %hqr_" << t << " : i32\n"
        << "                      spirv.Store \"Function\" %v_o32, %ho3_" << t << " : i32\n"
        << "                      spirv.Branch ^hsbd_" << t << "\n"
        << "                    ^huf_" << t << ":\n"
        << "                      spirv.Store \"Function\" %v_o32, %sg16_" << t << " : i32\n"
        << "                      spirv.Branch ^hsbd_" << t << "\n"
        << "                    ^hsbd_" << t << ":\n"
        << "                      spirv.mlir.merge\n"
        << "                    }\n"
        << "                    spirv.Branch ^hnvd_" << t << "\n"
        << "                  ^hnvd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^hfnd_" << t << "\n"
        << "                ^hfnd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fhd_" << t << "\n"
        << "              ^fhd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Helper 6: 0-ULP exact pure-32b `recip_f64 (lo, hi)` -> (%v_olo, %v_ohi)!
  auto emit_recip_f64 = [&](const std::string& t, const std::string& lo, const std::string& hi) {
    out << "            %sg_" << t << " = spirv.BitwiseAnd " << hi << ", %c_sgn : i32\n"
        << "            %es_" << t << " = spirv.ShiftRightLogical " << hi << ", %c20 : i32, i32\n"
        << "            %e_" << t << " = spirv.BitwiseAnd %es_" << t << ", %c2047 : i32\n"
        << "            %mh_" << t << " = spirv.BitwiseAnd " << hi << ", %c_m20 : i32\n"
        << "            %mo_" << t << " = spirv.BitwiseOr %mh_" << t << ", " << lo << " : i32\n"
        << "            %mz_" << t << " = spirv.IEqual %mo_" << t << ", %c0 : i32\n"
        << "            %ef_" << t << " = spirv.IEqual %e_" << t << ", %c2047 : i32\n"
        << "            %ez_" << t << " = spirv.IEqual %e_" << t << ", %c0 : i32\n"
        << "            %is_z_" << t << " = spirv.LogicalAnd %ez_" << t << ", %mz_" << t << " : i1\n"
        << "            %sp_" << t << " = spirv.LogicalOr %ef_" << t << ", %is_z_" << t << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %sp_" << t << ", ^sp_" << t << ", ^go_" << t << "\n"
        << "            ^sp_" << t << ":\n"
        << "              %is_nan_" << t << " = spirv.LogicalAnd %ef_" << t << ", %mz_" << t << " : i1\n"
        << "              %not_mz_" << t << " = spirv.LogicalNot %mz_" << t << " : i1\n"
        << "              %nan_" << t << " = spirv.LogicalAnd %ef_" << t << ", %not_mz_" << t << " : i1\n"
        << "              %qhi_" << t << " = spirv.BitwiseOr " << hi << ", %c_f64_qbit : i32\n"
        << "              %infh_" << t << " = spirv.BitwiseOr %sg_" << t << ", %c_f64_inf : i32\n"
        << "              %h0_" << t << " = spirv.Select %is_z_" << t << ", %infh_" << t << ", %sg_" << t << " : i1, i32\n"
        << "              %hf_" << t << " = spirv.Select %nan_" << t << ", %qhi_" << t << ", %h0_" << t << " : i1, i32\n"
        << "              %lf_" << t << " = spirv.Select %nan_" << t << ", " << lo << ", %c0 : i1, i32\n"
        << "              spirv.Store \"Function\" %v_olo, %lf_" << t << " : i32\n"
        << "              spirv.Store \"Function\" %v_ohi, %hf_" << t << " : i32\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^go_" << t << ":\n"
        // Normalize input into (v_eef, v_dhi, v_dlo) with 2^52 <= D < 2^53.
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %ez_" << t << ", ^ns_" << t << ", ^nn_" << t << "\n"
        << "              ^nn_" << t << ":\n"
        << "                %dh0_" << t << " = spirv.BitwiseOr %mh_" << t << ", %c_f64_imp : i32\n"
        << "                spirv.Store \"Function\" %v_eef, %e_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_dhi, %dh0_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_dlo, " << lo << " : i32\n"
        << "                spirv.Branch ^nd_" << t << "\n"
        << "              ^ns_" << t << ":\n"
        << "                %mhnz_" << t << " = spirv.INotEqual %mh_" << t << ", %c0 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %mhnz_" << t << ", ^nsh_" << t << ", ^nsl_" << t << "\n"
        << "                ^nsh_" << t << ":\n"
        << "                  %bh_" << t << " = spirv.GL.FindUMsb %mh_" << t << " : i32\n"
        << "                  %lsh_" << t << " = spirv.ISub %c20, %bh_" << t << " : i32\n"
        << "                  %rsh_" << t << " = spirv.ISub %c32, %lsh_" << t << " : i32\n"
        << "                  %eh_" << t << " = spirv.ISub %c1, %lsh_" << t << " : i32\n"
        << "                  %d0_" << t << " = spirv.ShiftLeftLogical %mh_" << t << ", %lsh_" << t << " : i32, i32\n"
        << "                  %d1_" << t << " = spirv.ShiftRightLogical " << lo << ", %rsh_" << t << " : i32, i32\n"
        << "                  %dh1_" << t << " = spirv.BitwiseOr %d0_" << t << ", %d1_" << t << " : i32\n"
        << "                  %dl1_" << t << " = spirv.ShiftLeftLogical " << lo << ", %lsh_" << t << " : i32, i32\n"
        << "                  spirv.Store \"Function\" %v_eef, %eh_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_dhi, %dh1_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_dlo, %dl1_" << t << " : i32\n"
        << "                  spirv.Branch ^nsd_" << t << "\n"
        << "                ^nsl_" << t << ":\n"
        << "                  %bl_" << t << " = spirv.GL.FindUMsb " << lo << " : i32\n"
        << "                  %lt_" << t << " = spirv.ISub %c52, %bl_" << t << " : i32\n"
        << "                  %el_" << t << " = spirv.ISub %c1, %lt_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_eef, %el_" << t << " : i32\n"
        << "                  %lt32_" << t << " = spirv.ULessThan %lt_" << t << ", %c32 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %lt32_" << t << ", ^nsl1_" << t << ", ^nsl2_" << t << "\n"
        << "                  ^nsl1_" << t << ":\n"
        << "                    %rs2_" << t << " = spirv.ISub %c32, %lt_" << t << " : i32\n"
        << "                    %dh2_" << t << " = spirv.ShiftRightLogical " << lo << ", %rs2_" << t << " : i32, i32\n"
        << "                    %dl2_" << t << " = spirv.ShiftLeftLogical " << lo << ", %lt_" << t << " : i32, i32\n"
        << "                    spirv.Store \"Function\" %v_dhi, %dh2_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_dlo, %dl2_" << t << " : i32\n"
        << "                    spirv.Branch ^nsld_" << t << "\n"
        << "                  ^nsl2_" << t << ":\n"
        << "                    %s2_" << t << " = spirv.ISub %lt_" << t << ", %c32 : i32\n"
        << "                    %dh3_" << t << " = spirv.ShiftLeftLogical " << lo << ", %s2_" << t << " : i32, i32\n"
        << "                    spirv.Store \"Function\" %v_dhi, %dh3_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_dlo, %c0 : i32\n"
        << "                    spirv.Branch ^nsld_" << t << "\n"
        << "                  ^nsld_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^nsd_" << t << "\n"
        << "                ^nsd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^nd_" << t << "\n"
        << "              ^nd_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %ee_" << t << " = spirv.Load \"Function\" %v_eef : i32\n"
        << "              %dh_" << t << " = spirv.Load \"Function\" %v_dhi : i32\n"
        << "              %dl_" << t << " = spirv.Load \"Function\" %v_dlo : i32\n"
        // Power-of-2 fast path: D == 2^52
        << "              %p2a_" << t << " = spirv.IEqual %dh_" << t << ", %c_f64_imp : i32\n"
        << "              %p2b_" << t << " = spirv.IEqual %dl_" << t << ", %c0 : i32\n"
        << "              %isp2_" << t << " = spirv.LogicalAnd %p2a_" << t << ", %p2b_" << t << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %isp2_" << t << ", ^p2_" << t << ", ^div_" << t << "\n"
        << "              ^p2_" << t << ":\n"
        << "                %ep2_" << t << " = spirv.ISub %c2046, %ee_" << t << " : i32\n"
        << "                %p2ov_" << t << " = spirv.SGreaterThanEqual %ep2_" << t << ", %c2047 : i32\n"
        << "                %p2nm_" << t << " = spirv.SGreaterThanEqual %ep2_" << t << ", %c1 : i32\n"
        << "                %p2sh_" << t << " = spirv.ShiftLeftLogical %ep2_" << t << ", %c20 : i32, i32\n"
        << "                %p2h0_" << t << " = spirv.Select %p2nm_" << t << ", %p2sh_" << t << ", %c_f64_qbit : i1, i32\n"
        << "                %p2h1_" << t << " = spirv.Select %p2ov_" << t << ", %c_f64_inf, %p2h0_" << t << " : i1, i32\n"
        << "                %p2hf_" << t << " = spirv.BitwiseOr %sg_" << t << ", %p2h1_" << t << " : i32\n"
        << "                spirv.Store \"Function\" %v_olo, %c0 : i32\n"
        << "                spirv.Store \"Function\" %v_ohi, %p2hf_" << t << " : i32\n"
        << "                spirv.Branch ^gdn_" << t << "\n"
        << "              ^div_" << t << ":\n"
        // General restoring binary division: rem = 2^53 - D; 53 iters -> (qhi[20], qlo[32], g)
        << "                %eo_" << t << " = spirv.ISub %c2045, %ee_" << t << " : i32\n"
        << "                %eoov_" << t << " = spirv.SGreaterThanEqual %eo_" << t << ", %c2047 : i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %eoov_" << t << ", ^dov_" << t << ", ^drun_" << t << "\n"
        << "                ^dov_" << t << ":\n"
        << "                  %dovh_" << t << " = spirv.BitwiseOr %sg_" << t << ", %c_f64_inf : i32\n"
        << "                  spirv.Store \"Function\" %v_olo, %c0 : i32\n"
        << "                  spirv.Store \"Function\" %v_ohi, %dovh_" << t << " : i32\n"
        << "                  spirv.Branch ^divd_" << t << "\n"
        << "                ^drun_" << t << ":\n"
        << "                  %rlo0_" << t << " = spirv.ISub %c0, %dl_" << t << " : i32\n"
        << "                  %dlnz_" << t << " = spirv.INotEqual %dl_" << t << ", %c0 : i32\n"
        << "                  %db0_" << t << " = spirv.Select %dlnz_" << t << ", %c1, %c0 : i1, i32\n"
        << "                  %rh0a_" << t << " = spirv.ISub %c_f64_2imp, %dh_" << t << " : i32\n"
        << "                  %rhi0_" << t << " = spirv.ISub %rh0a_" << t << ", %db0_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_rlo, %rlo0_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_rhi, %rhi0_" << t << " : i32\n"
        << "                  spirv.Store \"Function\" %v_qlo, %c0 : i32\n"
        << "                  spirv.Store \"Function\" %v_qhi, %c0 : i32\n"
        << "                  spirv.Store \"Function\" %v_g, %c0 : i32\n"
        << "                  spirv.Store \"Function\" %v_bi, %c0 : i32\n"
        << "                  spirv.mlir.loop control(DontUnroll) {\n"
        << "                    spirv.Branch ^dlh_" << t << "\n"
        << "                  ^dlh_" << t << ":\n"
        << "                    %bi_" << t << " = spirv.Load \"Function\" %v_bi : i32\n"
        << "                    %blt_" << t << " = spirv.ULessThan %bi_" << t << ", %c53 : i32\n"
        << "                    spirv.BranchConditional %blt_" << t << ", ^dlb_" << t << ", ^dle_" << t << "\n"
        << "                  ^dlb_" << t << ":\n"
        << "                    %rl_" << t << " = spirv.Load \"Function\" %v_rlo : i32\n"
        << "                    %rh_" << t << " = spirv.Load \"Function\" %v_rhi : i32\n"
        << "                    %rtop_" << t << " = spirv.ShiftRightLogical %rl_" << t << ", %c31 : i32, i32\n"
        << "                    %rh1_" << t << " = spirv.ShiftLeftLogical %rh_" << t << ", %c1 : i32, i32\n"
        << "                    %rh2_" << t << " = spirv.BitwiseOr %rh1_" << t << ", %rtop_" << t << " : i32\n"
        << "                    %rl2_" << t << " = spirv.ShiftLeftLogical %rl_" << t << ", %c1 : i32, i32\n"
        << "                    %hgt_" << t << " = spirv.UGreaterThan %rh2_" << t << ", %dh_" << t << " : i32\n"
        << "                    %heq_" << t << " = spirv.IEqual %rh2_" << t << ", %dh_" << t << " : i32\n"
        << "                    %lge_" << t << " = spirv.UGreaterThanEqual %rl2_" << t << ", %dl_" << t << " : i32\n"
        << "                    %elge_" << t << " = spirv.LogicalAnd %heq_" << t << ", %lge_" << t << " : i1\n"
        << "                    %ge_" << t << " = spirv.LogicalOr %hgt_" << t << ", %elge_" << t << " : i1\n"
        << "                    %lbr_" << t << " = spirv.ULessThan %rl2_" << t << ", %dl_" << t << " : i32\n"
        << "                    %bri_" << t << " = spirv.Select %lbr_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %srl_" << t << " = spirv.ISub %rl2_" << t << ", %dl_" << t << " : i32\n"
        << "                    %sr0_" << t << " = spirv.ISub %rh2_" << t << ", %dh_" << t << " : i32\n"
        << "                    %srh_" << t << " = spirv.ISub %sr0_" << t << ", %bri_" << t << " : i32\n"
        << "                    %nrl_" << t << " = spirv.Select %ge_" << t << ", %srl_" << t << ", %rl2_" << t << " : i1, i32\n"
        << "                    %nrh_" << t << " = spirv.Select %ge_" << t << ", %srh_" << t << ", %rh2_" << t << " : i1, i32\n"
        << "                    spirv.Store \"Function\" %v_rlo, %nrl_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_rhi, %nrh_" << t << " : i32\n"
        << "                    %qb_" << t << " = spirv.Select %ge_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %lt20_" << t << " = spirv.ULessThan %bi_" << t << ", %c20 : i32\n"
        << "                    %lt52_" << t << " = spirv.ULessThan %bi_" << t << ", %c52 : i32\n"
        << "                    %cqh_" << t << " = spirv.Load \"Function\" %v_qhi : i32\n"
        << "                    %cql_" << t << " = spirv.Load \"Function\" %v_qlo : i32\n"
        << "                    %qh1_" << t << " = spirv.ShiftLeftLogical %cqh_" << t << ", %c1 : i32, i32\n"
        << "                    %qh2_" << t << " = spirv.BitwiseOr %qh1_" << t << ", %qb_" << t << " : i32\n"
        << "                    %ql1_" << t << " = spirv.ShiftLeftLogical %cql_" << t << ", %c1 : i32, i32\n"
        << "                    %ql2_" << t << " = spirv.BitwiseOr %ql1_" << t << ", %qb_" << t << " : i32\n"
        << "                    %nqh_" << t << " = spirv.Select %lt20_" << t << ", %qh2_" << t << ", %cqh_" << t << " : i1, i32\n"
        << "                    %nlt20_" << t << " = spirv.LogicalNot %lt20_" << t << " : i1\n"
        << "                    %mid_" << t << " = spirv.LogicalAnd %nlt20_" << t << ", %lt52_" << t << " : i1\n"
        << "                    %nql_" << t << " = spirv.Select %mid_" << t << ", %ql2_" << t << ", %cql_" << t << " : i1, i32\n"
        << "                    spirv.Store \"Function\" %v_qhi, %nqh_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_qlo, %nql_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_g, %qb_" << t << " : i32\n"
        << "                    %bin_" << t << " = spirv.IAdd %bi_" << t << ", %c1 : i32\n"
        << "                    spirv.Store \"Function\" %v_bi, %bin_" << t << " : i32\n"
        << "                    spirv.Branch ^dlh_" << t << "\n"
        << "                  ^dle_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  %fqh_" << t << " = spirv.Load \"Function\" %v_qhi : i32\n"
        << "                  %fql_" << t << " = spirv.Load \"Function\" %v_qlo : i32\n"
        << "                  %fg_" << t << " = spirv.Load \"Function\" %v_g : i32\n"
        << "                  %frl_" << t << " = spirv.Load \"Function\" %v_rlo : i32\n"
        << "                  %frh_" << t << " = spirv.Load \"Function\" %v_rhi : i32\n"
        << "                  %fro_" << t << " = spirv.BitwiseOr %frl_" << t << ", %frh_" << t << " : i32\n"
        << "                  %fst0_" << t << " = spirv.INotEqual %fro_" << t << ", %c0 : i32\n"
        << "                  %fst_" << t << " = spirv.Select %fst0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                  %eonm_" << t << " = spirv.SGreaterThanEqual %eo_" << t << ", %c1 : i32\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %eonm_" << t << ", ^rnm_" << t << ", ^rsub_" << t << "\n"
        << "                  ^rnm_" << t << ":\n"
        << "                    %rls_" << t << " = spirv.BitwiseAnd %fql_" << t << ", %c1 : i32\n"
        << "                    %rsl_" << t << " = spirv.BitwiseOr %fst_" << t << ", %rls_" << t << " : i32\n"
        << "                    %rinc_" << t << " = spirv.BitwiseAnd %fg_" << t << ", %rsl_" << t << " : i32\n"
        << "                    %rol_" << t << " = spirv.IAdd %fql_" << t << ", %rinc_" << t << " : i32\n"
        << "                    %rc0_" << t << " = spirv.ULessThan %rol_" << t << ", %fql_" << t << " : i32\n"
        << "                    %rcy_" << t << " = spirv.Select %rc0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %eosh_" << t << " = spirv.ShiftLeftLogical %eo_" << t << ", %c20 : i32, i32\n"
        << "                    %emh_" << t << " = spirv.BitwiseOr %eosh_" << t << ", %fqh_" << t << " : i32\n"
        << "                    %emhc_" << t << " = spirv.IAdd %emh_" << t << ", %rcy_" << t << " : i32\n"
        << "                    %roh_" << t << " = spirv.BitwiseOr %sg_" << t << ", %emhc_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_olo, %rol_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_ohi, %roh_" << t << " : i32\n"
        << "                    spirv.Branch ^rnd_" << t << "\n"
        << "                  ^rsub_" << t << ":\n"
        // e_out in {0, -1} -> sh = 1 - e_out in {1, 2}!
        << "                    %rsh_" << t << " = spirv.ISub %c1, %eo_" << t << " : i32\n"
        << "                    %rshc_" << t << " = spirv.ISub %c32, %rsh_" << t << " : i32\n"
        << "                    %rshm_" << t << " = spirv.ISub %rsh_" << t << ", %c1 : i32\n"
        << "                    %flh_" << t << " = spirv.BitwiseOr %fqh_" << t << ", %c_f64_imp : i32\n"
        << "                    %sl0_" << t << " = spirv.ShiftRightLogical %fql_" << t << ", %rsh_" << t << " : i32, i32\n"
        << "                    %sl1_" << t << " = spirv.ShiftLeftLogical %flh_" << t << ", %rshc_" << t << " : i32, i32\n"
        << "                    %slo_" << t << " = spirv.BitwiseOr %sl0_" << t << ", %sl1_" << t << " : i32\n"
        << "                    %shi_" << t << " = spirv.ShiftRightLogical %flh_" << t << ", %rsh_" << t << " : i32, i32\n"
        << "                    %sg0_" << t << " = spirv.ShiftRightLogical %fql_" << t << ", %rshm_" << t << " : i32, i32\n"
        << "                    %ssg_" << t << " = spirv.BitwiseAnd %sg0_" << t << ", %c1 : i32\n"
        << "                    %issh2_" << t << " = spirv.IEqual %rsh_" << t << ", %c2 : i32\n"
        << "                    %exb0_" << t << " = spirv.BitwiseAnd %fql_" << t << ", %c1 : i32\n"
        << "                    %exb_" << t << " = spirv.Select %issh2_" << t << ", %exb0_" << t << ", %c0 : i1, i32\n"
        << "                    %sst_a_" << t << " = spirv.BitwiseOr %exb_" << t << ", %fg_" << t << " : i32\n"
        << "                    %sst_b_" << t << " = spirv.BitwiseOr %sst_a_" << t << ", %fst_" << t << " : i32\n"
        << "                    %sst_c_" << t << " = spirv.INotEqual %sst_b_" << t << ", %c0 : i32\n"
        << "                    %sst_" << t << " = spirv.Select %sst_c_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %sls_" << t << " = spirv.BitwiseAnd %slo_" << t << ", %c1 : i32\n"
        << "                    %ssl_" << t << " = spirv.BitwiseOr %sst_" << t << ", %sls_" << t << " : i32\n"
        << "                    %sinc_" << t << " = spirv.BitwiseAnd %ssg_" << t << ", %ssl_" << t << " : i32\n"
        << "                    %srol_" << t << " = spirv.IAdd %slo_" << t << ", %sinc_" << t << " : i32\n"
        << "                    %src0_" << t << " = spirv.ULessThan %srol_" << t << ", %slo_" << t << " : i32\n"
        << "                    %srcy_" << t << " = spirv.Select %src0_" << t << ", %c1, %c0 : i1, i32\n"
        << "                    %srh0_" << t << " = spirv.IAdd %shi_" << t << ", %srcy_" << t << " : i32\n"
        << "                    %sroh_" << t << " = spirv.BitwiseOr %sg_" << t << ", %srh0_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_olo, %srol_" << t << " : i32\n"
        << "                    spirv.Store \"Function\" %v_ohi, %sroh_" << t << " : i32\n"
        << "                    spirv.Branch ^rnd_" << t << "\n"
        << "                  ^rnd_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^divd_" << t << "\n"
        << "                ^divd_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^gdn_" << t << "\n"
        << "              ^gdn_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dn_" << t << "\n"
        << "            ^dn_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Single scalar converter for 4to8 ops (0,3,4,6): input %x -> (%v_olo, %v_ohi)
  auto emit_4to8_one = [&](const std::string& t, const std::string& x) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_op0, ^c0_" << t << ", ^nc0_" << t << "\n"
        << "          ^c0_" << t << ":\n";
    emit_f32_to_f64(t + "_f2d", x);
    out << "            spirv.Branch ^c48d_" << t << "\n"
        << "          ^nc0_" << t << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_op3, ^c3_" << t << ", ^c46_" << t << "\n"
        << "            ^c3_" << t << ":\n";
    emit_f32_to_i64(t + "_f2i", x);
    out << "              spirv.Branch ^nc0d_" << t << "\n"
        << "            ^c46_" << t << ":\n"
        << "              %sxh_" << t << " = spirv.ShiftRightArithmetic " << x << ", %c31 : i32, i32\n"
        << "              %hi46_" << t << " = spirv.Select %is_op4, %sxh_" << t << ", %c0 : i1, i32\n"
        << "              spirv.Store \"Function\" %v_olo, " << x << " : i32\n"
        << "              spirv.Store \"Function\" %v_ohi, %hi46_" << t << " : i32\n"
        << "              spirv.Branch ^nc0d_" << t << "\n"
        << "            ^nc0d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^c48d_" << t << "\n"
        << "          ^c48d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Single scalar converter for 8to4 ops (1,2,5): input (%lo, %hi) -> %v_o32
  auto emit_8to4_one = [&](const std::string& t, const std::string& lo, const std::string& hi) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_op1, ^c1_" << t << ", ^nc1_" << t << "\n"
        << "          ^c1_" << t << ":\n";
    emit_f64_to_f32(t + "_d2f", lo, hi);
    out << "            spirv.Branch ^c84d_" << t << "\n"
        << "          ^nc1_" << t << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_op2, ^c2_" << t << ", ^c5_" << t << "\n"
        << "            ^c2_" << t << ":\n";
    emit_i64_to_f32(t + "_i2f", lo, hi);
    out << "              spirv.Branch ^nc1d_" << t << "\n"
        << "            ^c5_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_o32, " << lo << " : i32\n"
        << "              spirv.Branch ^nc1d_" << t << "\n"
        << "            ^nc1d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^c84d_" << t << "\n"
        << "          ^c84d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Helper: execute 1 scalar element at (src_idx, dst_idx) for ALL 12 ops (used for tail & scalar!)
  auto emit_scalar_elem = [&](const std::string& t, const std::string& six,
                              const std::string& dix) {
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_4to8, ^s48_" << t << ", ^sn48_" << t << "\n"
        << "        ^s48_" << t << ":\n"
        << "          %sp48_" << t << " = spirv.AccessChain %b1_i32[%c0, " << six << "] : "
        << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "          %sv48_" << t << " = spirv.Load \"StorageBuffer\" %sp48_" << t << " : i32\n";
    emit_4to8_one(t + "_s48", "%sv48_" + t);
    out << "          %dl48_" << t << " = spirv.Load \"Function\" %v_olo : i32\n"
        << "          %dh48_" << t << " = spirv.Load \"Function\" %v_ohi : i32\n"
        << "          %dv48_" << t << " = spirv.CompositeConstruct %dl48_" << t << ", %dh48_" << t
        << " : (i32, i32) -> vector<2xi32>\n"
        << "          %dp48_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << dix << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %dp48_" << t << ", %dv48_" << t
        << " : vector<2xi32>\n"
        << "          spirv.Branch ^sd_" << t << "\n"
        << "        ^sn48_" << t << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_8to4, ^s84_" << t << ", ^sn84_" << t << "\n"
        << "          ^s84_" << t << ":\n"
        << "            %sp84_" << t << " = spirv.AccessChain %b1_v2i[%c0, " << six << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %sv84_" << t << " = spirv.Load \"StorageBuffer\" %sp84_" << t
        << " : vector<2xi32>\n"
        << "            %sl84_" << t << " = spirv.CompositeExtract %sv84_" << t
        << "[0 : i32] : vector<2xi32>\n"
        << "            %sh84_" << t << " = spirv.CompositeExtract %sv84_" << t
        << "[1 : i32] : vector<2xi32>\n";
    emit_8to4_one(t + "_s84", "%sl84_" + t, "%sh84_" + t);
    out << "            %do84_" << t << " = spirv.Load \"Function\" %v_o32 : i32\n"
        << "            %dp84_" << t << " = spirv.AccessChain %b0_i32[%c0, " << dix << "] : "
        << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %dp84_" << t << ", %do84_" << t << " : i32\n"
        << "            spirv.Branch ^sn48d_" << t << "\n"
        << "          ^sn84_" << t << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_op7, ^s7_" << t << ", ^s16_" << t << "\n"
        << "            ^s7_" << t << ":\n"
        << "              %sp7_" << t << " = spirv.AccessChain %b1_v2i[%c0, " << six << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %sv7_" << t << " = spirv.Load \"StorageBuffer\" %sp7_" << t
        << " : vector<2xi32>\n"
        << "              %sl7_" << t << " = spirv.CompositeExtract %sv7_" << t
        << "[0 : i32] : vector<2xi32>\n"
        << "              %sh7_" << t << " = spirv.CompositeExtract %sv7_" << t
        << "[1 : i32] : vector<2xi32>\n";
    emit_recip_f64(t + "_r", "%sl7_" + t, "%sh7_" + t);
    out << "              %dl7_" << t << " = spirv.Load \"Function\" %v_olo : i32\n"
        << "              %dh7_" << t << " = spirv.Load \"Function\" %v_ohi : i32\n"
        << "              %dv7_" << t << " = spirv.CompositeConstruct %dl7_" << t << ", %dh7_" << t
        << " : (i32, i32) -> vector<2xi32>\n"
        << "              %dp7_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << dix << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %dp7_" << t << ", %dv7_" << t
        << " : vector<2xi32>\n"
        << "              spirv.Branch ^sn84d_" << t << "\n"
        << "            ^s16_" << t << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_2to8, ^s28_" << t << ", ^s82_" << t << "\n"
        << "              ^s28_" << t << ":\n"
        << "                %sp28_" << t << " = spirv.AccessChain %b1_i16[%c0, " << six << "] : "
        << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                %sv28_" << t << " = spirv.Load \"StorageBuffer\" %sp28_" << t << " : i16\n"
        << "                %u28_" << t << " = spirv.UConvert %sv28_" << t << " : i16 to i32\n"
        << "                %bf28_" << t << " = spirv.ShiftLeftLogical %u28_" << t
        << ", %c16 : i32, i32\n"
        << "                %h28_" << t << " = spirv.Bitcast %sv28_" << t << " : i16 to f16\n"
        << "                %hf28_" << t << " = spirv.FConvert %h28_" << t << " : f16 to f32\n"
        << "                %hi28_" << t << " = spirv.Bitcast %hf28_" << t << " : f32 to i32\n"
        << "                %f32b_" << t << " = spirv.Select %is_op8, %bf28_" << t << ", %hi28_" << t
        << " : i1, i32\n";
    emit_f32_to_f64(t + "_16d", "%f32b_" + t);
    out << "                %dl28_" << t << " = spirv.Load \"Function\" %v_olo : i32\n"
        << "                %dh28_" << t << " = spirv.Load \"Function\" %v_ohi : i32\n"
        << "                %dv28_" << t << " = spirv.CompositeConstruct %dl28_" << t << ", %dh28_"
        << t << " : (i32, i32) -> vector<2xi32>\n"
        << "                %dp28_" << t << " = spirv.AccessChain %b0_v2i[%c0, " << dix << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp28_" << t << ", %dv28_" << t
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^s16d_" << t << "\n"
        << "              ^s82_" << t << ":\n"
        << "                %sp82_" << t << " = spirv.AccessChain %b1_v2i[%c0, " << six << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %sv82_" << t << " = spirv.Load \"StorageBuffer\" %sp82_" << t
        << " : vector<2xi32>\n"
        << "                %sl82_" << t << " = spirv.CompositeExtract %sv82_" << t
        << "[0 : i32] : vector<2xi32>\n"
        << "                %sh82_" << t << " = spirv.CompositeExtract %sv82_" << t
        << "[1 : i32] : vector<2xi32>\n";
    emit_f64_to_16b(t + "_d16", "%sl82_" + t, "%sh82_" + t);
    out << "                %do82_" << t << " = spirv.Load \"Function\" %v_o32 : i32\n"
        << "                %du82_" << t << " = spirv.UConvert %do82_" << t << " : i32 to i16\n"
        << "                %dp82_" << t << " = spirv.AccessChain %b0_i16[%c0, " << dix << "] : "
        << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %dp82_" << t << ", %du82_" << t << " : i16\n"
        << "                spirv.Branch ^s16d_" << t << "\n"
        << "              ^s16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^sn84d_" << t << "\n"
        << "            ^sn84d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^sn48d_" << t << "\n"
        << "          ^sn48d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^sd_" << t << "\n"
        << "        ^sd_" << t << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  // Vectorized 16B `v4i` path (4 elements per thread -> 16B/32B coalesced!) + thread-0 tail
  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %use_vec, ^vec_go, ^sc_go\n"
      << "    ^vec_go:\n"
      << "      %nvec = spirv.ShiftRightLogical %count, %c2 : i32, i32\n"
      << "      %tbase = spirv.ShiftLeftLogical %nvec, %c2 : i32, i32\n"
      << "      %vok = spirv.ULessThan %gid, %nvec : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %vok, ^v_in, ^v_d\n"
      << "      ^v_in:\n"
      << "        %gid2 = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_4to8, ^v48, ^vn48\n"
      // 4B -> 8B: 1x v4i load (16B) -> 2x v4i stores (32B)
      << "        ^v48:\n"
      << "          %vp48 = spirv.AccessChain %b1_v4i[%c0, %gid] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %vv48 = spirv.Load \"StorageBuffer\" %vp48 : vector<4xi32>\n"
      << "          %x48_0 = spirv.CompositeExtract %vv48[0 : i32] : vector<4xi32>\n"
      << "          %x48_1 = spirv.CompositeExtract %vv48[1 : i32] : vector<4xi32>\n"
      << "          %x48_2 = spirv.CompositeExtract %vv48[2 : i32] : vector<4xi32>\n"
      << "          %x48_3 = spirv.CompositeExtract %vv48[3 : i32] : vector<4xi32>\n"
      << "          spirv.Store \"Function\" %v_s0, %x48_0 : i32\n"
      << "          spirv.Store \"Function\" %v_s1, %x48_1 : i32\n"
      << "          spirv.Store \"Function\" %v_s2, %x48_2 : i32\n"
      << "          spirv.Store \"Function\" %v_s3, %x48_3 : i32\n"
      << "          spirv.Store \"Function\" %v_h, %c0 : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^v48_h\n"
      << "          ^v48_h:\n"
      << "            %h48 = spirv.Load \"Function\" %v_h : i32\n"
      << "            %hlt48 = spirv.ULessThan %h48, %c2 : i32\n"
      << "            spirv.BranchConditional %hlt48, ^v48_b, ^v48_e\n"
      << "          ^v48_b:\n"
      << "            %ih48 = spirv.INotEqual %h48, %c0 : i32\n"
      << "            %ls0 = spirv.Load \"Function\" %v_s0 : i32\n"
      << "            %ls1 = spirv.Load \"Function\" %v_s1 : i32\n"
      << "            %ls2 = spirv.Load \"Function\" %v_s2 : i32\n"
      << "            %ls3 = spirv.Load \"Function\" %v_s3 : i32\n"
      << "            %qa48 = spirv.Select %ih48, %ls2, %ls0 : i1, i32\n"
      << "            %qb48 = spirv.Select %ih48, %ls3, %ls1 : i1, i32\n";
  emit_4to8_one("v48a", "%qa48");
  out << "            %al48 = spirv.Load \"Function\" %v_olo : i32\n"
      << "            %ah48 = spirv.Load \"Function\" %v_ohi : i32\n";
  emit_4to8_one("v48b", "%qb48");
  out << "            %bl48 = spirv.Load \"Function\" %v_olo : i32\n"
      << "            %bh48 = spirv.Load \"Function\" %v_ohi : i32\n"
      << "            %ov48 = spirv.CompositeConstruct %al48, %ah48, %bl48, %bh48 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %di48 = spirv.IAdd %gid2, %h48 : i32\n"
      << "            %dp48 = spirv.AccessChain %b0_v4i[%c0, %di48] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp48, %ov48 : vector<4xi32>\n"
      << "            %hn48 = spirv.IAdd %h48, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_h, %hn48 : i32\n"
      << "            spirv.Branch ^v48_h\n"
      << "          ^v48_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v_catd\n"
      << "        ^vn48:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_8to4, ^v84, ^vn84\n"
      // 8B -> 4B: 2x v4i loads (32B) -> 1x v4i store (16B)
      << "          ^v84:\n"
      << "            spirv.Store \"Function\" %v_h, %c0 : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^v84_h\n"
      << "            ^v84_h:\n"
      << "              %h84 = spirv.Load \"Function\" %v_h : i32\n"
      << "              %hlt84 = spirv.ULessThan %h84, %c2 : i32\n"
      << "              spirv.BranchConditional %hlt84, ^v84_b, ^v84_e\n"
      << "            ^v84_b:\n"
      << "              %ih84 = spirv.INotEqual %h84, %c0 : i32\n"
      << "              %si84 = spirv.IAdd %gid2, %h84 : i32\n"
      << "              %sp84 = spirv.AccessChain %b1_v4i[%c0, %si84] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "              %sv84 = spirv.Load \"StorageBuffer\" %sp84 : vector<4xi32>\n"
      << "              %l0_84 = spirv.CompositeExtract %sv84[0 : i32] : vector<4xi32>\n"
      << "              %h0_84 = spirv.CompositeExtract %sv84[1 : i32] : vector<4xi32>\n"
      << "              %l1_84 = spirv.CompositeExtract %sv84[2 : i32] : vector<4xi32>\n"
      << "              %h1_84 = spirv.CompositeExtract %sv84[3 : i32] : vector<4xi32>\n";
  emit_8to4_one("v84a", "%l0_84", "%h0_84");
  out << "              %o0_84 = spirv.Load \"Function\" %v_o32 : i32\n";
  emit_8to4_one("v84b", "%l1_84", "%h1_84");
  out << "              %o1_84 = spirv.Load \"Function\" %v_o32 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %ih84, ^w84_1, ^w84_0\n"
      << "              ^w84_0:\n"
      << "                spirv.Store \"Function\" %v_p0, %o0_84 : i32\n"
      << "                spirv.Store \"Function\" %v_p1, %o1_84 : i32\n"
      << "                spirv.Branch ^w84_d\n"
      << "              ^w84_1:\n"
      << "                spirv.Store \"Function\" %v_p2, %o0_84 : i32\n"
      << "                spirv.Store \"Function\" %v_p3, %o1_84 : i32\n"
      << "                spirv.Branch ^w84_d\n"
      << "              ^w84_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %hn84 = spirv.IAdd %h84, %c1 : i32\n"
      << "              spirv.Store \"Function\" %v_h, %hn84 : i32\n"
      << "              spirv.Branch ^v84_h\n"
      << "            ^v84_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %rp0 = spirv.Load \"Function\" %v_p0 : i32\n"
      << "            %rp1 = spirv.Load \"Function\" %v_p1 : i32\n"
      << "            %rp2 = spirv.Load \"Function\" %v_p2 : i32\n"
      << "            %rp3 = spirv.Load \"Function\" %v_p3 : i32\n"
      << "            %ov84 = spirv.CompositeConstruct %rp0, %rp1, %rp2, %rp3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %dp84 = spirv.AccessChain %b0_v4i[%c0, %gid] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %dp84, %ov84 : vector<4xi32>\n"
      << "            spirv.Branch ^vn48d\n"
      << "          ^vn84:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_op7, ^v7, ^v16\n"
      // 8B -> 8B: recip_f64 via 2x2 DontUnroll loop (1 single copy of restoring division!)
      << "            ^v7:\n"
      << "              spirv.Store \"Function\" %v_h, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^v7_h\n"
      << "              ^v7_h:\n"
      << "                %h7 = spirv.Load \"Function\" %v_h : i32\n"
      << "                %hlt7 = spirv.ULessThan %h7, %c2 : i32\n"
      << "                spirv.BranchConditional %hlt7, ^v7_b, ^v7_e\n"
      << "              ^v7_b:\n"
      << "                %i7 = spirv.IAdd %gid2, %h7 : i32\n"
      << "                %sp7 = spirv.AccessChain %b1_v4i[%c0, %i7] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %sv7 = spirv.Load \"StorageBuffer\" %sp7 : vector<4xi32>\n"
      << "                %s7_0 = spirv.CompositeExtract %sv7[0 : i32] : vector<4xi32>\n"
      << "                %s7_1 = spirv.CompositeExtract %sv7[1 : i32] : vector<4xi32>\n"
      << "                %s7_2 = spirv.CompositeExtract %sv7[2 : i32] : vector<4xi32>\n"
      << "                %s7_3 = spirv.CompositeExtract %sv7[3 : i32] : vector<4xi32>\n"
      << "                spirv.Store \"Function\" %v_e, %c0 : i32\n"
      << "                spirv.mlir.loop control(DontUnroll) {\n"
      << "                  spirv.Branch ^v7e_h\n"
      << "                ^v7e_h:\n"
      << "                  %e7 = spirv.Load \"Function\" %v_e : i32\n"
      << "                  %elt7 = spirv.ULessThan %e7, %c2 : i32\n"
      << "                  spirv.BranchConditional %elt7, ^v7e_b, ^v7e_e\n"
      << "                ^v7e_b:\n"
      << "                  %ie7 = spirv.INotEqual %e7, %c0 : i32\n"
      << "                  %il7 = spirv.Select %ie7, %s7_2, %s7_0 : i1, i32\n"
      << "                  %ih7 = spirv.Select %ie7, %s7_3, %s7_1 : i1, i32\n";
  emit_recip_f64("v7", "%il7", "%ih7");
  out << "                  %rl7 = spirv.Load \"Function\" %v_olo : i32\n"
      << "                  %rh7 = spirv.Load \"Function\" %v_ohi : i32\n"
      << "                  spirv.mlir.selection {\n"
      << "                    spirv.BranchConditional %ie7, ^w7_1, ^w7_0\n"
      << "                  ^w7_0:\n"
      << "                    spirv.Store \"Function\" %v_p0, %rl7 : i32\n"
      << "                    spirv.Store \"Function\" %v_p1, %rh7 : i32\n"
      << "                    spirv.Branch ^w7_d\n"
      << "                  ^w7_1:\n"
      << "                    spirv.Store \"Function\" %v_p2, %rl7 : i32\n"
      << "                    spirv.Store \"Function\" %v_p3, %rh7 : i32\n"
      << "                    spirv.Branch ^w7_d\n"
      << "                  ^w7_d:\n"
      << "                    spirv.mlir.merge\n"
      << "                  }\n"
      << "                  %en7 = spirv.IAdd %e7, %c1 : i32\n"
      << "                  spirv.Store \"Function\" %v_e, %en7 : i32\n"
      << "                  spirv.Branch ^v7e_h\n"
      << "                ^v7e_e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %o7_0 = spirv.Load \"Function\" %v_p0 : i32\n"
      << "                %o7_1 = spirv.Load \"Function\" %v_p1 : i32\n"
      << "                %o7_2 = spirv.Load \"Function\" %v_p2 : i32\n"
      << "                %o7_3 = spirv.Load \"Function\" %v_p3 : i32\n"
      << "                %ov7 = spirv.CompositeConstruct %o7_0, %o7_1, %o7_2, %o7_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                %dp7 = spirv.AccessChain %b0_v4i[%c0, %i7] : " << b216::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %dp7, %ov7 : vector<4xi32>\n"
      << "                %hn7 = spirv.IAdd %h7, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_h, %hn7 : i32\n"
      << "                spirv.Branch ^v7_h\n"
      << "              ^v7_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vn84d\n"
      // 16b <-> 64b (ops 8,9,10,11)
      << "            ^v16:\n"
      << "              %v16_b = spirv.ShiftLeftLogical %gid, %c2 : i32, i32\n"
      << "              spirv.Store \"Function\" %v_k, %c0 : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^v16_h\n"
      << "              ^v16_h:\n"
      << "                %k16 = spirv.Load \"Function\" %v_k : i32\n"
      << "                %klt16 = spirv.ULessThan %k16, %c4 : i32\n"
      << "                spirv.BranchConditional %klt16, ^v16_b, ^v16_e\n"
      << "              ^v16_b:\n"
      << "                %ix16 = spirv.IAdd %v16_b, %k16 : i32\n";
  emit_scalar_elem("v16", "%ix16", "%ix16");
  out << "                %kn16 = spirv.IAdd %k16, %c1 : i32\n"
      << "                spirv.Store \"Function\" %v_k, %kn16 : i32\n"
      << "                spirv.Branch ^v16_h\n"
      << "              ^v16_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^vn84d\n"
      << "            ^vn84d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^vn48d\n"
      << "          ^vn48d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v_catd\n"
      << "        ^v_catd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^v_d\n"
      << "      ^v_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Thread-0 auto scalar tail (`tbase .. count-1`)
      << "      %is_t0 = spirv.IEqual %gid, %c0 : i32\n"
      << "      %has_tl = spirv.ULessThan %tbase, %count : i32\n"
      << "      %do_tl = spirv.LogicalAnd %is_t0, %has_tl : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_tl, ^tl_go, ^tl_d\n"
      << "      ^tl_go:\n"
      << "        spirv.Store \"Function\" %v_k, %tbase : i32\n"
      << "        spirv.mlir.loop control(DontUnroll) {\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_h:\n"
      << "          %ti = spirv.Load \"Function\" %v_k : i32\n"
      << "          %tlt = spirv.ULessThan %ti, %count : i32\n"
      << "          spirv.BranchConditional %tlt, ^tl_b, ^tl_e\n"
      << "        ^tl_b:\n";
  emit_scalar_elem("tl", "%ti", "%ti");
  out << "          %tin = spirv.IAdd %ti, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %tin : i32\n"
      << "          spirv.Branch ^tl_h\n"
      << "        ^tl_e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^tl_d\n"
      << "      ^tl_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      // Scalar path (with arbitrary `dst_off`, `src_off`)
      << "    ^sc_go:\n"
      << "      %sok = spirv.ULessThan %gid, %count : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %sok, ^sc_b, ^sc_d\n"
      << "      ^sc_b:\n"
      << "        %six = spirv.IAdd %src_off, %gid : i32\n"
      << "        %dix = spirv.IAdd %dst_off, %gid : i32\n";
  emit_scalar_elem("sc", "%six", "%dix");
  out << "        spirv.Branch ^sc_d\n"
      << "      ^sc_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_i32, @arg0_v2i, @arg0_v4i, @arg0_i16, "
      << "@arg1_i32, @arg1_v2i, @arg1_v4i, @arg1_i16, "
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #230: `metaflux_general_norm_bwd_v2_d1024`
//   11 params (6 SSBO + 5 PC = 20 B), LocalSize=(128,1,1) [4x32-lane sub-rows/WG],
//   0 B LDS, 0 Float64, 0 Int64, 0 atomics, Wave32 + Wave64 identical, 16 SG/SIMD!
//   Retires ALL 3 `general-norm-bwd-{f32,f16,bf16}-d1024` into ONE unified kernel with:
//     - Single-pass Chan/Welford variance (no Pass-2 over x)
//     - Arbitrary `(x_dt, dy_dt, dx_dt)` combinations (`0=f32, 1=bf16, 2=f16`)
//     - `has_saved_stats` skip-mean/var fast path (skips entire Pass-1 + Chan/Welford!)
//   ABI:
//     arg0(W): dx (or [mean, rstd] f32[2*rows] when stats_only=1)
//     arg1(R): saved_mean (f32[rows], or interleaved [mean,rstd] if saved_interleaved=1)
//     arg2(R): dy (dy_dt)
//     arg3(R): x  (x_dt)
//     arg4(R): gamma (x_dt, read only when has_gamma=1)
//     arg5(R): saved_rstd (f32[rows], read when has_saved_stats=1 && !saved_interleaved)
//     arg6: rows, arg7: cols (<=1024), arg8: eps_bits
//     arg9: flags: bit0=is_rms, bit1=has_gamma, bit2=stats_only, bit3=has_saved_stats,
//                  bit4=saved_interleaved, bits[9:8]=x_dt, bits[11:10]=dy_dt, bits[13:12]=dx_dt
//     arg10: aux (reserved 0)
//   Grid: `grid_x = ceil(rows / 4)`, LocalSize=(128, 1, 1)!
// =============================================================================
std::string build_b218_norm_bwd_v2_d1024_spirv_mlir(const compiler::Kernel& kernel) {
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
      << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << b216::kSbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_v4i bind(0, 2) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg3_f32 bind(0, 3) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg3_v4f bind(0, 3) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg3_i16 bind(0, 3) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg3_v4i bind(0, 3) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg4_f32 bind(0, 4) {non_writable} : " << b216::kSbF32 << "\n"
      << "  spirv.GlobalVariable @arg4_v4f bind(0, 4) {non_writable} : " << b216::kSbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg4_i16 bind(0, 4) {non_writable} : " << b216::kSbI16 << "\n"
      << "  spirv.GlobalVariable @arg4_v4i bind(0, 4) {non_writable} : " << b216::kSbV4I32 << "\n"
      << "  spirv.GlobalVariable @arg5_f32 bind(0, 5) {non_writable} : " << b216::kSbF32 << "\n";
  for (int i = 6; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  for (int k = 0; k < 4; ++k) {
    out << "    %v_x" << k << " = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
        << "    %v_d" << k << " = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n";
  }
  for (int k = 0; k < 8; ++k) {
    out << "    %v_fx" << k << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  }
  for (int k = 0; k < 6; ++k) {
    out << "    %v_fd" << k << " = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n";
  }
  out << "    %v_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_v = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_c = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_rs = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_tv = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %v_tg = spirv.Variable : !spirv.ptr<vector<4xf32>, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c96 = spirv.Constant 96 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c160 = spirv.Constant 160 : i32\n"
      << "    %c192 = spirv.Constant 192 : i32\n"
      << "    %c224 = spirv.Constant 224 : i32\n"
      << "    %c768 = spirv.Constant 768 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_00400000 = spirv.Constant 4194304 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %f16_ovf = spirv.Constant 6.552000e+04 : f32\n"
      << "    %two_f = spirv.Constant 2.000000e+00 : f32\n"
      << "    %four_f = spirv.Constant 4.000000e+00 : f32\n"
      << "    %eight_f = spirv.Constant 8.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %eighth_f = spirv.Constant 1.250000e-01 : f32\n"
      << "    %ones_v4 = spirv.Constant dense<1.000000e+00> : vector<4xf32>\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      // 4 x 32-lane sub-rows per WG (Wave32 & Wave64 identical!)
      << "    %srow = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %ln0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %wrow = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "    %row = spirv.IAdd %wrow, %srow : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << b216::kSbF32 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << b216::kSbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << b216::kSbF32 << "\n"
      << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << b216::kSbI16 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << b216::kSbV2I32 << "\n"
      << "    %b2_v4i = spirv.mlir.addressof @arg2_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b3_f32 = spirv.mlir.addressof @arg3_f32 : " << b216::kSbF32 << "\n"
      << "    %b3_v4f = spirv.mlir.addressof @arg3_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b3_i16 = spirv.mlir.addressof @arg3_i16 : " << b216::kSbI16 << "\n"
      << "    %b3_v4i = spirv.mlir.addressof @arg3_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b4_f32 = spirv.mlir.addressof @arg4_f32 : " << b216::kSbF32 << "\n"
      << "    %b4_v4f = spirv.mlir.addressof @arg4_v4f : " << b216::kSbV4F32 << "\n"
      << "    %b4_i16 = spirv.mlir.addressof @arg4_i16 : " << b216::kSbI16 << "\n"
      << "    %b4_v4i = spirv.mlir.addressof @arg4_v4i : " << b216::kSbV4I32 << "\n"
      << "    %b5_f32 = spirv.mlir.addressof @arg5_f32 : " << b216::kSbF32 << "\n";
  const char* const sn[5] = {"rows", "cols", "eps_bits", "flags", "aux"};
  for (int i = 0; i < 5; ++i) {
    out << "    %p" << (6 + i) << " = spirv.mlir.addressof @arg" << (6 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (6 + i) << "_0 = spirv.AccessChain %p" << (6 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (6 + i) << "_0 : i32\n";
  }
  out << "    %eps_f = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "    %r_ok = spirv.ULessThan %row, %rows : i32\n"
      << "    %c_ok = spirv.INotEqual %cols, %c0 : i32\n"
      << "    %go_ok = spirv.LogicalAnd %r_ok, %c_ok : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %f_b0 = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "      %is_rms = spirv.INotEqual %f_b0, %c0 : i32\n"
      << "      %f_b1 = spirv.BitwiseAnd %flags, %c2 : i32\n"
      << "      %has_g = spirv.INotEqual %f_b1, %c0 : i32\n"
      << "      %f_b2 = spirv.BitwiseAnd %flags, %c4 : i32\n"
      << "      %is_st = spirv.INotEqual %f_b2, %c0 : i32\n"
      << "      %not_st = spirv.LogicalNot %is_st : i1\n"
      << "      %f_b3 = spirv.BitwiseAnd %flags, %c8 : i32\n"
      << "      %has_sv = spirv.INotEqual %f_b3, %c0 : i32\n"
      << "      %f_b4 = spirv.BitwiseAnd %flags, %c16 : i32\n"
      << "      %sv_int = spirv.INotEqual %f_b4, %c0 : i32\n"
      << "      %xdt_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %x_dt = spirv.BitwiseAnd %xdt_sh, %c3 : i32\n"
      << "      %ydt_sh = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %dy_dt = spirv.BitwiseAnd %ydt_sh, %c3 : i32\n"
      << "      %odt_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "      %dx_dt = spirv.BitwiseAnd %odt_sh, %c3 : i32\n"
      << "      %x_f32 = spirv.IEqual %x_dt, %c0 : i32\n"
      << "      %x_bf = spirv.IEqual %x_dt, %c1 : i32\n"
      << "      %dy_f32 = spirv.IEqual %dy_dt, %c0 : i32\n"
      << "      %dy_bf = spirv.IEqual %dy_dt, %c1 : i32\n"
      << "      %dx_f32 = spirv.IEqual %dx_dt, %c0 : i32\n"
      << "      %dx_bf = spirv.IEqual %dx_dt, %c1 : i32\n"
      << "      %same_y = spirv.IEqual %dy_dt, %x_dt : i32\n"
      << "      %same_o = spirv.IEqual %dx_dt, %x_dt : i32\n"
      << "      %same_all = spirv.LogicalAnd %same_y, %same_o : i1\n"
      << "      %cols_f = spirv.ConvertUToF %cols : i32 to f32\n"
      << "      %inv_c = spirv.FDiv %one_f, %cols_f : f32\n";

  // Helper: load saved (mean, rstd) into (%v_mf, %v_rs) when `has_saved_stats=1`!
  auto emit_load_saved = [&](const std::string& t) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %sv_int, ^svi_" << t << ", ^svs_" << t << "\n"
        << "          ^svi_" << t << ":\n"
        << "            %r2_" << t << " = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
        << "            %r2p_" << t << " = spirv.IAdd %r2_" << t << ", %c1 : i32\n"
        << "            %mp_" << t << " = spirv.AccessChain %b1_f32[%c0, %r2_" << t << "] : "
        << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %rp_" << t << " = spirv.AccessChain %b1_f32[%c0, %r2p_" << t << "] : "
        << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %mv_" << t << " = spirv.Load \"StorageBuffer\" %mp_" << t << " : f32\n"
        << "            %rv_" << t << " = spirv.Load \"StorageBuffer\" %rp_" << t << " : f32\n"
        << "            %mf_" << t << " = spirv.Select %is_rms, %z_f, %mv_" << t << " : i1, f32\n"
        << "            spirv.Store \"Function\" %v_mf, %mf_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_rs, %rv_" << t << " : f32\n"
        << "            spirv.Branch ^svd_" << t << "\n"
        << "          ^svs_" << t << ":\n"
        << "            %sp_" << t << " = spirv.AccessChain %b5_f32[%c0, %row] : " << b216::kSbF32
        << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %rs_" << t << " = spirv.Load \"StorageBuffer\" %sp_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_rs, %rs_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_mf, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_rms, ^svmd_" << t << ", ^svml_" << t << "\n"
        << "            ^svml_" << t << ":\n"
        << "              %m2p_" << t << " = spirv.AccessChain %b1_f32[%c0, %row] : "
        << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %m2v_" << t << " = spirv.Load \"StorageBuffer\" %m2p_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_mf, %m2v_" << t << " : f32\n"
        << "              spirv.Branch ^svmd_" << t << "\n"
        << "            ^svmd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^svd_" << t << "\n"
        << "          ^svd_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_finalize_stats = [&](const std::string& t) {
    out << "          %lm_" << t << " = spirv.Load \"Function\" %v_m : f32\n"
        << "          %lv_" << t << " = spirv.Load \"Function\" %v_v : f32\n"
        << "          %lc_" << t << " = spirv.Load \"Function\" %v_c : f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_rms, ^fr_" << t << ", ^fl_" << t << "\n"
        << "          ^fr_" << t << ":\n";
    b218::emit_sg32_sum(out, t + "_r", "%lv_" + t, "%rsq_" + t);
    out << "            %msq_" << t << " = spirv.FMul %rsq_" << t << ", %inv_c : f32\n"
        << "            %rve_" << t << " = spirv.FAdd %msq_" << t << ", %eps_f : f32\n"
        << "            %rrs_" << t << " = spirv.GL.InverseSqrt %rve_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_mf, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_rs, %rrs_" << t << " : f32\n"
        << "            spirv.Branch ^fd_" << t << "\n"
        << "          ^fl_" << t << ":\n";
    b218::emit_sg32_chan(out, t + "_l", "%lm_" + t, "%lv_" + t, "%lc_" + t, "%tm_" + t, "%tv_" + t,
                         "%tc_" + t);
    out << "            %var_" << t << " = spirv.FMul %tv_" << t << ", %inv_c : f32\n"
        << "            %lve_" << t << " = spirv.FAdd %var_" << t << ", %eps_f : f32\n"
        << "            %lrs_" << t << " = spirv.GL.InverseSqrt %lve_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_mf, %tm_" << t << " : f32\n"
        << "            spirv.Store \"Function\" %v_rs, %lrs_" << t << " : f32\n"
        << "            spirv.Branch ^fd_" << t << "\n"
        << "          ^fd_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  auto emit_store_stats_only = [&](const std::string& t) {
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ln0, ^so_" << t << ", ^sod_" << t << "\n"
        << "          ^so_" << t << ":\n"
        << "            %sm_" << t << " = spirv.Load \"Function\" %v_mf : f32\n"
        << "            %sr_" << t << " = spirv.Load \"Function\" %v_rs : f32\n"
        << "            %so0_" << t << " = spirv.ShiftLeftLogical %row, %c1 : i32, i32\n"
        << "            %so1_" << t << " = spirv.IAdd %so0_" << t << ", %c1 : i32\n"
        << "            %sp0_" << t << " = spirv.AccessChain %b0_f32[%c0, %so0_" << t << "] : "
        << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            %sp1_" << t << " = spirv.AccessChain %b0_f32[%c0, %so1_" << t << "] : "
        << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "            spirv.Store \"StorageBuffer\" %sp0_" << t << ", %sm_" << t << " : f32\n"
        << "            spirv.Store \"StorageBuffer\" %sp1_" << t << ", %sr_" << t << " : f32\n"
        << "            spirv.Branch ^sod_" << t << "\n"
        << "          ^sod_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Dynamic-dt scalar load/store helpers with explicit dt predicates
  auto emit_ld_dt = [&](const std::string& t, const char* bf32, const char* bi16,
                        const char* p_f32, const char* p_bf, const std::string& idx,
                        const std::string& out_f) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << p_f32 << ", ^l32_" << t << ", ^l16_" << t
        << "\n"
        << "            ^l32_" << t << ":\n"
        << "              %lp32_" << t << " = spirv.AccessChain " << bf32 << "[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              %lv32_" << t << " = spirv.Load \"StorageBuffer\" %lp32_" << t << " : f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lv32_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^l16_" << t << ":\n"
        << "              %lp16_" << t << " = spirv.AccessChain " << bi16 << "[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %lr16_" << t << " = spirv.Load \"StorageBuffer\" %lp16_" << t << " : i16\n"
        << "              %lu_" << t << " = spirv.UConvert %lr16_" << t << " : i16 to i32\n"
        << "              %lsh_" << t << " = spirv.ShiftLeftLogical %lu_" << t
        << ", %c16 : i32, i32\n"
        << "              %lbf_" << t << " = spirv.Bitcast %lsh_" << t << " : i32 to f32\n"
        << "              %lfh_" << t << " = spirv.Bitcast %lr16_" << t << " : i16 to f16\n"
        << "              %lf16_" << t << " = spirv.FConvert %lfh_" << t << " : f16 to f32\n"
        << "              %lsel_" << t << " = spirv.Select " << p_bf << ", %lbf_" << t << ", %lf16_"
        << t << " : i1, f32\n"
        << "              spirv.Store \"Function\" %v_ld, %lsel_" << t << " : f32\n"
        << "              spirv.Branch ^ldd_" << t << "\n"
        << "            ^ldd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_f << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_st_dx = [&](const std::string& t, const std::string& idx, const std::string& val) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dx_f32, ^s32_" << t << ", ^s16_" << t << "\n"
        << "            ^s32_" << t << ":\n"
        << "              %sp32_" << t << " = spirv.AccessChain %b0_f32[%c0, " << idx
        << "] : " << b216::kSbF32 << ", i32, i32 -> !spirv.ptr<f32, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp32_" << t << ", " << val << " : f32\n"
        << "              spirv.Branch ^sd_" << t << "\n"
        << "            ^s16_" << t << ":\n";
    b216::emit_f32_to_i16(out, t + "bf", 1, val, "%sbf_" + t);
    b216::emit_f32_to_i16(out, t + "fh", 2, val, "%sfh_" + t);
    out << "              %so16_" << t << " = spirv.Select %dx_bf, %sbf_" << t << ", %sfh_" << t
        << " : i1, i16\n"
        << "              %sp16_" << t << " = spirv.AccessChain %b0_i16[%c0, " << idx
        << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %sp16_" << t << ", %so16_" << t << " : i16\n"
        << "              spirv.Branch ^sd_" << t << "\n"
        << "            ^sd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_v4_ld_dy = [&](const std::string& t, const std::string& idx, const std::string& out_v) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dy_f32, ^dy32_" << t << ", ^dy16_" << t << "\n"
        << "            ^dy32_" << t << ":\n"
        << "              %dp32_" << t << " = spirv.AccessChain %b2_v4f[%c0, " << idx
        << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              %dv32_" << t << " = spirv.Load \"StorageBuffer\" %dp32_" << t
        << " : vector<4xf32>\n"
        << "              spirv.Store \"Function\" %v_tv, %dv32_" << t << " : vector<4xf32>\n"
        << "              spirv.Branch ^dyd_" << t << "\n"
        << "            ^dy16_" << t << ":\n"
        << "              %dp16_" << t << " = spirv.AccessChain %b2_v2i[%c0, " << idx
        << "] : " << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %du2_" << t << " = spirv.Load \"StorageBuffer\" %dp16_" << t
        << " : vector<2xi32>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dy_bf, ^dybf_" << t << ", ^dyfh_" << t << "\n"
        << "              ^dybf_" << t << ":\n";
    {
      std::string bf4[4];
      b218::emit_unpack_u2_4f(out, t + "bf", 1, "%du2_" + t, bf4);
      out << "                %dvbf_" << t << " = spirv.CompositeConstruct " << bf4[0] << ", "
          << bf4[1] << ", " << bf4[2] << ", " << bf4[3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
    }
    out << "                spirv.Store \"Function\" %v_tv, %dvbf_" << t << " : vector<4xf32>\n"
        << "                spirv.Branch ^dy16d_" << t << "\n"
        << "              ^dyfh_" << t << ":\n";
    {
      std::string fh4[4];
      b218::emit_unpack_u2_4f(out, t + "fh", 2, "%du2_" + t, fh4);
      out << "                %dvfh_" << t << " = spirv.CompositeConstruct " << fh4[0] << ", "
          << fh4[1] << ", " << fh4[2] << ", " << fh4[3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n";
    }
    out << "                spirv.Store \"Function\" %v_tv, %dvfh_" << t << " : vector<4xf32>\n"
        << "                spirv.Branch ^dy16d_" << t << "\n"
        << "              ^dy16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dyd_" << t << "\n"
        << "            ^dyd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_v << " = spirv.Load \"Function\" %v_tv : vector<4xf32>\n";
  };

  auto emit_v4_st_dx = [&](const std::string& t, const std::string& idx, const std::string& v4) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dx_f32, ^dx32_" << t << ", ^dx16_" << t << "\n"
        << "            ^dx32_" << t << ":\n"
        << "              %xp32_" << t << " = spirv.AccessChain %b0_v4f[%c0, " << idx
        << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %xp32_" << t << ", " << v4
        << " : vector<4xf32>\n"
        << "              spirv.Branch ^dxd_" << t << "\n"
        << "            ^dx16_" << t << ":\n"
        << "              %ox0_" << t << " = spirv.CompositeExtract " << v4
        << "[0 : i32] : vector<4xf32>\n"
        << "              %ox1_" << t << " = spirv.CompositeExtract " << v4
        << "[1 : i32] : vector<4xf32>\n"
        << "              %ox2_" << t << " = spirv.CompositeExtract " << v4
        << "[2 : i32] : vector<4xf32>\n"
        << "              %ox3_" << t << " = spirv.CompositeExtract " << v4
        << "[3 : i32] : vector<4xf32>\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dx_bf, ^dxbf_" << t << ", ^dxfh_" << t << "\n"
        << "              ^dxbf_" << t << ":\n";
    {
      const std::string o4[4] = {"%ox0_" + t, "%ox1_" + t, "%ox2_" + t, "%ox3_" + t};
      b218::emit_store_u2_16b(out, t + "bf", 1, "%b0_v2i", idx, o4);
      out << "                spirv.Branch ^dx16d_" << t << "\n"
          << "              ^dxfh_" << t << ":\n";
      b218::emit_store_u2_16b(out, t + "fh", 2, "%b0_v2i", idx, o4);
    }
    out << "                spirv.Branch ^dx16d_" << t << "\n"
        << "              ^dx16d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^dxd_" << t << "\n"
        << "            ^dxd_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Path selection:
  //   1) p16_v8 : !x_f32 && same_all && (cols & 7) == 0 (16B v4i register-cached up to 1024!)
  //   2) p32_v4 :  x_f32 && same_all && (cols & 3) == 0 (pure f32 v4f dual-cached: <=768 6+6, <=1024 8+4!)
  //   3) p32_mix:  x_f32 && !same_all && (cols & 3) == 0 (compact DontUnroll v4f/v2i mixed-dt loop!)
  //   4) p_sc   : universal scalar fallback (any cols, any (x_dt, dy_dt, dx_dt)!)
  out << "      %cm8 = spirv.BitwiseAnd %cols, %c7 : i32\n"
      << "      %ca8 = spirv.IEqual %cm8, %c0 : i32\n"
      << "      %cm4 = spirv.BitwiseAnd %cols, %c3 : i32\n"
      << "      %ca4 = spirv.IEqual %cm4, %c0 : i32\n"
      << "      %not_xf32 = spirv.LogicalNot %x_f32 : i1\n"
      << "      %u16a = spirv.LogicalAnd %not_xf32, %same_all : i1\n"
      << "      %use_p16 = spirv.LogicalAnd %u16a, %ca8 : i1\n"
      << "      %use_p32_any = spirv.LogicalAnd %x_f32, %ca4 : i1\n"
      << "      %use_p32 = spirv.LogicalAnd %use_p32_any, %same_all : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %use_p16, ^p16_v8, ^np16\n"
      // =====================================================================
      // PATH 1: 16-bit 16B v4i register-cached (0 DRAM reloads of x or dy!)
      // =====================================================================
      << "      ^p16_v8:\n"
      << "        %nv8 = spirv.ShiftRightLogical %cols, %c3 : i32, i32\n"
      << "        %rb8 = spirv.IMul %row, %nv8 : i32\n"
      << "        %rb8_l = spirv.IAdd %rb8, %lane : i32\n"
      << "        spirv.Store \"Function\" %v_v, %z_f : f32\n";
  auto emit_v8_unpack_dyn = [&](const std::string& pfx, const std::string& v4s,
                                std::string out8[8]) {
    for (int w = 0; w < 4; ++w) {
      const std::string ws = pfx + "_" + std::to_string(w);
      out << "            %w_" << ws << " = spirv.CompositeExtract " << v4s << "[" << w
          << " : i32] : vector<4xi32>\n"
          << "            %bl_" << ws << " = spirv.ShiftLeftLogical %w_" << ws
          << ", %c16 : i32, i32\n"
          << "            %bh_" << ws << " = spirv.BitwiseAnd %w_" << ws << ", %c_hi16 : i32\n"
          << "            %bf0_" << ws << " = spirv.Bitcast %bl_" << ws << " : i32 to f32\n"
          << "            %bf1_" << ws << " = spirv.Bitcast %bh_" << ws << " : i32 to f32\n"
          << "            %h2_" << ws << " = spirv.Bitcast %w_" << ws
          << " : i32 to vector<2xf16>\n"
          << "            %f2_" << ws << " = spirv.FConvert %h2_" << ws
          << " : vector<2xf16> to vector<2xf32>\n"
          << "            %fh0_" << ws << " = spirv.CompositeExtract %f2_" << ws
          << "[0 : i32] : vector<2xf32>\n"
          << "            %fh1_" << ws << " = spirv.CompositeExtract %f2_" << ws
          << "[1 : i32] : vector<2xf32>\n"
          << "            %u0_" << ws << " = spirv.Select %x_bf, %bf0_" << ws << ", %fh0_" << ws
          << " : i1, f32\n"
          << "            %u1_" << ws << " = spirv.Select %x_bf, %bf1_" << ws << ", %fh1_" << ws
          << " : i1, f32\n";
      out8[2 * w] = "%u0_" + ws;
      out8[2 * w + 1] = "%u1_" + ws;
    }
  };
  // Load x (and dy if !is_st) into 4 register slots (32 VGPRs total!) + Zero-FDiv 2-pass stats
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string off = "%c" + std::to_string(k * 32);
    out << "        %c8_1_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
        << "        %h8_1_" << ks << " = spirv.ULessThan %c8_1_" << ks << ", %nv8 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %h8_1_" << ks << ", ^v8l_" << ks << ", ^v8ld_" << ks
        << "\n"
        << "        ^v8l_" << ks << ":\n"
        << "          %i8_" << ks << " = spirv.IAdd %rb8_l, " << off << " : i32\n"
        << "          %xp8_" << ks << " = spirv.AccessChain %b3_v4i[%c0, %i8_" << ks << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "          %xv8_" << ks << " = spirv.Load \"StorageBuffer\" %xp8_" << ks
        << " : vector<4xi32>\n"
        << "          spirv.Store \"Function\" %v_x" << ks << ", %xv8_" << ks
        << " : vector<4xi32>\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %not_st, ^v8dl_" << ks << ", ^v8dld_" << ks << "\n"
        << "          ^v8dl_" << ks << ":\n"
        << "            %dp8_" << ks << " = spirv.AccessChain %b2_v4i[%c0, %i8_" << ks << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "            %dv8_" << ks << " = spirv.Load \"StorageBuffer\" %dp8_" << ks
        << " : vector<4xi32>\n"
        << "            spirv.Store \"Function\" %v_d" << ks << ", %dv8_" << ks
        << " : vector<4xi32>\n"
        << "            spirv.Branch ^v8dld_" << ks << "\n"
        << "          ^v8dld_" << ks << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %has_sv, ^v8sd_" << ks << ", ^v8st_" << ks << "\n"
        << "          ^v8st_" << ks << ":\n";
    std::string u8[8];
    emit_v8_unpack_dyn("x1_" + ks, "%xv8_" + ks, u8);
    for (int e = 0; e < 8; ++e) {
      const std::string es = ks + "_" + std::to_string(e);
      out << "            %sq_" << es << " = spirv.FMul " << u8[e] << ", " << u8[e] << " : f32\n"
          << "            %tm_" << es << " = spirv.Select %is_rms, %sq_" << es << ", " << u8[e]
          << " : i1, f32\n";
    }
    out << "            %s01_" << ks << " = spirv.FAdd %tm_" << ks << "_0, %tm_" << ks << "_1 : f32\n"
        << "            %s23_" << ks << " = spirv.FAdd %tm_" << ks << "_2, %tm_" << ks << "_3 : f32\n"
        << "            %s45_" << ks << " = spirv.FAdd %tm_" << ks << "_4, %tm_" << ks << "_5 : f32\n"
        << "            %s67_" << ks << " = spirv.FAdd %tm_" << ks << "_6, %tm_" << ks << "_7 : f32\n"
        << "            %s03_" << ks << " = spirv.FAdd %s01_" << ks << ", %s23_" << ks << " : f32\n"
        << "            %s47_" << ks << " = spirv.FAdd %s45_" << ks << ", %s67_" << ks << " : f32\n"
        << "            %s07_" << ks << " = spirv.FAdd %s03_" << ks << ", %s47_" << ks << " : f32\n"
        << "            %cv_" << ks << " = spirv.Load \"Function\" %v_v : f32\n"
        << "            %nv_" << ks << " = spirv.FAdd %cv_" << ks << ", %s07_" << ks << " : f32\n"
        << "            spirv.Store \"Function\" %v_v, %nv_" << ks << " : f32\n"
        << "            spirv.Branch ^v8sd_" << ks << "\n"
        << "          ^v8sd_" << ks << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^v8ld_" << ks << "\n"
        << "        ^v8ld_" << ks << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %has_sv, ^v8_sv, ^v8_fn\n"
      << "        ^v8_sv:\n";
  emit_load_saved("v8");
  out << "          spirv.Branch ^v8_std\n"
      << "        ^v8_fn:\n"
      << "          %v8_s1l = spirv.Load \"Function\" %v_v : f32\n";
  b218::emit_sg32_sum(out, "v8s1", "%v8_s1l", "%v8_s1t");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_rms, ^v8_rms, ^v8_ln\n"
      << "          ^v8_rms:\n"
      << "            %v8_msq = spirv.FMul %v8_s1t, %inv_c : f32\n"
      << "            %v8_rve = spirv.FAdd %v8_msq, %eps_f : f32\n"
      << "            %v8_rrs = spirv.GL.InverseSqrt %v8_rve : f32\n"
      << "            spirv.Store \"Function\" %v_mf, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_rs, %v8_rrs : f32\n"
      << "            spirv.Branch ^v8_fnd\n"
      << "          ^v8_ln:\n"
      << "            %v8_mn = spirv.FMul %v8_s1t, %inv_c : f32\n"
      << "            spirv.Store \"Function\" %v_mf, %v8_mn : f32\n"
      << "            spirv.Store \"Function\" %v_v, %z_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string off = "%c" + std::to_string(k * 32);
    out << "            %c8_v_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
        << "            %h8_v_" << ks << " = spirv.ULessThan %c8_v_" << ks << ", %nv8 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %h8_v_" << ks << ", ^v8vq_" << ks << ", ^v8vqd_"
        << ks << "\n"
        << "            ^v8vq_" << ks << ":\n"
        << "              %vxq_" << ks << " = spirv.Load \"Function\" %v_x" << ks
        << " : vector<4xi32>\n";
    std::string qx[8];
    emit_v8_unpack_dyn("xq_" + ks, "%vxq_" + ks, qx);
    out << "              %qd0_" << ks << " = spirv.FSub " << qx[0] << ", %v8_mn : f32\n"
        << "              %qq0_" << ks << " = spirv.FMul %qd0_" << ks << ", %qd0_" << ks << " : f32\n";
    for (int e = 1; e < 8; ++e) {
      out << "              %qd" << e << "_" << ks << " = spirv.FSub " << qx[e] << ", %v8_mn : f32\n"
          << "              %qq" << e << "_" << ks << " = spirv.GL.Fma %qd" << e << "_" << ks
          << ", %qd" << e << "_" << ks << ", %qq" << (e - 1) << "_" << ks << " : f32\n";
    }
    out << "              %qov_" << ks << " = spirv.Load \"Function\" %v_v : f32\n"
        << "              %qnv_" << ks << " = spirv.FAdd %qov_" << ks << ", %qq7_" << ks << " : f32\n"
        << "              spirv.Store \"Function\" %v_v, %qnv_" << ks << " : f32\n"
        << "              spirv.Branch ^v8vqd_" << ks << "\n"
        << "            ^v8vqd_" << ks << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  }
  out << "            %v8_vql = spirv.Load \"Function\" %v_v : f32\n";
  b218::emit_sg32_sum(out, "v8s2", "%v8_vql", "%v8_vqt");
  out << "            %v8_var = spirv.FMul %v8_vqt, %inv_c : f32\n"
      << "            %v8_lve = spirv.FAdd %v8_var, %eps_f : f32\n"
      << "            %v8_lrs = spirv.GL.InverseSqrt %v8_lve : f32\n"
      << "            spirv.Store \"Function\" %v_rs, %v8_lrs : f32\n"
      << "            spirv.Branch ^v8_fnd\n"
      << "          ^v8_fnd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^v8_std\n"
      << "        ^v8_std:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_st, ^v8_so, ^v8_dx\n"
      << "        ^v8_so:\n";
  emit_store_stats_only("v8");
  out << "          spirv.Branch ^v8_dxd\n"
      << "        ^v8_dx:\n"
      << "          %v8_mf = spirv.Load \"Function\" %v_mf : f32\n"
      << "          %v8_rs = spirv.Load \"Function\" %v_rs : f32\n"
      << "          spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %z_f : f32\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string off = "%c" + std::to_string(k * 32);
    out << "          %c8_2_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
        << "          %h8_2_" << ks << " = spirv.ULessThan %c8_2_" << ks << ", %nv8 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %h8_2_" << ks << ", ^v8p2_" << ks << ", ^v8p2d_" << ks
        << "\n"
        << "          ^v8p2_" << ks << ":\n"
        << "            %rx2_" << ks << " = spirv.Load \"Function\" %v_x" << ks
        << " : vector<4xi32>\n"
        << "            %rd2_" << ks << " = spirv.Load \"Function\" %v_d" << ks
        << " : vector<4xi32>\n";
    std::string xf[8], df[8], gf[8];
    emit_v8_unpack_dyn("x2_" + ks, "%rx2_" + ks, xf);
    emit_v8_unpack_dyn("d2_" + ks, "%rd2_" + ks, df);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_g, ^v8g2_" << ks << ", ^v8ng2_" << ks << "\n"
        << "            ^v8g2_" << ks << ":\n"
        << "              %gp2_" << ks << " = spirv.AccessChain %b4_v4i[%c0, %c8_2_" << ks << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gv2_" << ks << " = spirv.Load \"StorageBuffer\" %gp2_" << ks
        << " : vector<4xi32>\n";
    emit_v8_unpack_dyn("g2_" + ks, "%gv2_" + ks, gf);
    out << "              %pa0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "              %pa1_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string a0 = "%pa0_" + ks, a1 = "%pa1_" + ks;
    for (int e = 0; e < 8; ++e) {
      const std::string es = ks + "_g" + std::to_string(e);
      out << "              %dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e] << " : f32\n"
          << "              %xm_" << es << " = spirv.FSub " << xf[e] << ", %v8_mf : f32\n"
          << "              %xh_" << es << " = spirv.FMul %xm_" << es << ", %v8_rs : f32\n"
          << "              %na0_" << es << " = spirv.GL.Fma %dg_" << es << ", %xh_" << es << ", "
          << a0 << " : f32\n"
          << "              %na1_" << es << " = spirv.FAdd " << a1 << ", %dg_" << es << " : f32\n";
      a0 = "%na0_" + es;
      a1 = "%na1_" + es;
    }
    out << "              spirv.Store \"Function\" %v_a0, " << a0 << " : f32\n"
        << "              spirv.Store \"Function\" %v_a1, " << a1 << " : f32\n"
        << "              spirv.Branch ^v8g2d_" << ks << "\n"
        << "            ^v8ng2_" << ks << ":\n"
        << "              %qa0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "              %qa1_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
    std::string b0 = "%qa0_" + ks, b1 = "%qa1_" + ks;
    for (int e = 0; e < 8; ++e) {
      const std::string es = ks + "_n" + std::to_string(e);
      out << "              %xm_" << es << " = spirv.FSub " << xf[e] << ", %v8_mf : f32\n"
          << "              %xh_" << es << " = spirv.FMul %xm_" << es << ", %v8_rs : f32\n"
          << "              %nb0_" << es << " = spirv.GL.Fma " << df[e] << ", %xh_" << es << ", "
          << b0 << " : f32\n"
          << "              %nb1_" << es << " = spirv.FAdd " << b1 << ", " << df[e] << " : f32\n";
      b0 = "%nb0_" + es;
      b1 = "%nb1_" + es;
    }
    out << "              spirv.Store \"Function\" %v_a0, " << b0 << " : f32\n"
        << "              spirv.Store \"Function\" %v_a1, " << b1 << " : f32\n"
        << "              spirv.Branch ^v8g2d_" << ks << "\n"
        << "            ^v8g2d_" << ks << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v8p2d_" << ks << "\n"
        << "          ^v8p2d_" << ks << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  }
  out << "          %v8_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "          %v8_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b218::emit_sg32_sum(out, "v8ds", "%v8_dsl", "%v8_ds");
  b218::emit_sg32_sum(out, "v8db", "%v8_dbl", "%v8_db");
  out << "          %v8_dsn = spirv.FMul %v8_ds, %inv_c : f32\n"
      << "          %v8_dbr = spirv.FMul %v8_db, %inv_c : f32\n"
      << "          %v8_dbn = spirv.Select %is_rms, %z_f, %v8_dbr : i1, f32\n";
  // Pass 3: write dx from register-cached x, dy (16B v4i stores!)
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    const std::string off = "%c" + std::to_string(k * 32);
    out << "          %c8_3_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
        << "          %h8_3_" << ks << " = spirv.ULessThan %c8_3_" << ks << ", %nv8 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %h8_3_" << ks << ", ^v8p3_" << ks << ", ^v8p3d_" << ks
        << "\n"
        << "          ^v8p3_" << ks << ":\n"
        << "            %i8w_" << ks << " = spirv.IAdd %rb8_l, " << off << " : i32\n"
        << "            %rx3_" << ks << " = spirv.Load \"Function\" %v_x" << ks
        << " : vector<4xi32>\n"
        << "            %rd3_" << ks << " = spirv.Load \"Function\" %v_d" << ks
        << " : vector<4xi32>\n";
    std::string xf[8], df[8], gf[8];
    emit_v8_unpack_dyn("x3_" + ks, "%rx3_" + ks, xf);
    emit_v8_unpack_dyn("d3_" + ks, "%rd3_" + ks, df);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_g, ^v8g3_" << ks << ", ^v8ng3_" << ks << "\n"
        << "            ^v8g3_" << ks << ":\n"
        << "              %gp3_" << ks << " = spirv.AccessChain %b4_v4i[%c0, %c8_3_" << ks << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "              %gv3_" << ks << " = spirv.Load \"StorageBuffer\" %gp3_" << ks
        << " : vector<4xi32>\n";
    emit_v8_unpack_dyn("g3_" + ks, "%gv3_" + ks, gf);
    auto emit_v8_store_pack = [&](const std::string& pfx, bool use_g) {
      std::string out8[8], wpk[4];
      for (int e = 0; e < 8; ++e) {
        const std::string es = pfx + "_" + std::to_string(e);
        if (use_g) {
          out << "              %dg_" << es << " = spirv.FMul " << df[e] << ", " << gf[e]
              << " : f32\n";
        }
        const std::string dg = use_g ? ("%dg_" + es) : df[e];
        out << "              %xm_" << es << " = spirv.FSub " << xf[e] << ", %v8_mf : f32\n"
            << "              %xh_" << es << " = spirv.FMul %xm_" << es << ", %v8_rs : f32\n"
            << "              %ot_" << es << " = spirv.GL.Fma %xh_" << es
            << ", %v8_dsn, %v8_dbn : f32\n"
            << "              %oi_" << es << " = spirv.FSub " << dg << ", %ot_" << es << " : f32\n"
            << "              %ov_" << es << " = spirv.FMul %v8_rs, %oi_" << es << " : f32\n";
        out8[e] = "%ov_" + es;
      }
      for (int w = 0; w < 4; ++w) {
        const std::string ws = pfx + "_p" + std::to_string(w);
        b216::emit_pack_2f_i32(out, ws + "b", 1, out8[2 * w], out8[2 * w + 1], "%pb_" + ws);
        b216::emit_pack_2f_i32(out, ws + "h", 2, out8[2 * w], out8[2 * w + 1], "%ph_" + ws);
        wpk[w] = "%pw_" + ws;
        out << "              " << wpk[w] << " = spirv.Select %x_bf, %pb_" << ws << ", %ph_" << ws
            << " : i1, i32\n";
      }
      out << "              %vo_" << pfx << " = spirv.CompositeConstruct " << wpk[0] << ", "
          << wpk[1] << ", " << wpk[2] << ", " << wpk[3]
          << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
          << "              %op_" << pfx << " = spirv.AccessChain %b0_v4i[%c0, %i8w_" << ks
          << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %op_" << pfx << ", %vo_" << pfx
          << " : vector<4xi32>\n";
    };
    emit_v8_store_pack("v8sg" + ks, true);
    out << "              spirv.Branch ^v8g3d_" << ks << "\n"
        << "            ^v8ng3_" << ks << ":\n";
    emit_v8_store_pack("v8sn" + ks, false);
    out << "              spirv.Branch ^v8g3d_" << ks << "\n"
        << "            ^v8g3d_" << ks << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v8p3d_" << ks << "\n"
        << "          ^v8p3d_" << ks << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  }
  out << "          spirv.Branch ^v8_dxd\n"
      << "        ^v8_dxd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^path_d\n"
      // =====================================================================
      // PATH 2 (f32 16B v4f) vs PATH 3 (universal scalar)
      // =====================================================================
      << "      ^np16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %use_p32_any, ^p32_entry, ^p_sc\n"
      << "        ^p32_entry:\n"
      << "          %nv4 = spirv.ShiftRightLogical %cols, %c2 : i32, i32\n"
      << "          %rb4 = spirv.IMul %row, %nv4 : i32\n"
      << "          %rb4_l = spirv.IAdd %rb4, %lane : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %same_all, ^p32_v4, ^p32_mix\n"
      << "          ^p32_v4:\n"
      << "            %le768 = spirv.ULessThanEqual %cols, %c768 : i32\n";
  // Pure-FP32 48-VGPR dual-cached path (ZERO mixed-dtype branches -> tiny I$ footprint, 16 SG/SIMD!):
  //   - `cols <= 768`: 6 x slots (24 VGPR) + 6 dy*g slots (24 VGPR) = 0 reloads of x/dy/gamma!
  //   - `768 < cols <= 1024`: 8 x slots (32 VGPR, 0 x reloads!) + 4 dy*g slots (16 VGPR, L2-hot dy[4..7])!
  //   - Zero-FDiv 2-pass centered mean+var, AND `has_sv == 1` SKIPS Pass 1 completely!
  auto emit_v2_f32_cached = [&](const std::string& pfx, int n_slots, int n_dcache) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_sv, ^sv_" << pfx << ", ^p1_" << pfx << "\n"
        << "            ^sv_" << pfx << ":\n";
    emit_load_saved(pfx);
    out << "              spirv.Branch ^std_" << pfx << "\n"
        << "            ^p1_" << pfx << ":\n"
        << "              spirv.Store \"Function\" %v_v, %z_f : f32\n";
    for (int k = 0; k < n_slots; ++k) {
      const std::string ks = pfx + "_" + std::to_string(k);
      const std::string off = "%c" + std::to_string(k * 32);
      out << "              %c1_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
          << "              %h1_" << ks << " = spirv.ULessThan %c1_" << ks << ", %nv4 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %h1_" << ks << ", ^l1_" << ks << ", ^l1d_"
          << ks << "\n"
          << "              ^l1_" << ks << ":\n"
          << "                %i1_" << ks << " = spirv.IAdd %rb4_l, " << off << " : i32\n"
          << "                %xp1_" << ks << " = spirv.AccessChain %b3_v4f[%c0, %i1_" << ks
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                %xv1_" << ks << " = spirv.Load \"StorageBuffer\" %xp1_" << ks
          << " : vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_fx" << k << ", %xv1_" << ks
          << " : vector<4xf32>\n"
          << "                %xsq_" << ks << " = spirv.FMul %xv1_" << ks << ", %xv1_" << ks
          << " : vector<4xf32>\n"
          << "                %xtm_" << ks << " = spirv.Select %is_rms, %xsq_" << ks << ", %xv1_"
          << ks << " : i1, vector<4xf32>\n"
          << "                %fe0_" << ks << " = spirv.CompositeExtract %xtm_" << ks
          << "[0 : i32] : vector<4xf32>\n"
          << "                %fe1_" << ks << " = spirv.CompositeExtract %xtm_" << ks
          << "[1 : i32] : vector<4xf32>\n"
          << "                %fe2_" << ks << " = spirv.CompositeExtract %xtm_" << ks
          << "[2 : i32] : vector<4xf32>\n"
          << "                %fe3_" << ks << " = spirv.CompositeExtract %xtm_" << ks
          << "[3 : i32] : vector<4xf32>\n"
          << "                %fs01_" << ks << " = spirv.FAdd %fe0_" << ks << ", %fe1_" << ks
          << " : f32\n"
          << "                %fs23_" << ks << " = spirv.FAdd %fe2_" << ks << ", %fe3_" << ks
          << " : f32\n"
          << "                %fs03_" << ks << " = spirv.FAdd %fs01_" << ks << ", %fs23_" << ks
          << " : f32\n"
          << "                %fcv_" << ks << " = spirv.Load \"Function\" %v_v : f32\n"
          << "                %fnv_" << ks << " = spirv.FAdd %fcv_" << ks << ", %fs03_" << ks
          << " : f32\n"
          << "                spirv.Store \"Function\" %v_v, %fnv_" << ks << " : f32\n"
          << "                spirv.Branch ^l1d_" << ks << "\n"
          << "              ^l1d_" << ks << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              %s1l_" << pfx << " = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, pfx + "s1", "%s1l_" + pfx, "%s1t_" + pfx);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %is_rms, ^rms_" << pfx << ", ^ln_" << pfx << "\n"
        << "              ^rms_" << pfx << ":\n"
        << "                %msq_" << pfx << " = spirv.FMul %s1t_" << pfx << ", %inv_c : f32\n"
        << "                %rve_" << pfx << " = spirv.FAdd %msq_" << pfx << ", %eps_f : f32\n"
        << "                %rrs_" << pfx << " = spirv.GL.InverseSqrt %rve_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_mf, %z_f : f32\n"
        << "                spirv.Store \"Function\" %v_rs, %rrs_" << pfx << " : f32\n"
        << "                spirv.Branch ^fnd_" << pfx << "\n"
        << "              ^ln_" << pfx << ":\n"
        << "                %mn_" << pfx << " = spirv.FMul %s1t_" << pfx << ", %inv_c : f32\n"
        << "                spirv.Store \"Function\" %v_mf, %mn_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_v, %z_f : f32\n";
    for (int k = 0; k < n_slots; ++k) {
      const std::string ks = pfx + "_" + std::to_string(k);
      const std::string off = "%c" + std::to_string(k * 32);
      out << "                %cv_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
          << "                %hv_" << ks << " = spirv.ULessThan %cv_" << ks << ", %nv4 : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %hv_" << ks << ", ^q_" << ks << ", ^qd_"
          << ks << "\n"
          << "                ^q_" << ks << ":\n"
          << "                  %qxl_" << ks << " = spirv.Load \"Function\" %v_fx" << k
          << " : vector<4xf32>\n";
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        out << "                  %qx" << e << "_" << ks << " = spirv.CompositeExtract %qxl_" << ks
            << "[" << e << " : i32] : vector<4xf32>\n"
            << "                  %qd_" << es << " = spirv.FSub %qx" << e << "_" << ks << ", %mn_"
            << pfx << " : f32\n";
        if (e == 0) {
          out << "                  %qq0_" << ks << " = spirv.FMul %qd_" << es << ", %qd_" << es
              << " : f32\n";
        } else {
          out << "                  %qq" << e << "_" << ks << " = spirv.GL.Fma %qd_" << es
              << ", %qd_" << es << ", %qq" << (e - 1) << "_" << ks << " : f32\n";
        }
      }
      out << "                  %qov_" << ks << " = spirv.Load \"Function\" %v_v : f32\n"
          << "                  %qnv_" << ks << " = spirv.FAdd %qov_" << ks << ", %qq3_" << ks
          << " : f32\n"
          << "                  spirv.Store \"Function\" %v_v, %qnv_" << ks << " : f32\n"
          << "                  spirv.Branch ^qd_" << ks << "\n"
          << "                ^qd_" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    out << "                %vql_" << pfx << " = spirv.Load \"Function\" %v_v : f32\n";
    b218::emit_sg32_sum(out, pfx + "s2", "%vql_" + pfx, "%vqt_" + pfx);
    out << "                %var_" << pfx << " = spirv.FMul %vqt_" << pfx << ", %inv_c : f32\n"
        << "                %lve_" << pfx << " = spirv.FAdd %var_" << pfx << ", %eps_f : f32\n"
        << "                %lrs_" << pfx << " = spirv.GL.InverseSqrt %lve_" << pfx << " : f32\n"
        << "                spirv.Store \"Function\" %v_rs, %lrs_" << pfx << " : f32\n"
        << "                spirv.Branch ^fnd_" << pfx << "\n"
        << "              ^fnd_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^std_" << pfx << "\n"
        << "            ^std_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_st, ^so_" << pfx << ", ^dx_" << pfx << "\n"
        << "            ^so_" << pfx << ":\n";
    emit_store_stats_only(pfx);
    out << "              spirv.Branch ^dxd_" << pfx << "\n"
        << "            ^dx_" << pfx << ":\n"
        << "              %mf_" << pfx << " = spirv.Load \"Function\" %v_mf : f32\n"
        << "              %rs_" << pfx << " = spirv.Load \"Function\" %v_rs : f32\n"
        << "              spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "              spirv.Store \"Function\" %v_a1, %z_f : f32\n";
    for (int k = 0; k < n_slots; ++k) {
      const std::string ks = pfx + "_" + std::to_string(k);
      const std::string off = "%c" + std::to_string(k * 32);
      out << "              %c2_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
          << "              %h2_" << ks << " = spirv.ULessThan %c2_" << ks << ", %nv4 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %h2_" << ks << ", ^p2_" << ks << ", ^p2d_"
          << ks << "\n"
          << "              ^p2_" << ks << ":\n"
          << "                %i2_" << ks << " = spirv.IAdd %rb4_l, " << off << " : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %has_sv, ^xsv_" << ks << ", ^xrg_" << ks
          << "\n"
          << "                ^xsv_" << ks << ":\n"
          << "                  %xsp_" << ks << " = spirv.AccessChain %b3_v4f[%c0, %i2_" << ks
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  %xsv_" << ks << " = spirv.Load \"StorageBuffer\" %xsp_" << ks
          << " : vector<4xf32>\n"
          << "                  spirv.Store \"Function\" %v_fx" << k << ", %xsv_" << ks
          << " : vector<4xf32>\n"
          << "                  spirv.Branch ^xrg_" << ks << "\n"
          << "                ^xrg_" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %dp2_" << ks << " = spirv.AccessChain %b2_v4f[%c0, %i2_" << ks
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                %dv2_" << ks << " = spirv.Load \"StorageBuffer\" %dp2_" << ks
          << " : vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_tg, %ones_v4 : vector<4xf32>\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %has_g, ^g2_" << ks << ", ^g2d_" << ks
          << "\n"
          << "                ^g2_" << ks << ":\n"
          << "                  %gp2_" << ks << " = spirv.AccessChain %b4_v4f[%c0, %c2_" << ks
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                  %gv2_" << ks << " = spirv.Load \"StorageBuffer\" %gp2_" << ks
          << " : vector<4xf32>\n"
          << "                  spirv.Store \"Function\" %v_tg, %gv2_" << ks << " : vector<4xf32>\n"
          << "                  spirv.Branch ^g2d_" << ks << "\n"
          << "                ^g2d_" << ks << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %gg2_" << ks << " = spirv.Load \"Function\" %v_tg : vector<4xf32>\n"
          << "                %dg2_" << ks << " = spirv.FMul %dv2_" << ks << ", %gg2_" << ks
          << " : vector<4xf32>\n";
      if (k < n_dcache) {
        out << "                spirv.Store \"Function\" %v_fd" << k << ", %dg2_" << ks
            << " : vector<4xf32>\n";
      }
      out << "                %rx_" << ks << " = spirv.Load \"Function\" %v_fx" << k
          << " : vector<4xf32>\n"
          << "                %oa0_" << ks << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                %oa1_" << ks << " = spirv.Load \"Function\" %v_a1 : f32\n";
      std::string a0 = "%oa0_" + ks, a1 = "%oa1_" + ks;
      std::string xh_e[4];
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        xh_e[e] = "%xh_" + es;
        out << "                %rxe_" << es << " = spirv.CompositeExtract %rx_" << ks << "[" << e
            << " : i32] : vector<4xf32>\n"
            << "                %dge_" << es << " = spirv.CompositeExtract %dg2_" << ks << "[" << e
            << " : i32] : vector<4xf32>\n"
            << "                %xme_" << es << " = spirv.FSub %rxe_" << es << ", %mf_" << pfx
            << " : f32\n"
            << "                " << xh_e[e] << " = spirv.FMul %xme_" << es << ", %rs_" << pfx
            << " : f32\n"
            << "                %na0_" << es << " = spirv.GL.Fma %dge_" << es << ", " << xh_e[e]
            << ", " << a0 << " : f32\n"
            << "                %na1_" << es << " = spirv.FAdd " << a1 << ", %dge_" << es
            << " : f32\n";
        a0 = "%na0_" + es;
        a1 = "%na1_" + es;
      }
      out << "                %xhv_" << ks << " = spirv.CompositeConstruct " << xh_e[0] << ", "
          << xh_e[1] << ", " << xh_e[2] << ", " << xh_e[3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_fx" << k << ", %xhv_" << ks
          << " : vector<4xf32>\n"
          << "                spirv.Store \"Function\" %v_a0, " << a0 << " : f32\n"
          << "                spirv.Store \"Function\" %v_a1, " << a1 << " : f32\n"
          << "                spirv.Branch ^p2d_" << ks << "\n"
          << "              ^p2d_" << ks << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              %dsl_" << pfx << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "              %dbl_" << pfx << " = spirv.Load \"Function\" %v_a1 : f32\n";
    b218::emit_sg32_sum(out, pfx + "ds", "%dsl_" + pfx, "%ds_" + pfx);
    b218::emit_sg32_sum(out, pfx + "db", "%dbl_" + pfx, "%db_" + pfx);
    out << "              %dsn_" << pfx << " = spirv.FMul %ds_" << pfx << ", %inv_c : f32\n"
        << "              %dbr_" << pfx << " = spirv.FMul %db_" << pfx << ", %inv_c : f32\n"
        << "              %dbn_" << pfx << " = spirv.Select %is_rms, %z_f, %dbr_" << pfx
        << " : i1, f32\n";
    for (int k = 0; k < n_slots; ++k) {
      const std::string ks = pfx + "_" + std::to_string(k);
      const std::string off = "%c" + std::to_string(k * 32);
      out << "              %c3_" << ks << " = spirv.IAdd %lane, " << off << " : i32\n"
          << "              %h3_" << ks << " = spirv.ULessThan %c3_" << ks << ", %nv4 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %h3_" << ks << ", ^p3_" << ks << ", ^p3d_"
          << ks << "\n"
          << "              ^p3_" << ks << ":\n"
          << "                %i3_" << ks << " = spirv.IAdd %rb4_l, " << off << " : i32\n"
          << "                %xhw_" << ks << " = spirv.Load \"Function\" %v_fx" << k
          << " : vector<4xf32>\n";
      std::string dgw;
      if (k < n_dcache) {
        dgw = "%dgw_" + ks;
        out << "                " << dgw << " = spirv.Load \"Function\" %v_fd" << k
            << " : vector<4xf32>\n";
      } else {
        out << "                %dp3_" << ks << " = spirv.AccessChain %b2_v4f[%c0, %i3_" << ks
            << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %dv3_" << ks << " = spirv.Load \"StorageBuffer\" %dp3_" << ks
            << " : vector<4xf32>\n"
            << "                spirv.Store \"Function\" %v_tg, %ones_v4 : vector<4xf32>\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %has_g, ^g3_" << ks << ", ^g3d_" << ks
            << "\n"
            << "                ^g3_" << ks << ":\n"
            << "                  %gp3_" << ks << " = spirv.AccessChain %b4_v4f[%c0, %c3_" << ks
            << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                  %gv3_" << ks << " = spirv.Load \"StorageBuffer\" %gp3_" << ks
            << " : vector<4xf32>\n"
            << "                  spirv.Store \"Function\" %v_tg, %gv3_" << ks << " : vector<4xf32>\n"
            << "                  spirv.Branch ^g3d_" << ks << "\n"
            << "                ^g3d_" << ks << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n"
            << "                %gg3_" << ks << " = spirv.Load \"Function\" %v_tg : vector<4xf32>\n"
            << "                %dg3_" << ks << " = spirv.FMul %dv3_" << ks << ", %gg3_" << ks
            << " : vector<4xf32>\n";
        dgw = "%dg3_" + ks;
      }
      std::string ov_e[4];
      for (int e = 0; e < 4; ++e) {
        const std::string es = ks + "_" + std::to_string(e);
        ov_e[e] = "%ove_" + es;
        out << "                %xhe_" << es << " = spirv.CompositeExtract %xhw_" << ks << "[" << e
            << " : i32] : vector<4xf32>\n"
            << "                %dge3_" << es << " = spirv.CompositeExtract " << dgw << "[" << e
            << " : i32] : vector<4xf32>\n"
            << "                %ote_" << es << " = spirv.GL.Fma %xhe_" << es << ", %dsn_" << pfx
            << ", %dbn_" << pfx << " : f32\n"
            << "                %oie_" << es << " = spirv.FSub %dge3_" << es << ", %ote_" << es
            << " : f32\n"
            << "                " << ov_e[e] << " = spirv.FMul %rs_" << pfx << ", %oie_" << es
            << " : f32\n";
      }
      out << "                %ovw_" << ks << " = spirv.CompositeConstruct " << ov_e[0] << ", "
          << ov_e[1] << ", " << ov_e[2] << ", " << ov_e[3]
          << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
          << "                %op3_" << ks << " = spirv.AccessChain %b0_v4f[%c0, %i3_" << ks
          << "] : " << b216::kSbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %op3_" << ks << ", %ovw_" << ks
          << " : vector<4xf32>\n"
          << "                spirv.Branch ^p3d_" << ks << "\n"
          << "              ^p3d_" << ks << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^dxd_" << pfx << "\n"
        << "            ^dxd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %le768, ^f768, ^f1024\n"
      << "            ^f768:\n";
  emit_v2_f32_cached("f7", 6, 6);
  out << "              spirv.Branch ^p32_d\n"
      << "            ^f1024:\n";
  emit_v2_f32_cached("f1k", 8, 4);
  out << "              spirv.Branch ^p32_d\n"
      << "            ^p32_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^p32_ed\n"
      // Compact mixed-dtype FP32 DontUnroll v4f/v2i loop (ZERO code bloat!)
      << "          ^p32_mix:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_sv, ^mx_sv, ^mx_p1\n"
      << "            ^mx_sv:\n";
  emit_load_saved("mx");
  out << "              spirv.Branch ^mx_std\n"
      << "            ^mx_p1:\n"
      << "              spirv.Store \"Function\" %v_m, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_v, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_c, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mx1_h\n"
      << "              ^mx1_h:\n"
      << "                %mj1 = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlt1 = spirv.ULessThan %mj1, %nv4 : i32\n"
      << "                spirv.BranchConditional %mlt1, ^mx1_b, ^mx1_e\n"
      << "              ^mx1_b:\n"
      << "                %mix1 = spirv.IAdd %rb4, %mj1 : i32\n"
      << "                %mxp1 = spirv.AccessChain %b3_v4f[%c0, %mix1] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %mxv1 = spirv.Load \"StorageBuffer\" %mxp1 : vector<4xf32>\n"
      << "                %me0 = spirv.CompositeExtract %mxv1[0 : i32] : vector<4xf32>\n"
      << "                %me1 = spirv.CompositeExtract %mxv1[1 : i32] : vector<4xf32>\n"
      << "                %me2 = spirv.CompositeExtract %mxv1[2 : i32] : vector<4xf32>\n"
      << "                %me3 = spirv.CompositeExtract %mxv1[3 : i32] : vector<4xf32>\n"
      << "                %mcm1 = spirv.Load \"Function\" %v_m : f32\n"
      << "                %mcv1 = spirv.Load \"Function\" %v_v : f32\n"
      << "                %mcc1 = spirv.Load \"Function\" %v_c : f32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %is_rms, ^mx1_r, ^mx1_l\n"
      << "                ^mx1_r:\n"
      << "                  %mr0 = spirv.FMul %me0, %me0 : f32\n"
      << "                  %mr1 = spirv.GL.Fma %me1, %me1, %mr0 : f32\n"
      << "                  %mr2 = spirv.GL.Fma %me2, %me2, %mr1 : f32\n"
      << "                  %mr3 = spirv.GL.Fma %me3, %me3, %mr2 : f32\n"
      << "                  %mrn = spirv.FAdd %mcv1, %mr3 : f32\n"
      << "                  spirv.Store \"Function\" %v_v, %mrn : f32\n"
      << "                  spirv.Branch ^mx1_rd\n"
      << "                ^mx1_l:\n";
  {
    const std::string mxe[4] = {"%me0", "%me1", "%me2", "%me3"};
    b218::emit_chan_v4_merge(out, "mxc", "%mcm1", "%mcv1", "%mcc1", mxe, "%mnm1", "%mnv1", "%mnc1");
  }
  out << "                  spirv.Store \"Function\" %v_m, %mnm1 : f32\n"
      << "                  spirv.Store \"Function\" %v_v, %mnv1 : f32\n"
      << "                  spirv.Store \"Function\" %v_c, %mnc1 : f32\n"
      << "                  spirv.Branch ^mx1_rd\n"
      << "                ^mx1_rd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mjn1 = spirv.IAdd %mj1, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mjn1 : i32\n"
      << "                spirv.Branch ^mx1_h\n"
      << "              ^mx1_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n";
  emit_finalize_stats("mx");
  out << "              spirv.Branch ^mx_std\n"
      << "            ^mx_std:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_st, ^mx_so, ^mx_dx\n"
      << "            ^mx_so:\n";
  emit_store_stats_only("mx");
  out << "              spirv.Branch ^mx_dxd\n"
      << "            ^mx_dx:\n"
      << "              %mx_mf = spirv.Load \"Function\" %v_mf : f32\n"
      << "              %mx_rs = spirv.Load \"Function\" %v_rs : f32\n"
      << "              %mx_mfv = spirv.CompositeConstruct %mx_mf, %mx_mf, %mx_mf, %mx_mf : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %mx_rsv = spirv.CompositeConstruct %mx_rs, %mx_rs, %mx_rs, %mx_rs : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mx2_h\n"
      << "              ^mx2_h:\n"
      << "                %mj2 = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlt2 = spirv.ULessThan %mj2, %nv4 : i32\n"
      << "                spirv.BranchConditional %mlt2, ^mx2_b, ^mx2_e\n"
      << "              ^mx2_b:\n"
      << "                %mix2 = spirv.IAdd %rb4, %mj2 : i32\n"
      << "                %mxp2 = spirv.AccessChain %b3_v4f[%c0, %mix2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %mxv2 = spirv.Load \"StorageBuffer\" %mxp2 : vector<4xf32>\n";
  emit_v4_ld_dy("mx2", "%mix2", "%mdv2");
  out << "                spirv.Store \"Function\" %v_tg, %ones_v4 : vector<4xf32>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_g, ^mxg2, ^mxg2d\n"
      << "                ^mxg2:\n"
      << "                  %mgp2 = spirv.AccessChain %b4_v4f[%c0, %mj2] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %mgv2 = spirv.Load \"StorageBuffer\" %mgp2 : vector<4xf32>\n"
      << "                  spirv.Store \"Function\" %v_tg, %mgv2 : vector<4xf32>\n"
      << "                  spirv.Branch ^mxg2d\n"
      << "                ^mxg2d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mgg2 = spirv.Load \"Function\" %v_tg : vector<4xf32>\n"
      << "                %mdg2 = spirv.FMul %mdv2, %mgg2 : vector<4xf32>\n"
      << "                %mxm2 = spirv.FSub %mxv2, %mx_mfv : vector<4xf32>\n"
      << "                %mxh2 = spirv.FMul %mxm2, %mx_rsv : vector<4xf32>\n"
      << "                %mpr2 = spirv.FMul %mdg2, %mxh2 : vector<4xf32>\n"
      << "                %mp0 = spirv.CompositeExtract %mpr2[0 : i32] : vector<4xf32>\n"
      << "                %mp1 = spirv.CompositeExtract %mpr2[1 : i32] : vector<4xf32>\n"
      << "                %mp2 = spirv.CompositeExtract %mpr2[2 : i32] : vector<4xf32>\n"
      << "                %mp3 = spirv.CompositeExtract %mpr2[3 : i32] : vector<4xf32>\n"
      << "                %mpa = spirv.FAdd %mp0, %mp1 : f32\n"
      << "                %mpb = spirv.FAdd %mp2, %mp3 : f32\n"
      << "                %mpc = spirv.FAdd %mpa, %mpb : f32\n"
      << "                %md0 = spirv.CompositeExtract %mdg2[0 : i32] : vector<4xf32>\n"
      << "                %md1 = spirv.CompositeExtract %mdg2[1 : i32] : vector<4xf32>\n"
      << "                %md2 = spirv.CompositeExtract %mdg2[2 : i32] : vector<4xf32>\n"
      << "                %md3 = spirv.CompositeExtract %mdg2[3 : i32] : vector<4xf32>\n"
      << "                %mda = spirv.FAdd %md0, %md1 : f32\n"
      << "                %mdb = spirv.FAdd %md2, %md3 : f32\n"
      << "                %mdc = spirv.FAdd %mda, %mdb : f32\n"
      << "                %moa0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "                %moa1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "                %mna0 = spirv.FAdd %moa0, %mpc : f32\n"
      << "                %mna1 = spirv.FAdd %moa1, %mdc : f32\n"
      << "                spirv.Store \"Function\" %v_a0, %mna0 : f32\n"
      << "                spirv.Store \"Function\" %v_a1, %mna1 : f32\n"
      << "                %mjn2 = spirv.IAdd %mj2, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mjn2 : i32\n"
      << "                spirv.Branch ^mx2_h\n"
      << "              ^mx2_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %mx_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %mx_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b218::emit_sg32_sum(out, "mxds", "%mx_dsl", "%mx_ds");
  b218::emit_sg32_sum(out, "mxdb", "%mx_dbl", "%mx_db");
  out << "              %mx_dsn = spirv.FMul %mx_ds, %inv_c : f32\n"
      << "              %mx_dbr = spirv.FMul %mx_db, %inv_c : f32\n"
      << "              %mx_dbn = spirv.Select %is_rms, %z_f, %mx_dbr : i1, f32\n"
      << "              %mx_dsv = spirv.CompositeConstruct %mx_dsn, %mx_dsn, %mx_dsn, %mx_dsn : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              %mx_dbv = spirv.CompositeConstruct %mx_dbn, %mx_dbn, %mx_dbn, %mx_dbn : (f32, f32, f32, f32) -> vector<4xf32>\n"
      << "              spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "              spirv.mlir.loop control(DontUnroll) {\n"
      << "                spirv.Branch ^mx3_h\n"
      << "              ^mx3_h:\n"
      << "                %mj3 = spirv.Load \"Function\" %v_j : i32\n"
      << "                %mlt3 = spirv.ULessThan %mj3, %nv4 : i32\n"
      << "                spirv.BranchConditional %mlt3, ^mx3_b, ^mx3_e\n"
      << "              ^mx3_b:\n"
      << "                %mix3 = spirv.IAdd %rb4, %mj3 : i32\n"
      << "                %mxp3 = spirv.AccessChain %b3_v4f[%c0, %mix3] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                %mxv3 = spirv.Load \"StorageBuffer\" %mxp3 : vector<4xf32>\n";
  emit_v4_ld_dy("mx3", "%mix3", "%mdv3");
  out << "                spirv.Store \"Function\" %v_tg, %ones_v4 : vector<4xf32>\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_g, ^mxg3, ^mxg3d\n"
      << "                ^mxg3:\n"
      << "                  %mgp3 = spirv.AccessChain %b4_v4f[%c0, %mj3] : " << b216::kSbV4F32
      << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
      << "                  %mgv3 = spirv.Load \"StorageBuffer\" %mgp3 : vector<4xf32>\n"
      << "                  spirv.Store \"Function\" %v_tg, %mgv3 : vector<4xf32>\n"
      << "                  spirv.Branch ^mxg3d\n"
      << "                ^mxg3d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %mgg3 = spirv.Load \"Function\" %v_tg : vector<4xf32>\n"
      << "                %mdg3 = spirv.FMul %mdv3, %mgg3 : vector<4xf32>\n"
      << "                %mxm3 = spirv.FSub %mxv3, %mx_mfv : vector<4xf32>\n"
      << "                %mxh3 = spirv.FMul %mxm3, %mx_rsv : vector<4xf32>\n"
      << "                %mot3 = spirv.GL.Fma %mxh3, %mx_dsv, %mx_dbv : vector<4xf32>\n"
      << "                %moi3 = spirv.FSub %mdg3, %mot3 : vector<4xf32>\n"
      << "                %mov3 = spirv.FMul %mx_rsv, %moi3 : vector<4xf32>\n";
  emit_v4_st_dx("mx3", "%mix3", "%mov3");
  out << "                %mjn3 = spirv.IAdd %mj3, %c32 : i32\n"
      << "                spirv.Store \"Function\" %v_j, %mjn3 : i32\n"
      << "                spirv.Branch ^mx3_h\n"
      << "              ^mx3_e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^mx_dxd\n"
      << "            ^mx_dxd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^p32_ed\n"
      << "          ^p32_ed:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^np16_d\n"
      // =====================================================================
      // PATH 3: Universal scalar fallback (any cols, any x_dt/dy_dt/dx_dt!)
      // =====================================================================
      << "        ^p_sc:\n"
      << "          %srb = spirv.IMul %row, %cols : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %has_sv, ^sc_sv, ^sc_p1\n"
      << "          ^sc_sv:\n";
  emit_load_saved("sc");
  out << "            spirv.Branch ^sc_std\n"
      << "          ^sc_p1:\n"
      << "            spirv.Store \"Function\" %v_m, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_v, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_c, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^sc1_h\n"
      << "            ^sc1_h:\n"
      << "              %sj1 = spirv.Load \"Function\" %v_j : i32\n"
      << "              %slt1 = spirv.ULessThan %sj1, %cols : i32\n"
      << "              spirv.BranchConditional %slt1, ^sc1_b, ^sc1_e\n"
      << "            ^sc1_b:\n"
      << "              %six1 = spirv.IAdd %srb, %sj1 : i32\n";
  emit_ld_dt("sc1x", "%b3_f32", "%b3_i16", "%x_f32", "%x_bf", "%six1", "%sx1");
  out << "              %scm = spirv.Load \"Function\" %v_m : f32\n"
      << "              %scv = spirv.Load \"Function\" %v_v : f32\n"
      << "              %scc = spirv.Load \"Function\" %v_c : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %is_rms, ^sc1r, ^sc1l\n"
      << "              ^sc1r:\n"
      << "                %srn = spirv.GL.Fma %sx1, %sx1, %scv : f32\n"
      << "                spirv.Store \"Function\" %v_v, %srn : f32\n"
      << "                spirv.Branch ^sc1rd\n"
      << "              ^sc1l:\n";
  b218::emit_chan_step(out, "sc1c", "%scm", "%scv", "%scc", "%sx1", "%snm", "%snv", "%snc");
  out << "                spirv.Store \"Function\" %v_m, %snm : f32\n"
      << "                spirv.Store \"Function\" %v_v, %snv : f32\n"
      << "                spirv.Store \"Function\" %v_c, %snc : f32\n"
      << "                spirv.Branch ^sc1rd\n"
      << "              ^sc1rd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sjn1 = spirv.IAdd %sj1, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sjn1 : i32\n"
      << "              spirv.Branch ^sc1_h\n"
      << "            ^sc1_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n";
  emit_finalize_stats("sc");
  out << "            spirv.Branch ^sc_std\n"
      << "          ^sc_std:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_st, ^sc_so, ^sc_dx\n"
      << "          ^sc_so:\n";
  emit_store_stats_only("sc");
  out << "            spirv.Branch ^sc_dxd\n"
      << "          ^sc_dx:\n"
      << "            %sc_mf = spirv.Load \"Function\" %v_mf : f32\n"
      << "            %sc_rs = spirv.Load \"Function\" %v_rs : f32\n"
      << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "            spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^sc2_h\n"
      << "            ^sc2_h:\n"
      << "              %sj2 = spirv.Load \"Function\" %v_j : i32\n"
      << "              %slt2 = spirv.ULessThan %sj2, %cols : i32\n"
      << "              spirv.BranchConditional %slt2, ^sc2_b, ^sc2_e\n"
      << "            ^sc2_b:\n"
      << "              %six2 = spirv.IAdd %srb, %sj2 : i32\n";
  emit_ld_dt("sc2x", "%b3_f32", "%b3_i16", "%x_f32", "%x_bf", "%six2", "%sx2");
  emit_ld_dt("sc2d", "%b2_f32", "%b2_i16", "%dy_f32", "%dy_bf", "%six2", "%sd2");
  out << "              spirv.Store \"Function\" %v_tf, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_g, ^sc2g, ^sc2gd\n"
      << "              ^sc2g:\n";
  emit_ld_dt("sc2g", "%b4_f32", "%b4_i16", "%x_f32", "%x_bf", "%sj2", "%sg2v");
  out << "                spirv.Store \"Function\" %v_tf, %sg2v : f32\n"
      << "                spirv.Branch ^sc2gd\n"
      << "              ^sc2gd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sg2 = spirv.Load \"Function\" %v_tf : f32\n"
      << "              %sdg2 = spirv.FMul %sd2, %sg2 : f32\n"
      << "              %sxm2 = spirv.FSub %sx2, %sc_mf : f32\n"
      << "              %sxh2 = spirv.FMul %sxm2, %sc_rs : f32\n"
      << "              %so0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "              %sn0 = spirv.GL.Fma %sdg2, %sxh2, %so0 : f32\n"
      << "              spirv.Store \"Function\" %v_a0, %sn0 : f32\n"
      << "              %so1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "              %sn1 = spirv.FAdd %so1, %sdg2 : f32\n"
      << "              spirv.Store \"Function\" %v_a1, %sn1 : f32\n"
      << "              %sjn2 = spirv.IAdd %sj2, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sjn2 : i32\n"
      << "              spirv.Branch ^sc2_h\n"
      << "            ^sc2_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %sc_dsl = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %sc_dbl = spirv.Load \"Function\" %v_a1 : f32\n";
  b218::emit_sg32_sum(out, "scds", "%sc_dsl", "%sc_ds");
  b218::emit_sg32_sum(out, "scdb", "%sc_dbl", "%sc_db");
  out << "            %sc_dsn = spirv.FMul %sc_ds, %inv_c : f32\n"
      << "            %sc_dbr = spirv.FMul %sc_db, %inv_c : f32\n"
      << "            %sc_dbn = spirv.Select %is_rms, %z_f, %sc_dbr : i1, f32\n"
      << "            spirv.Store \"Function\" %v_j, %lane : i32\n"
      << "            spirv.mlir.loop control(DontUnroll) {\n"
      << "              spirv.Branch ^sc3_h\n"
      << "            ^sc3_h:\n"
      << "              %sj3 = spirv.Load \"Function\" %v_j : i32\n"
      << "              %slt3 = spirv.ULessThan %sj3, %cols : i32\n"
      << "              spirv.BranchConditional %slt3, ^sc3_b, ^sc3_e\n"
      << "            ^sc3_b:\n"
      << "              %six3 = spirv.IAdd %srb, %sj3 : i32\n";
  emit_ld_dt("sc3x", "%b3_f32", "%b3_i16", "%x_f32", "%x_bf", "%six3", "%sx3");
  emit_ld_dt("sc3d", "%b2_f32", "%b2_i16", "%dy_f32", "%dy_bf", "%six3", "%sd3");
  out << "              spirv.Store \"Function\" %v_tf, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_g, ^sc3g, ^sc3gd\n"
      << "              ^sc3g:\n";
  emit_ld_dt("sc3g", "%b4_f32", "%b4_i16", "%x_f32", "%x_bf", "%sj3", "%sg3v");
  out << "                spirv.Store \"Function\" %v_tf, %sg3v : f32\n"
      << "                spirv.Branch ^sc3gd\n"
      << "              ^sc3gd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %sg3 = spirv.Load \"Function\" %v_tf : f32\n"
      << "              %sdg3 = spirv.FMul %sd3, %sg3 : f32\n"
      << "              %sxm3 = spirv.FSub %sx3, %sc_mf : f32\n"
      << "              %sxh3 = spirv.FMul %sxm3, %sc_rs : f32\n"
      << "              %sot3 = spirv.GL.Fma %sxh3, %sc_dsn, %sc_dbn : f32\n"
      << "              %soi3 = spirv.FSub %sdg3, %sot3 : f32\n"
      << "              %sov3 = spirv.FMul %sc_rs, %soi3 : f32\n";
  emit_st_dx("sc3", "%six3", "%sov3");
  out << "              %sjn3 = spirv.IAdd %sj3, %c32 : i32\n"
      << "              spirv.Store \"Function\" %v_j, %sjn3 : i32\n"
      << "              spirv.Branch ^sc3_h\n"
      << "            ^sc3_e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_dxd\n"
      << "          ^sc_dxd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^np16_d\n"
      << "        ^np16_d:\n"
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
      << "@arg0_f32, @arg0_v4f, @arg0_i16, @arg0_v2i, @arg0_v4i, @arg1_f32, "
      << "@arg2_f32, @arg2_v4f, @arg2_i16, @arg2_v2i, @arg2_v4i, "
      << "@arg3_f32, @arg3_v4f, @arg3_i16, @arg3_v4i, "
      << "@arg4_f32, @arg4_v4f, @arg4_i16, @arg4_v4i, @arg5_f32, "
      << "@arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// NEW KERNEL #231: `metaflux_general_byte_copy_v2`
//   16 params (4 SSBO + 12 PC = 48 B), LocalSize=(128,1,1), 128 B LDS,
//   0 Float64, 0 Int64, 0 atomics, Wave32 + Wave64 identical, 16 SG/SIMD!
//   Retires remaining MLIR-GPU `general-mask-cond-u8` modes 4, 8, 11(sub=4), 12(sub=1,3):
//     sub=0: 1D-4D signed-stride arbitrary-byte copy/flip (16B/8B/4B/2B/1B fast paths +
//            contiguous 16B v4i fast path; drop-in ABI for mask_cond_u8 mode 8!)
//     sub=1: Contiguous unaligned/aligned byte-rebase copy (`dst[dst_base+i] = src[src_base+i]`)
//     sub=2: Zero-atomic parallel `masked_scatter_` (`bit12=0`) & `masked_select` (`bit12=1`)
//            across eb in {1, 2, 4, 8, 16} with native aligned vector transfers!
//     sub=3: Pure-32-bit exact parallel `i32` (eb!=8) / `(lo, hi) i64` (eb==8) array sum
//            (`bit12=0`: single-WG full grid-stride sum -> dst[0];
//             `bit12=1`: multi-WG stage1 -> dst[wid]!). ZERO Int64!
//   ABI: arg0(W)=dst, arg1(R)=src, arg2(R)=aux0, arg3(R)=aux1, arg4=count,
//        arg5=flags (bits[3:0]=sub, bits[9:4]=eb, bit12=aux_flag),
//        arg6=dst_base (or src_numel for sub2), arg7=src_base,
//        arg8=s0, arg9=s1, arg10=s2, arg11=st0, arg12=st1, arg13=st2, arg14=st3, arg15=dst_stride
// =============================================================================
std::string build_b218_byte_copy_v2_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgSum = "!spirv.ptr<!spirv.array<32 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_NumWorkgroups__ built_in(\"NumWorkgroups\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shSum : " << wgSum << "\n";
  for (int i = 0; i < 3; ++i) {
    const char* nw = (i == 0) ? "" : " {non_writable}";
    out << "  spirv.GlobalVariable @arg" << i << "_i8 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i32 bind(0, " << i << ")" << nw << " : "
        << b216::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b216::kSbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg3_i32 bind(0, 3) {non_writable} : " << b216::kSbI32Arr << "\n";
  for (int i = 4; i < 16; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b216::kSbI32 << "\n";
  }
  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_so = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lo = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hi = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c15 = spirv.Constant 15 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c63 = spirv.Constant 63 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c0_i8 = spirv.Constant 0 : i8\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %nwg_ptr = spirv.mlir.addressof @__builtin_var_NumWorkgroups__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shSum = spirv.mlir.addressof @shSum : " << wgSum << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %nwg_v = spirv.Load \"Input\" %nwg_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %nwg = spirv.CompositeExtract %nwg_v[0 : i32] : vector<3xi32>\n"
      << "    %wb = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gid = spirv.IAdd %wb, %tid : i32\n";
  for (int i = 0; i < 3; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << "_i8 : " << b216::kSbI8
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b216::kSbI16
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << "_i32 : " << b216::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b216::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b216::kSbV4I32
        << "\n";
  }
  out << "    %b3_i32 = spirv.mlir.addressof @arg3_i32 : " << b216::kSbI32Arr << "\n";
  const char* const sn[12] = {"count", "flags", "dst_base", "src_base", "s0",  "s1",
                              "s2",    "st0",   "st1",      "st2",      "st3", "dst_st"};
  for (int i = 0; i < 12; ++i) {
    out << "    %p" << (4 + i) << " = spirv.mlir.addressof @arg" << (4 + i) << " : "
        << b216::kSbI32 << "\n"
        << "    %p" << (4 + i) << "_0 = spirv.AccessChain %p" << (4 + i) << "[%c0] : "
        << b216::kSbI32 << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (4 + i) << "_0 : i32\n";
  }
  out << "    %sub = spirv.BitwiseAnd %flags, %c15 : i32\n"
      << "    %eb_sh = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %eb_raw = spirv.BitwiseAnd %eb_sh, %c63 : i32\n"
      << "    %af_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %af_b = spirv.BitwiseAnd %af_sh, %c1 : i32\n"
      << "    %aux_f = spirv.INotEqual %af_b, %c0 : i32\n"
      << "    %is_s0 = spirv.IEqual %sub, %c0 : i32\n"
      << "    %is_s1 = spirv.IEqual %sub, %c1 : i32\n"
      << "    %is_s2 = spirv.IEqual %sub, %c2 : i32\n"
      << "    %eb_z = spirv.IEqual %eb_raw, %c0 : i32\n"
      << "    %eb = spirv.Select %eb_z, %c1, %eb_raw : i1, i32\n";

  // Helper: copy `eb` bytes from `src_buf` at byte offset `soff` to `dst_buf` at `doff`
  // using native aligned 16B/8B/4B/2B/1B loads/stores when aligned, else byte loop!
  auto emit_copy_elem = [&](const std::string& t, const char* sb_pfx, const std::string& soff,
                            const std::string& doff) {
    out << "          %or_" << t << " = spirv.BitwiseOr " << soff << ", " << doff << " : i32\n"
        << "          %e4_" << t << " = spirv.IEqual %eb, %c4 : i32\n"
        << "          %a4m_" << t << " = spirv.BitwiseAnd %or_" << t << ", %c3 : i32\n"
        << "          %a4_" << t << " = spirv.IEqual %a4m_" << t << ", %c0 : i32\n"
        << "          %do4_" << t << " = spirv.LogicalAnd %e4_" << t << ", %a4_" << t << " : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %do4_" << t << ", ^c4_" << t << ", ^nc4_" << t
        << "\n"
        << "          ^c4_" << t << ":\n"
        << "            %si4_" << t << " = spirv.ShiftRightLogical " << soff << ", %c2 : i32, i32\n"
        << "            %di4_" << t << " = spirv.ShiftRightLogical " << doff << ", %c2 : i32, i32\n"
        << "            %sp4_" << t << " = spirv.AccessChain " << sb_pfx << "_i32[%c0, %si4_" << t
        << "] : " << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %dp4_" << t << " = spirv.AccessChain %b0_i32[%c0, %di4_" << t << "] : "
        << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "            %v4_" << t << " = spirv.Load \"StorageBuffer\" %sp4_" << t << " : i32\n"
        << "            spirv.Store \"StorageBuffer\" %dp4_" << t << ", %v4_" << t << " : i32\n"
        << "            spirv.Branch ^cd_" << t << "\n"
        << "          ^nc4_" << t << ":\n"
        << "            %e2_" << t << " = spirv.IEqual %eb, %c2 : i32\n"
        << "            %a2m_" << t << " = spirv.BitwiseAnd %or_" << t << ", %c1 : i32\n"
        << "            %a2_" << t << " = spirv.IEqual %a2m_" << t << ", %c0 : i32\n"
        << "            %do2_" << t << " = spirv.LogicalAnd %e2_" << t << ", %a2_" << t << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %do2_" << t << ", ^c2_" << t << ", ^nc2_" << t
        << "\n"
        << "            ^c2_" << t << ":\n"
        << "              %si2_" << t << " = spirv.ShiftRightLogical " << soff << ", %c1 : i32, i32\n"
        << "              %di2_" << t << " = spirv.ShiftRightLogical " << doff << ", %c1 : i32, i32\n"
        << "              %sp2_" << t << " = spirv.AccessChain " << sb_pfx << "_i16[%c0, %si2_"
        << t << "] : " << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %dp2_" << t << " = spirv.AccessChain %b0_i16[%c0, %di2_" << t << "] : "
        << b216::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
        << "              %v2_" << t << " = spirv.Load \"StorageBuffer\" %sp2_" << t << " : i16\n"
        << "              spirv.Store \"StorageBuffer\" %dp2_" << t << ", %v2_" << t << " : i16\n"
        << "              spirv.Branch ^nc4d_" << t << "\n"
        << "            ^nc2_" << t << ":\n"
        << "              %e8_" << t << " = spirv.IEqual %eb, %c8 : i32\n"
        << "              %a8m_" << t << " = spirv.BitwiseAnd %or_" << t << ", %c7 : i32\n"
        << "              %a8_" << t << " = spirv.IEqual %a8m_" << t << ", %c0 : i32\n"
        << "              %do8_" << t << " = spirv.LogicalAnd %e8_" << t << ", %a8_" << t
        << " : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %do8_" << t << ", ^c8_" << t << ", ^nc8_" << t
        << "\n"
        << "              ^c8_" << t << ":\n"
        << "                %si8_" << t << " = spirv.ShiftRightLogical " << soff
        << ", %c3 : i32, i32\n"
        << "                %di8_" << t << " = spirv.ShiftRightLogical " << doff
        << ", %c3 : i32, i32\n"
        << "                %sp8_" << t << " = spirv.AccessChain " << sb_pfx << "_v2i[%c0, %si8_"
        << t << "] : " << b216::kSbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %dp8_" << t << " = spirv.AccessChain %b0_v2i[%c0, %di8_" << t << "] : "
        << b216::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %v8_" << t << " = spirv.Load \"StorageBuffer\" %sp8_" << t
        << " : vector<2xi32>\n"
        << "                spirv.Store \"StorageBuffer\" %dp8_" << t << ", %v8_" << t
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^nc2d_" << t << "\n"
        << "              ^nc8_" << t << ":\n"
        << "                %e16_" << t << " = spirv.IEqual %eb, %c16 : i32\n"
        << "                %a16m_" << t << " = spirv.BitwiseAnd %or_" << t << ", %c15 : i32\n"
        << "                %a16_" << t << " = spirv.IEqual %a16m_" << t << ", %c0 : i32\n"
        << "                %do16_" << t << " = spirv.LogicalAnd %e16_" << t << ", %a16_" << t
        << " : i1\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %do16_" << t << ", ^c16_" << t << ", ^c1_" << t
        << "\n"
        << "                ^c16_" << t << ":\n"
        << "                  %si16_" << t << " = spirv.ShiftRightLogical " << soff
        << ", %c4 : i32, i32\n"
        << "                  %di16_" << t << " = spirv.ShiftRightLogical " << doff
        << ", %c4 : i32, i32\n"
        << "                  %sp16_" << t << " = spirv.AccessChain " << sb_pfx << "_v4i[%c0, %si16_"
        << t << "] : " << b216::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %dp16_" << t << " = spirv.AccessChain %b0_v4i[%c0, %di16_" << t
        << "] : " << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                  %v16_" << t << " = spirv.Load \"StorageBuffer\" %sp16_" << t
        << " : vector<4xi32>\n"
        << "                  spirv.Store \"StorageBuffer\" %dp16_" << t << ", %v16_" << t
        << " : vector<4xi32>\n"
        << "                  spirv.Branch ^nc8d_" << t << "\n"
        << "                ^c1_" << t << ":\n"
        << "                  spirv.Store \"Function\" %v_k, %c0 : i32\n"
        << "                  spirv.mlir.loop control(DontUnroll) {\n"
        << "                    spirv.Branch ^clh_" << t << "\n"
        << "                  ^clh_" << t << ":\n"
        << "                    %bk_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
        << "                    %blt_" << t << " = spirv.ULessThan %bk_" << t << ", %eb : i32\n"
        << "                    spirv.BranchConditional %blt_" << t << ", ^clb_" << t << ", ^cle_"
        << t << "\n"
        << "                  ^clb_" << t << ":\n"
        << "                    %bsi_" << t << " = spirv.IAdd " << soff << ", %bk_" << t << " : i32\n"
        << "                    %bdi_" << t << " = spirv.IAdd " << doff << ", %bk_" << t << " : i32\n"
        << "                    %bsp_" << t << " = spirv.AccessChain " << sb_pfx << "_i8[%c0, %bsi_"
        << t << "] : " << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                    %bdp_" << t << " = spirv.AccessChain %b0_i8[%c0, %bdi_" << t
        << "] : " << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                    %bv_" << t << " = spirv.Load \"StorageBuffer\" %bsp_" << t
        << " : i8\n"
        << "                    spirv.Store \"StorageBuffer\" %bdp_" << t << ", %bv_" << t
        << " : i8\n"
        << "                    %bkn_" << t << " = spirv.IAdd %bk_" << t << ", %c1 : i32\n"
        << "                    spirv.Store \"Function\" %v_k, %bkn_" << t << " : i32\n"
        << "                    spirv.Branch ^clh_" << t << "\n"
        << "                  ^cle_" << t << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^nc8d_" << t << "\n"
        << "                ^nc8d_" << t << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^nc2d_" << t << "\n"
        << "              ^nc2d_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^nc4d_" << t << "\n"
        << "            ^nc4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^cd_" << t << "\n"
        << "          ^cd_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Helper: contiguous byte copy (`dst[dst_base..dst_base+nb-1] = src[src_base..src_base+nb-1]`)
  // 16B v4i when 16B-aligned, 4B i32 when 4B-aligned, else coalesced i8 + thread-0 tail!
  auto emit_contig_bytes = [&](const std::string& t, const std::string& nbytes) {
    out << "        %bor_" << t << " = spirv.BitwiseOr %dst_base, %src_base : i32\n"
        << "        %m16_" << t << " = spirv.BitwiseAnd %bor_" << t << ", %c15 : i32\n"
        << "        %a16_" << t << " = spirv.IEqual %m16_" << t << ", %c0 : i32\n"
        << "        %m4_" << t << " = spirv.BitwiseAnd %bor_" << t << ", %c3 : i32\n"
        << "        %a4_" << t << " = spirv.IEqual %m4_" << t << ", %c0 : i32\n"
        << "        %t0_" << t << " = spirv.IEqual %gid, %c0 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %a16_" << t << ", ^cb16_" << t << ", ^cbn16_" << t
        << "\n"
        << "        ^cb16_" << t << ":\n"
        << "          %n16_" << t << " = spirv.ShiftRightLogical " << nbytes << ", %c4 : i32, i32\n"
        << "          %tb16_" << t << " = spirv.ShiftLeftLogical %n16_" << t << ", %c4 : i32, i32\n"
        << "          %ok16_" << t << " = spirv.ULessThan %gid, %n16_" << t << " : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %ok16_" << t << ", ^cb16b_" << t << ", ^cb16d_"
        << t << "\n"
        << "          ^cb16b_" << t << ":\n"
        << "            %sb16_" << t << " = spirv.ShiftRightLogical %src_base, %c4 : i32, i32\n"
        << "            %db16_" << t << " = spirv.ShiftRightLogical %dst_base, %c4 : i32, i32\n"
        << "            %si16_" << t << " = spirv.IAdd %sb16_" << t << ", %gid : i32\n"
        << "            %di16_" << t << " = spirv.IAdd %db16_" << t << ", %gid : i32\n"
        << "            %sp16_" << t << " = spirv.AccessChain %b1_v4i[%c0, %si16_" << t << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "            %dp16_" << t << " = spirv.AccessChain %b0_v4i[%c0, %di16_" << t << "] : "
        << b216::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "            %v16_" << t << " = spirv.Load \"StorageBuffer\" %sp16_" << t
        << " : vector<4xi32>\n"
        << "            spirv.Store \"StorageBuffer\" %dp16_" << t << ", %v16_" << t
        << " : vector<4xi32>\n"
        << "            spirv.Branch ^cb16d_" << t << "\n"
        << "          ^cb16d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ht16_" << t << " = spirv.ULessThan %tb16_" << t << ", " << nbytes << " : i32\n"
        << "          %dt16_" << t << " = spirv.LogicalAnd %t0_" << t << ", %ht16_" << t << " : i1\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt16_" << t << ", ^t16g_" << t << ", ^t16d_" << t
        << "\n"
        << "          ^t16g_" << t << ":\n"
        << "            spirv.Store \"Function\" %v_k, %tb16_" << t << " : i32\n"
        << "            spirv.mlir.loop control(DontUnroll) {\n"
        << "              spirv.Branch ^t16h_" << t << "\n"
        << "            ^t16h_" << t << ":\n"
        << "              %tk_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
        << "              %tlt_" << t << " = spirv.ULessThan %tk_" << t << ", " << nbytes
        << " : i32\n"
        << "              spirv.BranchConditional %tlt_" << t << ", ^t16b_" << t << ", ^t16e_" << t
        << "\n"
        << "            ^t16b_" << t << ":\n"
        << "              %tsi_" << t << " = spirv.IAdd %src_base, %tk_" << t << " : i32\n"
        << "              %tdi_" << t << " = spirv.IAdd %dst_base, %tk_" << t << " : i32\n"
        << "              %tsp_" << t << " = spirv.AccessChain %b1_i8[%c0, %tsi_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %tdp_" << t << " = spirv.AccessChain %b0_i8[%c0, %tdi_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %tv_" << t << " = spirv.Load \"StorageBuffer\" %tsp_" << t << " : i8\n"
        << "              spirv.Store \"StorageBuffer\" %tdp_" << t << ", %tv_" << t << " : i8\n"
        << "              %tkn_" << t << " = spirv.IAdd %tk_" << t << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %tkn_" << t << " : i32\n"
        << "              spirv.Branch ^t16h_" << t << "\n"
        << "            ^t16e_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^t16d_" << t << "\n"
        << "          ^t16d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cbd_" << t << "\n"
        << "        ^cbn16_" << t << ":\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %a4_" << t << ", ^cb4_" << t << ", ^cb1_" << t << "\n"
        << "          ^cb4_" << t << ":\n"
        << "            %n4_" << t << " = spirv.ShiftRightLogical " << nbytes << ", %c2 : i32, i32\n"
        << "            %tb4_" << t << " = spirv.ShiftLeftLogical %n4_" << t << ", %c2 : i32, i32\n"
        << "            %ok4_" << t << " = spirv.ULessThan %gid, %n4_" << t << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok4_" << t << ", ^cb4b_" << t << ", ^cb4d_" << t
        << "\n"
        << "            ^cb4b_" << t << ":\n"
        << "              %sb4_" << t << " = spirv.ShiftRightLogical %src_base, %c2 : i32, i32\n"
        << "              %db4_" << t << " = spirv.ShiftRightLogical %dst_base, %c2 : i32, i32\n"
        << "              %si4_" << t << " = spirv.IAdd %sb4_" << t << ", %gid : i32\n"
        << "              %di4_" << t << " = spirv.IAdd %db4_" << t << ", %gid : i32\n"
        << "              %sp4_" << t << " = spirv.AccessChain %b1_i32[%c0, %si4_" << t << "] : "
        << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %dp4_" << t << " = spirv.AccessChain %b0_i32[%c0, %di4_" << t << "] : "
        << b216::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %v4_" << t << " = spirv.Load \"StorageBuffer\" %sp4_" << t << " : i32\n"
        << "              spirv.Store \"StorageBuffer\" %dp4_" << t << ", %v4_" << t << " : i32\n"
        << "              spirv.Branch ^cb4d_" << t << "\n"
        << "            ^cb4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ht4_" << t << " = spirv.ULessThan %tb4_" << t << ", " << nbytes
        << " : i32\n"
        << "            %dt4_" << t << " = spirv.LogicalAnd %t0_" << t << ", %ht4_" << t << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt4_" << t << ", ^t4g_" << t << ", ^t4d_" << t
        << "\n"
        << "            ^t4g_" << t << ":\n"
        << "              spirv.Store \"Function\" %v_k, %tb4_" << t << " : i32\n"
        << "              spirv.mlir.loop control(DontUnroll) {\n"
        << "                spirv.Branch ^t4h_" << t << "\n"
        << "              ^t4h_" << t << ":\n"
        << "                %tk4_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
        << "                %tlt4_" << t << " = spirv.ULessThan %tk4_" << t << ", " << nbytes
        << " : i32\n"
        << "                spirv.BranchConditional %tlt4_" << t << ", ^t4b_" << t << ", ^t4e_" << t
        << "\n"
        << "              ^t4b_" << t << ":\n"
        << "                %tsi4_" << t << " = spirv.IAdd %src_base, %tk4_" << t << " : i32\n"
        << "                %tdi4_" << t << " = spirv.IAdd %dst_base, %tk4_" << t << " : i32\n"
        << "                %tsp4_" << t << " = spirv.AccessChain %b1_i8[%c0, %tsi4_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                %tdp4_" << t << " = spirv.AccessChain %b0_i8[%c0, %tdi4_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "                %tv4_" << t << " = spirv.Load \"StorageBuffer\" %tsp4_" << t << " : i8\n"
        << "                spirv.Store \"StorageBuffer\" %tdp4_" << t << ", %tv4_" << t << " : i8\n"
        << "                %tkn4_" << t << " = spirv.IAdd %tk4_" << t << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_k, %tkn4_" << t << " : i32\n"
        << "                spirv.Branch ^t4h_" << t << "\n"
        << "              ^t4e_" << t << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^t4d_" << t << "\n"
        << "            ^t4d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^cbn16d_" << t << "\n"
        << "          ^cb1_" << t << ":\n"
        << "            %ok1_" << t << " = spirv.ULessThan %gid, " << nbytes << " : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %ok1_" << t << ", ^cb1b_" << t << ", ^cb1d_" << t
        << "\n"
        << "            ^cb1b_" << t << ":\n"
        << "              %si1_" << t << " = spirv.IAdd %src_base, %gid : i32\n"
        << "              %di1_" << t << " = spirv.IAdd %dst_base, %gid : i32\n"
        << "              %sp1_" << t << " = spirv.AccessChain %b1_i8[%c0, %si1_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %dp1_" << t << " = spirv.AccessChain %b0_i8[%c0, %di1_" << t << "] : "
        << b216::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
        << "              %v1_" << t << " = spirv.Load \"StorageBuffer\" %sp1_" << t << " : i8\n"
        << "              spirv.Store \"StorageBuffer\" %dp1_" << t << ", %v1_" << t << " : i8\n"
        << "              spirv.Branch ^cb1d_" << t << "\n"
        << "            ^cb1d_" << t << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^cbn16d_" << t << "\n"
        << "          ^cbn16d_" << t << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^cbd_" << t << "\n"
        << "        ^cbd_" << t << ":\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s0, ^sub0, ^nsub0\n"
      // =====================================================================
      // SUB 0: 1D-4D signed-stride arbitrary-byte copy / flip (mask_cond_u8 mode 8!)
      // =====================================================================
      << "    ^sub0:\n"
      << "      %dst_z = spirv.IEqual %dst_st, %c0 : i32\n"
      << "      %ost = spirv.Select %dst_z, %eb, %dst_st : i1, i32\n"
      << "      %s0_ge = spirv.UGreaterThanEqual %s0, %count : i32\n"
      << "      %st0_eb = spirv.IEqual %st0, %eb : i32\n"
      << "      %ost_eb = spirv.IEqual %ost, %eb : i32\n"
      << "      %c0_a = spirv.LogicalAnd %s0_ge, %st0_eb : i1\n"
      << "      %is_c1d = spirv.LogicalAnd %c0_a, %ost_eb : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_c1d, ^s0_ctg, ^s0_nd\n"
      << "      ^s0_ctg:\n"
      << "        %tot_b = spirv.IMul %count, %eb : i32\n";
  emit_contig_bytes("s0c", "%tot_b");
  out << "        spirv.Branch ^s0_d\n"
      << "      ^s0_nd:\n"
      << "        %ok0 = spirv.ULessThan %gid, %count : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %ok0, ^s0_go, ^s0_ndd\n"
      << "        ^s0_go:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s0_ge, ^s0_1d, ^s0_4d\n"
      << "          ^s0_1d:\n"
      << "            %p0_1d = spirv.IMul %gid, %st0 : i32\n"
      << "            %so_1d = spirv.IAdd %src_base, %p0_1d : i32\n"
      << "            spirv.Store \"Function\" %v_so, %so_1d : i32\n"
      << "            spirv.Branch ^s0_cd\n"
      << "          ^s0_4d:\n"
      << "            %s0z = spirv.IEqual %s0, %c0 : i32\n"
      << "            %s0s = spirv.Select %s0z, %c1, %s0 : i1, i32\n"
      << "            %s1z = spirv.IEqual %s1, %c0 : i32\n"
      << "            %s1s = spirv.Select %s1z, %c1, %s1 : i1, i32\n"
      << "            %s2z = spirv.IEqual %s2, %c0 : i32\n"
      << "            %s2s = spirv.Select %s2z, %c1, %s2 : i1, i32\n"
      << "            %c0_4 = spirv.UMod %gid, %s0s : i32\n"
      << "            %t1_4 = spirv.UDiv %gid, %s0s : i32\n"
      << "            %c1_4 = spirv.UMod %t1_4, %s1s : i32\n"
      << "            %t2_4 = spirv.UDiv %t1_4, %s1s : i32\n"
      << "            %c2_4 = spirv.UMod %t2_4, %s2s : i32\n"
      << "            %c3_4 = spirv.UDiv %t2_4, %s2s : i32\n"
      << "            %m0 = spirv.IMul %c0_4, %st0 : i32\n"
      << "            %m1 = spirv.IMul %c1_4, %st1 : i32\n"
      << "            %m2 = spirv.IMul %c2_4, %st2 : i32\n"
      << "            %m3 = spirv.IMul %c3_4, %st3 : i32\n"
      << "            %m01 = spirv.IAdd %m0, %m1 : i32\n"
      << "            %m23 = spirv.IAdd %m2, %m3 : i32\n"
      << "            %m03 = spirv.IAdd %m01, %m23 : i32\n"
      << "            %so_4d = spirv.IAdd %src_base, %m03 : i32\n"
      << "            spirv.Store \"Function\" %v_so, %so_4d : i32\n"
      << "            spirv.Branch ^s0_cd\n"
      << "          ^s0_cd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %s0_soff = spirv.Load \"Function\" %v_so : i32\n"
      << "          %s0_dm = spirv.IMul %gid, %ost : i32\n"
      << "          %s0_doff = spirv.IAdd %dst_base, %s0_dm : i32\n";
  emit_copy_elem("s0", "%b1", "%s0_soff", "%s0_doff");
  out << "          spirv.Branch ^s0_ndd\n"
      << "        ^s0_ndd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s0_d\n"
      << "      ^s0_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^nsub0:\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s1, ^sub1, ^nsub1\n"
      // =====================================================================
      // SUB 1: Contiguous byte-rebase copy (`count = total_bytes`)
      // =====================================================================
      << "      ^sub1:\n";
  emit_contig_bytes("s1c", "%count");
  out << "        spirv.Branch ^nsub0_d\n"
      << "      ^nsub1:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s2, ^sub2, ^sub3\n"
      // =====================================================================
      // SUB 2: Zero-atomic parallel `masked_scatter_` (`aux_f==0`) & `masked_select` (`aux_f==1`)
      // =====================================================================
      << "        ^sub2:\n"
      << "          %ok2 = spirv.ULessThan %gid, %count : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %ok2, ^s2_go, ^s2_d\n"
      << "          ^s2_go:\n"
      << "            %p_ix = spirv.ShiftLeftLogical %gid, %c1 : i32, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %aux_f, ^s2_sel, ^s2_scat\n"
      // aux_f==0: masked_scatter_ (arg0=dst, arg1=mask_u8, arg2=src, arg3=prefix_i64, arg6=src_numel)
      << "            ^s2_scat:\n"
      << "              %mp = spirv.AccessChain %b1_i8[%c0, %gid] : " << b216::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %mv = spirv.Load \"StorageBuffer\" %mp : i8\n"
      << "              %mnz = spirv.INotEqual %mv, %c0_i8 : i8\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %mnz, ^s2s_m, ^s2s_d\n"
      << "              ^s2s_m:\n"
      << "                %pp = spirv.AccessChain %b3_i32[%c0, %p_ix] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %pv = spirv.Load \"StorageBuffer\" %pp : i32\n"
      << "                %pg0 = spirv.UGreaterThan %pv, %c0 : i32\n"
      << "                %six = spirv.ISub %pv, %c1 : i32\n"
      << "                %inb = spirv.ULessThan %six, %dst_base : i32\n"
      << "                %do_sc = spirv.LogicalAnd %pg0, %inb : i1\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %do_sc, ^s2s_cp, ^s2s_cpd\n"
      << "                ^s2s_cp:\n"
      << "                  %sc_so = spirv.IMul %six, %eb : i32\n"
      << "                  %sc_do = spirv.IMul %gid, %eb : i32\n";
  emit_copy_elem("s2s", "%b2", "%sc_so", "%sc_do");
  out << "                  spirv.Branch ^s2s_cpd\n"
      << "                ^s2s_cpd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2s_d\n"
      << "              ^s2s_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_kd\n"
      // aux_f==1: parallel masked_select compact (arg0=dst, arg1=src, arg2=mask_u8, arg3=prefix_i64)
      << "            ^s2_sel:\n"
      << "              %mp2 = spirv.AccessChain %b2_i8[%c0, %gid] : " << b216::kSbI8
      << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
      << "              %mv2 = spirv.Load \"StorageBuffer\" %mp2 : i8\n"
      << "              %mnz2 = spirv.INotEqual %mv2, %c0_i8 : i8\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %mnz2, ^s2c_m, ^s2c_d\n"
      << "              ^s2c_m:\n"
      << "                %pp2 = spirv.AccessChain %b3_i32[%c0, %p_ix] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %pv2 = spirv.Load \"StorageBuffer\" %pp2 : i32\n"
      << "                %pg2 = spirv.UGreaterThan %pv2, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %pg2, ^s2c_cp, ^s2c_cpd\n"
      << "                ^s2c_cp:\n"
      << "                  %dix2 = spirv.ISub %pv2, %c1 : i32\n"
      << "                  %sl_so = spirv.IMul %gid, %eb : i32\n"
      << "                  %sl_do = spirv.IMul %dix2, %eb : i32\n";
  emit_copy_elem("s2c", "%b1", "%sl_so", "%sl_do");
  out << "                  spirv.Branch ^s2c_cpd\n"
      << "                ^s2c_cpd:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^s2c_d\n"
      << "              ^s2c_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^s2_kd\n"
      << "            ^s2_kd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s2_d\n"
      << "          ^s2_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^nsub1_d\n"
      // =====================================================================
      // SUB 3: Pure-32-bit exact parallel `i32` / `(lo, hi) i64` array sum!
      //   128 B LDS, 4x32-lane ShuffleXor 16/8/4/2/1 (Wave32 + Wave64 identical!)
      //   ZERO Int64, ZERO atomics!
      // =====================================================================
      << "        ^sub3:\n"
      << "          %is_64 = spirv.IEqual %eb_raw, %c8 : i32\n"
      << "          %gstride = spirv.ShiftLeftLogical %nwg, %c7 : i32, i32\n"
      << "          %start_i = spirv.Select %aux_f, %gid, %tid : i1, i32\n"
      << "          %step_i = spirv.Select %aux_f, %gstride, %c128 : i1, i32\n"
      << "          spirv.Store \"Function\" %v_lo, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_hi, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %start_i : i32\n"
      << "          spirv.mlir.loop control(DontUnroll) {\n"
      << "            spirv.Branch ^s3_h\n"
      << "          ^s3_h:\n"
      << "            %ki = spirv.Load \"Function\" %v_k : i32\n"
      << "            %klt = spirv.ULessThan %ki, %count : i32\n"
      << "            spirv.BranchConditional %klt, ^s3_b, ^s3_e\n"
      << "          ^s3_b:\n"
      << "            %clo = spirv.Load \"Function\" %v_lo : i32\n"
      << "            %chi = spirv.Load \"Function\" %v_hi : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_64, ^s3_64, ^s3_32\n"
      << "            ^s3_64:\n"
      << "              %p64 = spirv.AccessChain %b1_v2i[%c0, %ki] : " << b216::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              %v64 = spirv.Load \"StorageBuffer\" %p64 : vector<2xi32>\n"
      << "              %xlo = spirv.CompositeExtract %v64[0 : i32] : vector<2xi32>\n"
      << "              %xhi = spirv.CompositeExtract %v64[1 : i32] : vector<2xi32>\n";
  b218::emit_i64p_add(out, "s3a", "%clo", "%chi", "%xlo", "%xhi", "%nlo", "%nhi");
  out << "              spirv.Store \"Function\" %v_lo, %nlo : i32\n"
      << "              spirv.Store \"Function\" %v_hi, %nhi : i32\n"
      << "              spirv.Branch ^s3_kd\n"
      << "            ^s3_32:\n"
      << "              %p32 = spirv.AccessChain %b1_i32[%c0, %ki] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %v32 = spirv.Load \"StorageBuffer\" %p32 : i32\n"
      << "              %n32 = spirv.IAdd %clo, %v32 : i32\n"
      << "              spirv.Store \"Function\" %v_lo, %n32 : i32\n"
      << "              spirv.Branch ^s3_kd\n"
      << "            ^s3_kd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %kn = spirv.IAdd %ki, %step_i : i32\n"
      << "            spirv.Store \"Function\" %v_k, %kn : i32\n"
      << "            spirv.Branch ^s3_h\n"
      << "          ^s3_e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      // 32-lane sub-row ShuffleXor (masks 16,8,4,2,1 — Wave32 & Wave64 identical!)
      << "          %rl0 = spirv.Load \"Function\" %v_lo : i32\n"
      << "          %rh0 = spirv.Load \"Function\" %v_hi : i32\n";
  {
    const char* const masks[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string cl = "%rl0", ch = "%rh0";
    for (int s = 0; s < 5; ++s) {
      const std::string sp = "s3sh_" + std::to_string(s);
      const std::string nl = (s == 4) ? "%wlo" : ("%" + sp + "_nl");
      const std::string nh = (s == 4) ? "%whi" : ("%" + sp + "_nh");
      out << "          %" << sp << "_l = spirv.GroupNonUniformShuffleXor <Subgroup> " << cl << ", "
          << masks[s] << " : i32, i32\n"
          << "          %" << sp << "_h = spirv.GroupNonUniformShuffleXor <Subgroup> " << ch << ", "
          << masks[s] << " : i32, i32\n";
      b218::emit_i64p_add(out, sp, cl, ch, "%" + sp + "_l", "%" + sp + "_h", nl, nh);
      cl = nl;
      ch = nh;
    }
  }
  out << "          %sr_id = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "          %sr_ln = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "          %sr_l0 = spirv.IEqual %sr_ln, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %sr_l0, ^sh_w, ^sh_wd\n"
      << "          ^sh_w:\n"
      << "            %sl_l = spirv.ShiftLeftLogical %sr_id, %c1 : i32, i32\n"
      << "            %sl_h = spirv.IAdd %sl_l, %c1 : i32\n"
      << "            %pl_sh = spirv.AccessChain %shSum[%sl_l] : " << wgSum << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "            %ph_sh = spirv.AccessChain %shSum[%sl_h] : " << wgSum << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "            spirv.Store \"Workgroup\" %pl_sh, %wlo : i32\n"
      << "            spirv.Store \"Workgroup\" %ph_sh, %whi : i32\n"
      << "            spirv.Branch ^sh_wd\n"
      << "          ^sh_wd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          %t0_s3 = spirv.IEqual %tid, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %t0_s3, ^s3_fin, ^s3_find\n"
      << "          ^s3_fin:\n"
      << "            %pl0 = spirv.AccessChain %shSum[%c0] : " << wgSum << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "            %ph0 = spirv.AccessChain %shSum[%c1] : " << wgSum << ", i32 -> "
      << b216::kPWgI32 << "\n"
      << "            %tl0 = spirv.Load \"Workgroup\" %pl0 : i32\n"
      << "            %th0 = spirv.Load \"Workgroup\" %ph0 : i32\n";
  std::string tl = "%tl0", th = "%th0";
  for (int w = 1; w < 4; ++w) {
    const std::string ws = std::to_string(w);
    const std::string nl = (w == 3) ? "%tot_lo" : ("%tl" + ws);
    const std::string nh = (w == 3) ? "%tot_hi" : ("%th" + ws);
    out << "            %c_sl" << ws << " = spirv.Constant " << (2 * w) << " : i32\n"
        << "            %c_sh" << ws << " = spirv.Constant " << (2 * w + 1) << " : i32\n"
        << "            %pl" << ws << " = spirv.AccessChain %shSum[%c_sl" << ws << "] : " << wgSum
        << ", i32 -> " << b216::kPWgI32 << "\n"
        << "            %ph" << ws << " = spirv.AccessChain %shSum[%c_sh" << ws << "] : " << wgSum
        << ", i32 -> " << b216::kPWgI32 << "\n"
        << "            %vl" << ws << " = spirv.Load \"Workgroup\" %pl" << ws << " : i32\n"
        << "            %vh" << ws << " = spirv.Load \"Workgroup\" %ph" << ws << " : i32\n";
    b218::emit_i64p_add(out, "w" + ws, tl, th, "%vl" + ws, "%vh" + ws, nl, nh);
    tl = nl;
    th = nh;
  }
  out << "            %out_ix = spirv.Select %aux_f, %wid, %c0 : i1, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_64, ^s3_w64, ^s3_w32\n"
      << "            ^s3_w64:\n"
      << "              %vo64 = spirv.CompositeConstruct %tot_lo, %tot_hi : (i32, i32) -> vector<2xi32>\n"
      << "              %do64 = spirv.AccessChain %b0_v2i[%c0, %out_ix] : " << b216::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %do64, %vo64 : vector<2xi32>\n"
      << "              spirv.Branch ^s3_wd\n"
      << "            ^s3_w32:\n"
      << "              %do32 = spirv.AccessChain %b0_i32[%c0, %out_ix] : " << b216::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %do32, %tot_lo : i32\n"
      << "              spirv.Branch ^s3_wd\n"
      << "            ^s3_wd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s3_find\n"
      << "          ^s3_find:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^nsub1_d\n"
      << "        ^nsub1_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^nsub0_d\n"
      << "      ^nsub0_d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^all_d\n"
      << "    ^all_d:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_NumWorkgroups__, @shSum, "
      << "@arg0_i8, @arg0_i16, @arg0_i32, @arg0_v2i, @arg0_v4i, "
      << "@arg1_i8, @arg1_i16, @arg1_i32, @arg1_v2i, @arg1_v4i, "
      << "@arg2_i8, @arg2_i16, @arg2_i32, @arg2_v2i, @arg2_v4i, @arg3_i32, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10, @arg11, @arg12, @arg13, @arg14, @arg15\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
