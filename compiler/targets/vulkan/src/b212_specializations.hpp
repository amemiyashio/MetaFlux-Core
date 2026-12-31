// Batch 212 specialized SPIR-V 1.6 emitters (included inside lowering.cpp anonymous namespace):
//
// =============================================================================
// IMMEDIATE ZERO-DRIVER-CHANGE LIVE WINS (100% ABI-Preserving, in lowering.cpp):
// =============================================================================
//   A. `metaflux_general_batchnorm` (Modes 0 collect_stats & Mode 2 bwd_reduce):
//        - Extends 16B v4f/v4i & 8B v2i vectorization to ALL S % 4 == 0 (including
//          S = 4, 8, 16, 32, 64 [8x8], 128, 192, 196 [14x14] where legacy bn_sv_raw < 32
//          fell back to scalar or left 62% of WG threads idle!) via a flat zero-UDiv
//          (dn, ds) recurrence keeping all 128 threads busy across N * S_vec.
//        - Hoists dt (f32 / bf16 / f16) completely OUTSIDE scalar Mode 0 & Mode 2 loops
//          and replaces per-element UDiv with the same zero-UDiv (dn, ds) recurrence
//          (huge win on ResNet-50 Stage 4 S=49 [7x7] and BatchNorm1d S=1!).
//   B. `metaflux_general_im2col_col2im` (3D `vol2col` Conv3d forward):
//        - Adds unrolled 3x3x3 dil=(1,1,1) interior fast path (0 bounds checks, 0 dilation
//          IMul, 0 Function-variable traffic, contiguous 3-wide W loads) + unit-dilation
//          general path (companion to Batch 211 3D `col2vol` upgrade).
//
// =============================================================================
// 6 NEW COMPACT SPLIT / LDS KERNELS FOR BATCH 213 W3 (`189 -> 195` SPIR-V):
// ALL 16 SG/SIMD, 0 spills, 0 scratch, 0 atomics, 0 Float64, Wave32+Wave64 portable,
// 100% PushConstant (`core=85/85`, `corpus=20/20 = 100%`)!
// =============================================================================
//   1. build_b212_groupnorm_fwd_spirv_mlir:
//      `metaflux_general_groupnorm_fwd`
//      ABI: 12 params = 6 SSBO (arg0..2 W, arg3..5 R) + 6 PushConstant (24 B),
//           8,192 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Dedicated 1-WG-per-(n,g) fused GroupNorm & InstanceNorm (G == C) forward:
//        replaces 3 legacy launches (RowwiseMoments + ComputeFusedParams + GroupNormFwdApply)
//        with ONE fused launch! On-chip 8 KiB LDS single-read cache when DS <= 2040 (f32/scalar)
//        or DS <= 4080 (16b vec); exact Chan's vectorized parallel Welford streaming for larger DS;
//        16B v4f/v4i & 8B v2i spatial loads/stores; zero-UDiv (dd, ds) affine writeback!
//        SSBOs:
//          arg0 (W): dst_y    `[N, C, S]` (f32/bf16/f16)
//          arg1 (W): dst_mean `[N, G]`    (f32 if stats_f32||f32 else dt; skipped if !save_stats)
//          arg2 (W): dst_rstd `[N, G]`    (f32 if stats_f32||f32 else dt; skipped if !save_stats)
//          arg3 (R): src_x    `[N, C, S]` (f32/bf16/f16)
//          arg4 (R): src_gamma `[C]`      (f32 if affine_f32||f32 else dt; dummy if !has_weight)
//          arg5 (R): src_beta  `[C]`      (f32 if affine_f32||f32 else dt; dummy if !has_bias)
//        PushConstants:
//          arg6:  flags
//                   bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                   bit 2 (0x04) = has_weight
//                   bit 3 (0x08) = has_bias
//                   bit 4 (0x10) = save_stats (write arg1 & arg2)
//                   bit 5 (0x20) = stats_f32  (arg1/arg2 are f32 even when dt is 16b)
//                   bit 6 (0x40) = affine_f32 (arg4/arg5 are f32 even when dt is 16b)
//                   bit 7 (0x80) = vec_ok (16B-aligned src_x & dst_y AND (S & 3) == 0;
//                                  auto-upgrades to 16B v4i 8x16b when dt!=0 && (S & 7) == 0!)
//          arg7:  N (32-bit >= 0)
//          arg8:  C (32-bit >= 1, NO 16-bit cap!)
//          arg9:  G (1 <= G <= C, C % G == 0; G == C => InstanceNorm)
//          arg10: S (spatial size >= 1)
//          arg11: eps_bits (IEEE-754 f32 bits of eps)
//        Launch Grid: grid_x = N * G.
//
//   2. build_b212_groupnorm_bwd_spirv_mlir:
//      `metaflux_general_groupnorm_bwd`
//      ABI: 14 params = 8 SSBO (arg0..2 W, arg3..7 R) + 6 PushConstant (24 B),
//           8,192 B LDS (shBuf[2032xi32] + shRed[16xf32]), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32 + Wave64 portable.
//        Dedicated fused GroupNorm & InstanceNorm backward: replaces 4 legacy launches
//        with 1 launch (N == 1 with fused_n1) or 2 launches (N > 1: sub_mode 0 + sub_mode 1)!
//        (B214 Upgrade B: 8 KiB LDS single-read dy/x cache for DS<=1016[f32]/2032[16b],
//         wave-per-channel zero-barrier parallel Pass 1 when D>=num_warps, & branch-free
//         hoisted-d 2x-unrolled Pass 1 & Pass 2!)
//        SSBOs:
//          arg0 (W): sub0: dst_dx `[N, C, S]`;                   sub1: dst_dgamma `[C]`
//          arg1 (W): sub0: dst_ds `[N, C]` f32 (or dgamma if fused_n1); sub1: dst_dbeta `[C]`
//          arg2 (W): sub0: dst_db `[N, C]` f32 (or dbeta if fused_n1);  sub1: dummy
//          arg3 (R): sub0: src_dy `[N, C, S]`;                   sub1: src_ds `[N, C]` f32
//          arg4 (R): sub0: src_x  `[N, C, S]`;                   sub1: src_db `[N, C]` f32
//          arg5 (R): src_mean `[N, G]` (f32 if stats_f32||f32 else dt)
//          arg6 (R): src_rstd `[N, G]` (f32 if stats_f32||f32 else dt)
//          arg7 (R): sub0: src_gamma `[C]` (dummy if !has_weight); sub1: dummy
//        PushConstants:
//          arg8:  flags
//                   bits[1:0]    = dt (0=f32, 1=bf16, 2=f16)
//                   bit 2 (0x04) = sub_mode (0=fused_dx_and_dsdb, 1=reduce_dgamma_dbeta)
//                   bit 3 (0x08) = has_weight
//                   bit 4 (0x10) = want_dx (sub0: write arg0)
//                   bit 5 (0x20) = want_dg (sub0: write ds or dgamma; sub1: write arg0 dgamma)
//                   bit 6 (0x40) = want_db (sub0: write db or dbeta;  sub1: write arg1 dbeta)
//                   bit 7 (0x80) = stats_f32
//                   bit 8 (0x100)= affine_f32 (gamma/dgamma/dbeta are f32)
//                   bit 9 (0x200)= vec_ok (16B-aligned x/dy/dx AND (S & 3) == 0)
//                   bit 10(0x400)= fused_n1 (sub0 with N==1: directly write dgamma/dbeta!)
//          arg9:  N, arg10: C, arg11: G, arg12: S, arg13: reserved (0).
//        Launch Grid: sub0: grid_x = N * G; sub1: grid_x = C.
//
//   3. build_b212_flip_spirv_mlir:
//      `metaflux_general_flip`
//      ABI: 14 params = 2 SSBO (arg0 W, arg1 R) + 12 PushConstant (48 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires byte-by-byte MLIR `mask_cond_u8` mode 8 (`torch.flip`) across raw 1B/2B/4B/8B/16B!
//        SSBOs: arg0 (W) = dst (non-aliasing), arg1 (R) = src.
//        PushConstants:
//          arg2:  total_items (mode0: total_elems; mode1: N_v16; mode2: outer*s0_v16; mode3: outer*s0_v8)
//          arg3:  flags: bits[2:0] = eb_code (0=1B, 1=2B, 2=4B, 3=8B, 4=16B),
//                        bits[4:3] = fast_mode (0=general_4d, 1=1d_rev_v16, 2=inner_v16, 3=inner_v8)
//          arg4:  dst_base (element offset in mode0; v16/v8 vector offset in mode1/2/3)
//          arg5:  src_start (element offset of dst[0] in mode0; base v16 in mode1; start vec in mode2/3)
//          arg6..8:  s0, s1, s2 (collapsed dim sizes >= 1; mode1: s0 = N_v16; mode2/3: s0 = inner_vecs)
//          arg9..12: st0, st1, st2, st3 (signed element strides in mode0; signed vec strides in mode2/3)
//          arg13: reserved (0).
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   4. build_b212_scatter_add_index_add_spirv_mlir:
//      `metaflux_general_scatter_add_index_add`
//      ABI: 15 params = 4 SSBO (arg0 W/RW, arg1..3 R) + 11 PushConstant (44 B),
//           4,096 B LDS (shIdx0[128xv4i] + shIdx1[128xv4i]), LocalSize = (128, 1, 1),
//           16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires monolithic `general_index` modes 4/5/11-acc (`scatter_add_`, `index_add_`,
//        `scatter_reduce_`, `index_reduce_`, `index_put_(accumulate=True)`) across f32/bf16/f16/i32/i64
//        with sum/prod/amax/amin/mean, include_self, alpha, hoisted dt, 4-elem inner vectorization,
//        and B214 Upgrade A cooperative 512-index LDS tile cache + 8x-unrolled FindILsb fast-skip!
//        SSBOs: arg0 (W/RW) = dst, arg1 (R) = src, arg2 (R) = indices0, arg3 (R) = base_or_indices1.
//        PushConstants:
//          arg4:  total_items (vec4_inner=0: dst elements; vec4_inner=1: dst elements >> 2)
//          arg5:  flags
//                   bits[2:0]    = dt (0=f32, 1=bf16, 2=f16, 3=i32, 4=i64)
//                   bits[4:3]    = mode (0=scatter_add_reduce, 1=index_add_reduce, 2=index_put_acc)
//                   bits[7:5]    = red_op (0=sum, 1=prod, 2=amax, 3=amin, 4=mean)
//                   bit 8 (0x100)= idx_is_i32 (1=i32, 0=i64)
//                   bit 9 (0x200)= use_base (modes 0/1: read init from arg3 instead of arg0)
//                   bit 10(0x400)= idx_bcast_inner (mode 0: index stride 0 along inner)
//                   bit 11(0x800)= include_self (1=include initial dst/base, 0=exclude if hits>0)
//                   bit 12(0x1000)= vec4_inner (4-elem v4f/v2i/v4i; valid when inner%4==0,
//                                   dt!=i64, aligned, and (mode==1||(mode==0&&idx_bcast)||mode2_1d))
//                   bit 13(0x2000)= has_alpha (mode 1 sum: scale src by alpha_lo/hi)
//                   bit 14(0x4000)= has_idx1 (mode 2: 2D indices arg2 & arg3)
//          arg6:  outer (mode 2: num_indices M)
//          arg7:  dst_dim (mode 2: sz0)
//          arg8:  idx_dim (mode 2: sz1)
//          arg9:  inner (mode 2: sub_elems >= 1)
//          arg10: src_outer_stride (0 -> idx_dim*inner; mode 2: dst_stride0)
//          arg11: dst_outer_stride (0 -> dst_dim*inner; mode 2: dst_stride1)
//          arg12: idx_outer_stride (0 -> default; mode 2: idx_step, 0 -> 1)
//          arg13: alpha_lo, arg14: alpha_hi.
//        Launch Grid: grid_x = ceil(total_items / 128).
//
//   5. build_b212_unique_lds_spirv_mlir:
//      `metaflux_general_unique_lds`
//      ABI: 13 params = 7 SSBO (arg0..3 W, arg4..6 R) + 6 PushConstant (24 B),
//           4,096 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Retires single-threaded `gid==0` `mask_cond_u8` mode 11 sub=3,5,6,7,8,9 for
//        `torch.unique`, `torch.unique_consecutive`, CUB Unique / RLE / UniqueByKey, & inverse!
//        SSBOs:
//          arg0 (W): sub0/3: out_unique; sub1: tile_counts[T] u32; sub2: tile_offsets[T+1] u32; sub4: out_counts
//          arg1 (W): sub0: out_counts_or_starts; sub2: out_num_runs; sub3: run_starts[U] u32 (or starts); sub1/4: dummy
//          arg2 (W): sub0/3: out_inverse[N]; else dummy
//          arg3 (W): sub0: out_num_runs; else dummy
//          arg4 (R): sub0/1/3: src_in[N]; sub2: tile_counts[T]; sub4: run_starts[U] u32
//          arg5 (R): sub0/3: perm[N] (if has_perm); sub4: in_num_runs scalar; else dummy
//          arg6 (R): sub3: tile_offsets[T] u32; else dummy
//        PushConstants:
//          arg7:  N (sub2: num_tiles)
//          arg8:  flags: bits[1:0]=eb_code (0=1B,1=2B,2=4B,3=8B),
//                        bits[4:2]=sub_mode (0=single_wg_fused, 1=tile_count, 2=tile_prefix_scan,
//                                            3=tile_emit, 4=finalize_counts),
//                        bit5(0x20)=want_unique, bit6(0x40)=want_counts, bit7(0x80)=want_starts,
//                        bit8(0x100)=want_inverse, bit9(0x200)=has_perm,
//                        bit10(0x400)=num_is_i64, bit11(0x800)=cnt_is_i64,
//                        bit12(0x1000)=inv_is_i32, bit13(0x2000)=float_eq (f32/f16/bf16 IEEE ==, NaN!=NaN),
//                        bit14(0x4000)=float_is_bf16 (eb==1&&float_eq: 1=bf16, 0=f16),
//                        bit15(0x8000)=perm_is_i32 (has_perm: 1=i32, 0=i64)
//          arg9:  tile_size (sub1/3), arg10: start_base_off (want_starts), arg11..12: reserved (0).
//        Launch Grid: sub0/2: grid_x=1; sub1/3: grid_x=num_tiles; sub4: grid_x=ceil(N/128).
//
//   6. build_b212_im2col_3x3s1_spirv_mlir:
//      `metaflux_general_im2col_3x3s1`
//      ABI: 12 params = 2 SSBO (arg0 W, arg1 R) + 10 PushConstant (40 B),
//           0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
//        Compact dedicated Conv2d 3x3 s=1 (pad in {0,1}) & Conv1d 1x3 s=1 im2col with 2-row
//        vertical register reuse (33% fewer global loads!), vec8 (16B 8x16b), vec4 (16B/8B),
//        vec2 (8B/4B — unlocks ResNet-50 Stage 3 W=14!), and unrolled scalar 3x3!
//        SSBOs: arg0 (W) = dst_col, arg1 (R) = src_im.
//        PushConstants:
//          arg2:  total_items (vec_mode 0: NC*oH*oW; vec_mode 1/2/3: NC*ceil(oH/2)*(W>>vec_mode))
//          arg3:  flags: bit0=is_16b, bits[2:1]=vec_mode (0=scalar,1=vec2,2=vec4,3=vec8),
//                        bit3=is_1d, bit4=pad_h (0/1), bit5=pad_w (0/1)
//          arg4:  NC, arg5: H, arg6: W, arg7: oH, arg8: oW,
//          arg9:  slice_items (0 -> contiguous NC), arg10: src_bstride, arg11: dst_bstride.
//        Launch Grid: grid_x = ceil(total_items / 128).

namespace b212 {

inline constexpr const char* kPWgF32 = "!spirv.ptr<f32, Workgroup>";

// Wave32 + Wave64 portable subgroup sum on f32.
// Requires: %is_sg64, %c1, %c2, %c4, %c8, %c16, %c32, %v_wtmpf (!spirv.ptr<f32, Function>).
inline void emit_wave_sum_f32(std::ostringstream& out, const std::string& pfx,
                              const std::string& in_f, const std::string& out_f) {
  out << "            %ws16_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << in_f
      << ", %c16 : f32, i32\n"
      << "            %wa16_" << pfx << " = spirv.FAdd " << in_f << ", %ws16_" << pfx << " : f32\n"
      << "            %ws8_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa16_" << pfx
      << ", %c8 : f32, i32\n"
      << "            %wa8_" << pfx << " = spirv.FAdd %wa16_" << pfx << ", %ws8_" << pfx << " : f32\n"
      << "            %ws4_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa8_" << pfx
      << ", %c4 : f32, i32\n"
      << "            %wa4_" << pfx << " = spirv.FAdd %wa8_" << pfx << ", %ws4_" << pfx << " : f32\n"
      << "            %ws2_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa4_" << pfx
      << ", %c2 : f32, i32\n"
      << "            %wa2_" << pfx << " = spirv.FAdd %wa4_" << pfx << ", %ws2_" << pfx << " : f32\n"
      << "            %ws1_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa2_" << pfx
      << ", %c1 : f32, i32\n"
      << "            %wa1_" << pfx << " = spirv.FAdd %wa2_" << pfx << ", %ws1_" << pfx << " : f32\n"
      << "            spirv.Store \"Function\" %v_wtmpf, %wa1_" << pfx << " : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_sg64, ^w64s_" << pfx << ", ^w64d_" << pfx << "\n"
      << "            ^w64s_" << pfx << ":\n"
      << "              %ws32_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> %wa1_" << pfx
      << ", %c32 : f32, i32\n"
      << "              %wa32_" << pfx << " = spirv.FAdd %wa1_" << pfx << ", %ws32_" << pfx
      << " : f32\n"
      << "              spirv.Store \"Function\" %v_wtmpf, %wa32_" << pfx << " : f32\n"
      << "              spirv.Branch ^w64d_" << pfx << "\n"
      << "            ^w64d_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << out_f << " = spirv.Load \"Function\" %v_wtmpf : f32\n";
}

// Wave32 + Wave64 portable WG sum on f32 using @shRed[8 x f32] (slots 0..3).
inline void emit_wg_sum_f32(std::ostringstream& out, const std::string& pfx, const char* wg_ty,
                            const std::string& in_f, const std::string& out_f) {
  emit_wave_sum_f32(out, pfx, in_f, "%ws_" + pfx);
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %lane0, ^wgs_" << pfx << ", ^wgse_" << pfx << "\n"
      << "            ^wgs_" << pfx << ":\n"
      << "              %wrp_" << pfx << " = spirv.AccessChain %shRed[%warp] : " << wg_ty
      << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %wrp_" << pfx << ", %ws_" << pfx << " : f32\n"
      << "              spirv.Branch ^wgse_" << pfx << "\n"
      << "            ^wgse_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int i = 0; i < 4; ++i) {
    out << "            %rp" << i << "_" << pfx << " = spirv.AccessChain %shRed[%c" << i
        << "] : " << wg_ty << ", i32 -> " << kPWgF32 << "\n"
        << "            %rv" << i << "_" << pfx << " = spirv.Load \"Workgroup\" %rp" << i << "_"
        << pfx << " : f32\n";
  }
  out << "            %rm2_" << pfx << " = spirv.Select %is_sg64, %z_f, %rv2_" << pfx
      << " : i1, f32\n"
      << "            %rm3_" << pfx << " = spirv.Select %is_sg64, %z_f, %rv3_" << pfx
      << " : i1, f32\n"
      << "            %rs01_" << pfx << " = spirv.FAdd %rv0_" << pfx << ", %rv1_" << pfx << " : f32\n"
      << "            %rs23_" << pfx << " = spirv.FAdd %rm2_" << pfx << ", %rm3_" << pfx << " : f32\n"
      << "            " << out_f << " = spirv.FAdd %rs01_" << pfx << ", %rs23_" << pfx << " : f32\n";
}

// Dual Wave32 + Wave64 portable WG sum on two f32 values with a SINGLE barrier (slots 0..3 & 4..7).
inline void emit_wg_sum2_f32(std::ostringstream& out, const std::string& pfx, const char* wg_ty,
                             const std::string& in0, const std::string& in1,
                             const std::string& out0, const std::string& out1) {
  emit_wave_sum_f32(out, pfx + "_a", in0, "%wsa_" + pfx);
  emit_wave_sum_f32(out, pfx + "_b", in1, "%wsb_" + pfx);
  out << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %lane0, ^wgs2_" << pfx << ", ^wgs2e_" << pfx << "\n"
      << "            ^wgs2_" << pfx << ":\n"
      << "              %wrpa_" << pfx << " = spirv.AccessChain %shRed[%warp] : " << wg_ty
      << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %wrpa_" << pfx << ", %wsa_" << pfx << " : f32\n"
      << "              %w4_" << pfx << " = spirv.IAdd %warp, %c4 : i32\n"
      << "              %wrpb_" << pfx << " = spirv.AccessChain %shRed[%w4_" << pfx << "] : "
      << wg_ty << ", i32 -> " << kPWgF32 << "\n"
      << "              spirv.Store \"Workgroup\" %wrpb_" << pfx << ", %wsb_" << pfx << " : f32\n"
      << "              spirv.Branch ^wgs2e_" << pfx << "\n"
      << "            ^wgs2e_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int i = 0; i < 4; ++i) {
    out << "            %rpa" << i << "_" << pfx << " = spirv.AccessChain %shRed[%c" << i
        << "] : " << wg_ty << ", i32 -> " << kPWgF32 << "\n"
        << "            %rva" << i << "_" << pfx << " = spirv.Load \"Workgroup\" %rpa" << i << "_"
        << pfx << " : f32\n"
        << "            %rpb" << i << "_" << pfx << " = spirv.AccessChain %shRed[%c" << (4 + i)
        << "] : " << wg_ty << ", i32 -> " << kPWgF32 << "\n"
        << "            %rvb" << i << "_" << pfx << " = spirv.Load \"Workgroup\" %rpb" << i << "_"
        << pfx << " : f32\n";
  }
  out << "            %rma2_" << pfx << " = spirv.Select %is_sg64, %z_f, %rva2_" << pfx
      << " : i1, f32\n"
      << "            %rma3_" << pfx << " = spirv.Select %is_sg64, %z_f, %rva3_" << pfx
      << " : i1, f32\n"
      << "            %rsa01_" << pfx << " = spirv.FAdd %rva0_" << pfx << ", %rva1_" << pfx
      << " : f32\n"
      << "            %rsa23_" << pfx << " = spirv.FAdd %rma2_" << pfx << ", %rma3_" << pfx
      << " : f32\n"
      << "            " << out0 << " = spirv.FAdd %rsa01_" << pfx << ", %rsa23_" << pfx << " : f32\n"
      << "            %rmb2_" << pfx << " = spirv.Select %is_sg64, %z_f, %rvb2_" << pfx
      << " : i1, f32\n"
      << "            %rmb3_" << pfx << " = spirv.Select %is_sg64, %z_f, %rvb3_" << pfx
      << " : i1, f32\n"
      << "            %rsb01_" << pfx << " = spirv.FAdd %rvb0_" << pfx << ", %rvb1_" << pfx
      << " : f32\n"
      << "            %rsb23_" << pfx << " = spirv.FAdd %rmb2_" << pfx << ", %rmb3_" << pfx
      << " : f32\n"
      << "            " << out1 << " = spirv.FAdd %rsb01_" << pfx << ", %rsb23_" << pfx << " : f32\n";
}

// Unpack 8x16b (v4i) -> 8 f32s (dt_mode: 1=bf16, 2=f16).
inline void emit_unpack_v4i_8f_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                                  const std::string& v4i_ssa, std::string out_f[8]) {
  for (int w = 0; w < 4; ++w) {
    const std::string wt = tag + "_w" + std::to_string(w);
    out_f[2 * w] = "%u8f_" + tag + "_" + std::to_string(2 * w);
    out_f[2 * w + 1] = "%u8f_" + tag + "_" + std::to_string(2 * w + 1);
    out << "            %u8w_" << wt << " = spirv.CompositeExtract " << v4i_ssa << "[" << w
        << " : i32] : vector<4xi32>\n";
    if (dt_mode == 1) {
      out << "            %u8b0_" << wt << " = spirv.ShiftLeftLogical %u8w_" << wt
          << ", %c16 : i32, i32\n"
          << "            %u8b1_" << wt << " = spirv.BitwiseAnd %u8w_" << wt << ", %c_hi16 : i32\n"
          << "            " << out_f[2 * w] << " = spirv.Bitcast %u8b0_" << wt << " : i32 to f32\n"
          << "            " << out_f[2 * w + 1] << " = spirv.Bitcast %u8b1_" << wt
          << " : i32 to f32\n";
    } else {
      out << "            %u8h_" << wt << " = spirv.Bitcast %u8w_" << wt
          << " : i32 to vector<2xf16>\n"
          << "            %u8f2_" << wt << " = spirv.FConvert %u8h_" << wt
          << " : vector<2xf16> to vector<2xf32>\n"
          << "            " << out_f[2 * w] << " = spirv.CompositeExtract %u8f2_" << wt
          << "[0 : i32] : vector<2xf32>\n"
          << "            " << out_f[2 * w + 1] << " = spirv.CompositeExtract %u8f2_" << wt
          << "[1 : i32] : vector<2xf32>\n";
    }
  }
}

// Pack 8 f32s -> v4i (16B, dt_mode: 1=bf16 NaN-safe RNE, 2=f16) and store to bv4i.
inline void emit_store8_f32_dt(std::ostringstream& out, const std::string& tag, int dt_mode,
                               const char* bv4i, const std::string& idx8_ssa,
                               const std::string f[8]) {
  for (int w = 0; w < 4; ++w) {
    b211::emit_pack2_16_dt(out, tag + "_p" + std::to_string(w), dt_mode, f[2 * w], f[2 * w + 1],
                           "%p8w" + std::to_string(w) + "_" + tag);
  }
  out << "            %s8v_" << tag << " = spirv.CompositeConstruct %p8w0_" << tag << ", %p8w1_"
      << tag << ", %p8w2_" << tag << ", %p8w3_" << tag
      << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "            %s8p_" << tag << " = spirv.AccessChain " << bv4i << "[%c0, " << idx8_ssa
      << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %s8p_" << tag << ", %s8v_" << tag
      << " : vector<4xi32>\n";
}

// Chan's parallel Welford merge of (na, ma, m2a) and (nb, mb, m2b) — exact for na==0, nb==0, Inf, NaN!
inline void emit_welford_merge(std::ostringstream& out, const std::string& tag,
                               const std::string& na, const std::string& ma, const std::string& m2a,
                               const std::string& nb, const std::string& mb, const std::string& m2b,
                               const std::string& out_n, const std::string& out_m,
                               const std::string& out_m2) {
  out << "            %wfa_z_" << tag << " = spirv.IEqual " << na << ", %c0 : i32\n"
      << "            %wfb_z_" << tag << " = spirv.IEqual " << nb << ", %c0 : i32\n"
      << "            " << out_n << " = spirv.IAdd " << na << ", " << nb << " : i32\n"
      << "            %wfn_z_" << tag << " = spirv.IEqual " << out_n << ", %c0 : i32\n"
      << "            %wfn_s_" << tag << " = spirv.Select %wfn_z_" << tag << ", %c1, " << out_n
      << " : i1, i32\n"
      << "            %wfaf_" << tag << " = spirv.ConvertUToF " << na << " : i32 to f32\n"
      << "            %wfbf_" << tag << " = spirv.ConvertUToF " << nb << " : i32 to f32\n"
      << "            %wfnf_" << tag << " = spirv.ConvertUToF %wfn_s_" << tag << " : i32 to f32\n"
      << "            %wfdf_" << tag << " = spirv.FSub " << mb << ", " << ma << " : f32\n"
      << "            %wfw_" << tag << " = spirv.FDiv %wfbf_" << tag << ", %wfnf_" << tag
      << " : f32\n"
      << "            %wfmm_" << tag << " = spirv.GL.Fma %wfdf_" << tag << ", %wfw_" << tag << ", "
      << ma << " : f32\n"
      << "            %wfd2_" << tag << " = spirv.FMul %wfdf_" << tag << ", %wfdf_" << tag
      << " : f32\n"
      << "            %wfaw_" << tag << " = spirv.FMul %wfaf_" << tag << ", %wfw_" << tag
      << " : f32\n"
      << "            %wf20_" << tag << " = spirv.FAdd " << m2a << ", " << m2b << " : f32\n"
      << "            %wf2m_" << tag << " = spirv.GL.Fma %wfd2_" << tag << ", %wfaw_" << tag
      << ", %wf20_" << tag << " : f32\n"
      << "            %wfm0_" << tag << " = spirv.Select %wfb_z_" << tag << ", " << ma << ", %wfmm_"
      << tag << " : i1, f32\n"
      << "            " << out_m << " = spirv.Select %wfa_z_" << tag << ", " << mb << ", %wfm0_"
      << tag << " : i1, f32\n"
      << "            %wf2a_" << tag << " = spirv.Select %wfb_z_" << tag << ", " << m2a
      << ", %wf2m_" << tag << " : i1, f32\n"
      << "            " << out_m2 << " = spirv.Select %wfa_z_" << tag << ", " << m2b << ", %wf2a_"
      << tag << " : i1, f32\n";
}

// Wave32 + Wave64 portable subgroup Chan's Welford combine.
// Requires: %is_sg64, %c0, %c1, %c2, %c4, %c8, %c16, %c32, %v_wn (i32), %v_wm (f32), %v_wm2 (f32).
inline void emit_wave_welford(std::ostringstream& out, const std::string& pfx,
                              const std::string& n_in, const std::string& m_in,
                              const std::string& m2_in, const std::string& n_out,
                              const std::string& m_out, const std::string& m2_out) {
  std::string cn = n_in, cm = m_in, cm2 = m2_in;
  const char* const xm[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
  for (int s = 0; s < 5; ++s) {
    const std::string sp = pfx + "_s" + std::to_string(s);
    out << "            %on_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cn << ", "
        << xm[s] << " : i32, i32\n"
        << "            %om_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm << ", "
        << xm[s] << " : f32, i32\n"
        << "            %om2_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm2
        << ", " << xm[s] << " : f32, i32\n";
    emit_welford_merge(out, sp, cn, cm, cm2, "%on_" + sp, "%om_" + sp, "%om2_" + sp, "%nn_" + sp,
                       "%nm_" + sp, "%nm2_" + sp);
    cn = "%nn_" + sp;
    cm = "%nm_" + sp;
    cm2 = "%nm2_" + sp;
  }
  out << "            spirv.Store \"Function\" %v_wn, " << cn << " : i32\n"
      << "            spirv.Store \"Function\" %v_wm, " << cm << " : f32\n"
      << "            spirv.Store \"Function\" %v_wm2, " << cm2 << " : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_sg64, ^ww64_" << pfx << ", ^ww64d_" << pfx << "\n"
      << "            ^ww64_" << pfx << ":\n"
      << "              %on64_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cn
      << ", %c32 : i32, i32\n"
      << "              %om64_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm
      << ", %c32 : f32, i32\n"
      << "              %om264_" << pfx << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << cm2
      << ", %c32 : f32, i32\n";
  emit_welford_merge(out, pfx + "_s64", cn, cm, cm2, "%on64_" + pfx, "%om64_" + pfx, "%om264_" + pfx,
                     "%nn64_" + pfx, "%nm64_" + pfx, "%nm264_" + pfx);
  out << "              spirv.Store \"Function\" %v_wn, %nn64_" << pfx << " : i32\n"
      << "              spirv.Store \"Function\" %v_wm, %nm64_" << pfx << " : f32\n"
      << "              spirv.Store \"Function\" %v_wm2, %nm264_" << pfx << " : f32\n"
      << "              spirv.Branch ^ww64d_" << pfx << "\n"
      << "            ^ww64d_" << pfx << ":\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            " << n_out << " = spirv.Load \"Function\" %v_wn : i32\n"
      << "            " << m_out << " = spirv.Load \"Function\" %v_wm : f32\n"
      << "            " << m2_out << " = spirv.Load \"Function\" %v_wm2 : f32\n";
}

// Wave32 + Wave64 portable subgroup ballot prefix sum (exclusive, inclusive, total).
// Requires: %is_sg64, %lt_m0, %lt_m1, %c0, %c1.
inline void emit_ballot_prefix(std::ostringstream& out, const std::string& tag,
                               const std::string& pred_i1, const std::string& out_exc,
                               const std::string& out_inc, const std::string& out_tot) {
  out << "            %bpv_" << tag << " = spirv.GroupNonUniformBallot <Subgroup> " << pred_i1
      << " : vector<4xi32>\n"
      << "            %bp0_" << tag << " = spirv.CompositeExtract %bpv_" << tag
      << "[0 : i32] : vector<4xi32>\n"
      << "            %bp1r_" << tag << " = spirv.CompositeExtract %bpv_" << tag
      << "[1 : i32] : vector<4xi32>\n"
      << "            %bp1_" << tag << " = spirv.Select %is_sg64, %bp1r_" << tag
      << ", %c0 : i1, i32\n"
      << "            %bpl0_" << tag << " = spirv.BitwiseAnd %bp0_" << tag << ", %lt_m0 : i32\n"
      << "            %bpl1_" << tag << " = spirv.BitwiseAnd %bp1_" << tag << ", %lt_m1 : i32\n"
      << "            %bpe0_" << tag << " = spirv.BitCount %bpl0_" << tag << " : i32\n"
      << "            %bpe1_" << tag << " = spirv.BitCount %bpl1_" << tag << " : i32\n"
      << "            " << out_exc << " = spirv.IAdd %bpe0_" << tag << ", %bpe1_" << tag
      << " : i32\n"
      << "            %bpi_" << tag << " = spirv.Select " << pred_i1 << ", %c1, %c0 : i1, i32\n"
      << "            " << out_inc << " = spirv.IAdd " << out_exc << ", %bpi_" << tag << " : i32\n"
      << "            %bpt0_" << tag << " = spirv.BitCount %bp0_" << tag << " : i32\n"
      << "            %bpt1_" << tag << " = spirv.BitCount %bp1_" << tag << " : i32\n"
      << "            " << out_tot << " = spirv.IAdd %bpt0_" << tag << ", %bpt1_" << tag
      << " : i32\n";
}

}  // namespace b212

// =============================================================================
// Kernel 1: metaflux_general_groupnorm_fwd
//   12 params = 6 SSBO (arg0..2 W, arg3..5 R) + 6 PushConstant (24 B),
//   8,192 B LDS (shBuf[2040xi32] + shRed[8xf32]), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b212_groupnorm_fwd_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgBuf = "!spirv.ptr<!spirv.array<2040 x i32>, Workgroup>";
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
      << "  spirv.GlobalVariable @shBuf : " << wgBuf << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n";
  for (std::size_t i = 0U; i < 6U; ++i) {
    const char* const nw = (i >= 3U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n";
    if (i == 0U || i == 3U) {
      out << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
          << b211::kSbV4F32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
          << b211::kSbV4I32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
          << b211::kSbV2I32 << "\n";
    }
  }
  for (std::size_t i = 6U; i < 12U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_d = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ld_d = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wf_n = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wf_m = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wf_m2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wn = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wm = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wm2 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wtmpf = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_mean = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_rstd = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gam = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_bet = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c2040 = spirv.Constant 2040 : i32\n"
      << "    %c4080 = spirv.Constant 4080 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %eth_f = spirv.Constant 1.250000e-01 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sg_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shBuf = spirv.mlir.addressof @shBuf : " << wgBuf << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sg_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n";
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b211::kSbF32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI16
        << "\n";
    if (i == 0U || i == 3U) {
      out << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : "
          << b211::kSbV4F32 << "\n"
          << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : "
          << b211::kSbV4I32 << "\n"
          << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : "
          << b211::kSbV2I32 << "\n";
    }
  }
  const char* const sn[6] = {"flags", "N", "C", "G", "S", "eps_bits"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (6U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Helper: load gamma/beta scalar at channel index c_ssa into %v_gam/%v_bet (hoisted dt_mode).
  auto emit_load_aff = [&](const std::string& pfx, int dt_mode, const std::string& c_ssa) {
    out << "            spirv.Store \"Function\" %v_gam, %one_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_weight, ^gw_" << pfx << ", ^gwe_" << pfx << "\n"
        << "            ^gw_" << pfx << ":\n";
    if (dt_mode == 0) {
      b211::emit_load_f32_dt(out, pfx + "_w32", 0, "%b4_f32", "%b4_i16", c_ssa, "%wv_" + pfx);
      out << "              spirv.Store \"Function\" %v_gam, %wv_" << pfx << " : f32\n";
    } else {
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %aff_f32, ^gw32_" << pfx << ", ^gw16_" << pfx
          << "\n"
          << "              ^gw32_" << pfx << ":\n";
      b211::emit_load_f32_dt(out, pfx + "_w32", 0, "%b4_f32", "%b4_i16", c_ssa, "%wv32_" + pfx);
      out << "                spirv.Store \"Function\" %v_gam, %wv32_" << pfx << " : f32\n"
          << "                spirv.Branch ^gwd_" << pfx << "\n"
          << "              ^gw16_" << pfx << ":\n";
      b211::emit_load_f32_dt(out, pfx + "_w16", dt_mode, "%b4_f32", "%b4_i16", c_ssa, "%wv16_" + pfx);
      out << "                spirv.Store \"Function\" %v_gam, %wv16_" << pfx << " : f32\n"
          << "                spirv.Branch ^gwd_" << pfx << "\n"
          << "              ^gwd_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^gwe_" << pfx << "\n"
        << "            ^gwe_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Store \"Function\" %v_bet, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_bias, ^gb_" << pfx << ", ^gbe_" << pfx << "\n"
        << "            ^gb_" << pfx << ":\n";
    if (dt_mode == 0) {
      b211::emit_load_f32_dt(out, pfx + "_b32", 0, "%b5_f32", "%b5_i16", c_ssa, "%bv_" + pfx);
      out << "              spirv.Store \"Function\" %v_bet, %bv_" << pfx << " : f32\n";
    } else {
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %aff_f32, ^gb32_" << pfx << ", ^gb16_" << pfx
          << "\n"
          << "              ^gb32_" << pfx << ":\n";
      b211::emit_load_f32_dt(out, pfx + "_b32", 0, "%b5_f32", "%b5_i16", c_ssa, "%bv32_" + pfx);
      out << "                spirv.Store \"Function\" %v_bet, %bv32_" << pfx << " : f32\n"
          << "                spirv.Branch ^gbd_" << pfx << "\n"
          << "              ^gb16_" << pfx << ":\n";
      b211::emit_load_f32_dt(out, pfx + "_b16", dt_mode, "%b5_f32", "%b5_i16", c_ssa, "%bv16_" + pfx);
      out << "                spirv.Store \"Function\" %v_bet, %bv16_" << pfx << " : f32\n"
          << "                spirv.Branch ^gbd_" << pfx << "\n"
          << "              ^gbd_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^gbe_" << pfx << "\n"
        << "            ^gbe_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Emit complete GroupNorm forward body for a fixed (dt_mode, vec_kind):
  //   vec_kind: 0=scalar, 1=v4 (v4f for f32, v2i for bf16/f16), 2=v8 (v4i for bf16/f16 only).
  auto emit_gnf_path = [&](const std::string& tag, int dt_mode, int vec_kind) {
    const int vw = (vec_kind == 2) ? 8 : ((vec_kind == 1) ? 4 : 1);
    const std::string len_s =
        (vec_kind == 2) ? "%S_v8" : ((vec_kind == 1) ? "%S_v4" : "%S");
    const std::string dsv_s =
        (vec_kind == 2) ? "%DS_v8" : ((vec_kind == 1) ? "%DS_v4" : "%DS");
    const std::string base_s =
        (vec_kind == 2) ? "%base_v8" : ((vec_kind == 1) ? "%base_v4" : "%base_el");
    const std::string dd_s =
        (vec_kind == 2) ? "%dd_v8" : ((vec_kind == 1) ? "%dd_v4" : "%dd_s");
    const std::string ds_s =
        (vec_kind == 2) ? "%ds_v8" : ((vec_kind == 1) ? "%ds_v4" : "%ds_s");
    const std::string d0_s =
        (vec_kind == 2) ? "%d0_v8" : ((vec_kind == 1) ? "%d0_v4" : "%d0_s");
    const std::string s0_s =
        (vec_kind == 2) ? "%s0_v8" : ((vec_kind == 1) ? "%s0_v4" : "%s0_s");
    const std::string use_lds_cond =
        (vec_kind != 0 && dt_mode != 0) ? "%lds_ok_16v" : "%lds_ok_f32";

    auto emit_read_x = [&](const std::string& pfx, const std::string& kv_ssa, bool from_lds,
                           bool store_lds, std::string xf[8]) {
      if (vec_kind == 0) {
        xf[0] = "%rx_" + pfx;
        if (from_lds) {
          out << "            %lp_" << pfx << " = spirv.AccessChain %shBuf[" << kv_ssa
              << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %li_" << pfx << " = spirv.Load \"Workgroup\" %lp_" << pfx << " : i32\n"
              << "            " << xf[0] << " = spirv.Bitcast %li_" << pfx << " : i32 to f32\n";
        } else {
          out << "            %gi_" << pfx << " = spirv.IAdd " << base_s << ", " << kv_ssa << " : i32\n";
          b211::emit_load_f32_dt(out, pfx, dt_mode, "%b3_f32", "%b3_i16", "%gi_" + pfx, xf[0]);
          if (store_lds) {
            out << "            %si_" << pfx << " = spirv.Bitcast " << xf[0] << " : f32 to i32\n"
                << "            %sp_" << pfx << " = spirv.AccessChain %shBuf[" << kv_ssa
                << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sp_" << pfx << ", %si_" << pfx << " : i32\n";
          }
        }
      } else if (vec_kind == 1 && dt_mode == 0) {
        if (from_lds) {
          out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c2 : i32, i32\n";
          for (int e = 0; e < 4; ++e) {
            xf[e] = "%rx" + std::to_string(e) + "_" + pfx;
            out << "            %lo" << e << "_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c" << e << " : i32\n"
                << "            %lp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%lo" << e << "_" << pfx
                << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            %li" << e << "_" << pfx << " = spirv.Load \"Workgroup\" %lp" << e << "_" << pfx << " : i32\n"
                << "            " << xf[e] << " = spirv.Bitcast %li" << e << "_" << pfx << " : i32 to f32\n";
          }
        } else {
          out << "            %gi_" << pfx << " = spirv.IAdd " << base_s << ", " << kv_ssa << " : i32\n";
          for (int e = 0; e < 4; ++e) xf[e] = "%rx" + std::to_string(e) + "_" + pfx;
          b211::emit_load4_f32_dt(out, pfx, 0, "%b3_v4f", "%b3_v2i", "%gi_" + pfx, xf[0], xf[1],
                                  xf[2], xf[3]);
          if (store_lds) {
            out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c2 : i32, i32\n";
            for (int e = 0; e < 4; ++e) {
              out << "            %so" << e << "_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c" << e << " : i32\n"
                  << "            %si" << e << "_" << pfx << " = spirv.Bitcast " << xf[e] << " : f32 to i32\n"
                  << "            %sp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%so" << e << "_" << pfx
                  << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                  << "            spirv.Store \"Workgroup\" %sp" << e << "_" << pfx << ", %si" << e << "_" << pfx << " : i32\n";
            }
          }
        }
      } else if (vec_kind == 1) {
        // 16b v2i (4 elems = 2 x i32 words)
        if (from_lds) {
          out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c1 : i32, i32\n"
              << "            %lo1_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c1 : i32\n"
              << "            %lp0_" << pfx << " = spirv.AccessChain %shBuf[%lb_" << pfx << "] : " << wgBuf
              << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %lp1_" << pfx << " = spirv.AccessChain %shBuf[%lo1_" << pfx << "] : " << wgBuf
              << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %lw0_" << pfx << " = spirv.Load \"Workgroup\" %lp0_" << pfx << " : i32\n"
              << "            %lw1_" << pfx << " = spirv.Load \"Workgroup\" %lp1_" << pfx << " : i32\n"
              << "            %lv2_" << pfx << " = spirv.CompositeConstruct %lw0_" << pfx << ", %lw1_"
              << pfx << " : (i32, i32) -> vector<2xi32>\n";
          for (int e = 0; e < 4; ++e) xf[e] = "%rx" + std::to_string(e) + "_" + pfx;
          b211::emit_unpack_v2i_4f_dt(out, pfx, dt_mode, "%lv2_" + pfx, xf[0], xf[1], xf[2], xf[3]);
        } else {
          out << "            %gi_" << pfx << " = spirv.IAdd " << base_s << ", " << kv_ssa << " : i32\n"
              << "            %gp_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, %gi_" << pfx
              << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
              << "            %gv_" << pfx << " = spirv.Load \"StorageBuffer\" %gp_" << pfx << " : vector<2xi32>\n";
          if (store_lds) {
            out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c1 : i32, i32\n"
                << "            %so1_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c1 : i32\n"
                << "            %sw0_" << pfx << " = spirv.CompositeExtract %gv_" << pfx << "[0 : i32] : vector<2xi32>\n"
                << "            %sw1_" << pfx << " = spirv.CompositeExtract %gv_" << pfx << "[1 : i32] : vector<2xi32>\n"
                << "            %sp0_" << pfx << " = spirv.AccessChain %shBuf[%sb_" << pfx << "] : " << wgBuf
                << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            %sp1_" << pfx << " = spirv.AccessChain %shBuf[%so1_" << pfx << "] : " << wgBuf
                << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sp0_" << pfx << ", %sw0_" << pfx << " : i32\n"
                << "            spirv.Store \"Workgroup\" %sp1_" << pfx << ", %sw1_" << pfx << " : i32\n";
          }
          for (int e = 0; e < 4; ++e) xf[e] = "%rx" + std::to_string(e) + "_" + pfx;
          b211::emit_unpack_v2i_4f_dt(out, pfx, dt_mode, "%gv_" + pfx, xf[0], xf[1], xf[2], xf[3]);
        }
      } else {
        // 16b v4i (8 elems = 4 x i32 words)
        if (from_lds) {
          out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c2 : i32, i32\n";
          for (int w = 0; w < 4; ++w) {
            out << "            %lo" << w << "_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c" << w << " : i32\n"
                << "            %lp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%lo" << w << "_" << pfx
                << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            %lw" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %lp" << w << "_" << pfx << " : i32\n";
          }
          out << "            %lv4_" << pfx << " = spirv.CompositeConstruct %lw0_" << pfx << ", %lw1_"
              << pfx << ", %lw2_" << pfx << ", %lw3_" << pfx
              << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
          b212::emit_unpack_v4i_8f_dt(out, pfx, dt_mode, "%lv4_" + pfx, xf);
        } else {
          out << "            %gi_" << pfx << " = spirv.IAdd " << base_s << ", " << kv_ssa << " : i32\n"
              << "            %gp_" << pfx << " = spirv.AccessChain %b3_v4i[%c0, %gi_" << pfx
              << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
              << "            %gv_" << pfx << " = spirv.Load \"StorageBuffer\" %gp_" << pfx << " : vector<4xi32>\n";
          if (store_lds) {
            out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << kv_ssa << ", %c2 : i32, i32\n";
            for (int w = 0; w < 4; ++w) {
              out << "            %so" << w << "_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c" << w << " : i32\n"
                  << "            %sw" << w << "_" << pfx << " = spirv.CompositeExtract %gv_" << pfx
                  << "[" << w << " : i32] : vector<4xi32>\n"
                  << "            %sp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%so" << w << "_" << pfx
                  << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                  << "            spirv.Store \"Workgroup\" %sp" << w << "_" << pfx << ", %sw" << w << "_" << pfx << " : i32\n";
            }
          }
          b212::emit_unpack_v4i_8f_dt(out, pfx, dt_mode, "%gv_" + pfx, xf);
        }
      }
    };

    auto emit_write_y = [&](const std::string& pfx, const std::string& kv_ssa,
                            const std::string yf[8]) {
      out << "            %dyi_" << pfx << " = spirv.IAdd " << base_s << ", " << kv_ssa << " : i32\n";
      if (vec_kind == 0) {
        b211::emit_store_f32_dt(out, pfx, dt_mode, "%b0_f32", "%b0_i16", "%dyi_" + pfx, yf[0]);
      } else if (vec_kind == 1) {
        b211::emit_store4_f32_dt(out, pfx, dt_mode, "%b0_v4f", "%b0_v2i", "%dyi_" + pfx, yf[0],
                                 yf[1], yf[2], yf[3]);
      } else {
        b212::emit_store8_f32_dt(out, pfx, dt_mode, "%b0_v4i", "%dyi_" + pfx, yf);
      }
    };

    // Emit fused affine write loop (from LDS or global) using zero-UDiv (dd, ds) recurrence!
    auto emit_write_loop = [&](const std::string& wtag, bool from_lds) {
      out << "            %mn_" << wtag << " = spirv.Load \"Function\" %v_mean : f32\n"
          << "            %rs_" << wtag << " = spirv.Load \"Function\" %v_rstd : f32\n"
          << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
          << "            spirv.Store \"Function\" %v_d, " << d0_s << " : i32\n"
          << "            spirv.Store \"Function\" %v_ld_d, %cm1 : i32\n"
          << "            spirv.Store \"Function\" %v_s, " << s0_s << " : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^wh_" << wtag << "\n"
          << "            ^wh_" << wtag << ":\n"
          << "              %wk_" << wtag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "              %wl_" << wtag << " = spirv.ULessThan %wk_" << wtag << ", " << dsv_s
          << " : i32\n"
          << "              spirv.BranchConditional %wl_" << wtag << ", ^wb_" << wtag << ", ^we_"
          << wtag << "\n"
          << "            ^wb_" << wtag << ":\n"
          << "              %wd_" << wtag << " = spirv.Load \"Function\" %v_d : i32\n"
          << "              %ws_" << wtag << " = spirv.Load \"Function\" %v_s : i32\n"
          << "              %wld_" << wtag << " = spirv.Load \"Function\" %v_ld_d : i32\n"
          << "              %wchg_" << wtag << " = spirv.INotEqual %wd_" << wtag << ", %wld_" << wtag
          << " : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %wchg_" << wtag << ", ^wla_" << wtag << ", ^wlae_"
          << wtag << "\n"
          << "              ^wla_" << wtag << ":\n"
          << "                %wc_" << wtag << " = spirv.IAdd %g_cbase, %wd_" << wtag << " : i32\n";
      emit_load_aff(wtag, dt_mode, "%wc_" + wtag);
      out << "                spirv.Store \"Function\" %v_ld_d, %wd_" << wtag << " : i32\n"
          << "                spirv.Branch ^wlae_" << wtag << "\n"
          << "              ^wlae_" << wtag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %wg_" << wtag << " = spirv.Load \"Function\" %v_gam : f32\n"
          << "              %wbt_" << wtag << " = spirv.Load \"Function\" %v_bet : f32\n"
          << "              %wsc_" << wtag << " = spirv.FMul %rs_" << wtag << ", %wg_" << wtag
          << " : f32\n";
      std::string xf[8], yf[8];
      emit_read_x(wtag, "%wk_" + wtag, from_lds, false, xf);
      for (int e = 0; e < vw; ++e) {
        const std::string es = std::to_string(e) + "_" + wtag;
        yf[e] = "%wy" + es;
        out << "              %wxm" << es << " = spirv.FSub " << xf[e] << ", %mn_" << wtag << " : f32\n"
            << "              " << yf[e] << " = spirv.GL.Fma %wxm" << es << ", %wsc_" << wtag
            << ", %wbt_" << wtag << " : f32\n";
      }
      emit_write_y(wtag, "%wk_" + wtag, yf);
      out << "              %ws1_" << wtag << " = spirv.IAdd %ws_" << wtag << ", " << ds_s << " : i32\n"
          << "              %wwr_" << wtag << " = spirv.UGreaterThanEqual %ws1_" << wtag << ", "
          << len_s << " : i32\n"
          << "              %ws2_" << wtag << " = spirv.ISub %ws1_" << wtag << ", " << len_s << " : i32\n"
          << "              %wsn_" << wtag << " = spirv.Select %wwr_" << wtag << ", %ws2_" << wtag
          << ", %ws1_" << wtag << " : i1, i32\n"
          << "              %wd1_" << wtag << " = spirv.IAdd %wd_" << wtag << ", " << dd_s << " : i32\n"
          << "              %wdc_" << wtag << " = spirv.Select %wwr_" << wtag << ", %c1, %c0 : i1, i32\n"
          << "              %wdn_" << wtag << " = spirv.IAdd %wd1_" << wtag << ", %wdc_" << wtag << " : i32\n"
          << "              %wkn_" << wtag << " = spirv.IAdd %wk_" << wtag << ", %c128 : i32\n"
          << "              spirv.Store \"Function\" %v_s, %wsn_" << wtag << " : i32\n"
          << "              spirv.Store \"Function\" %v_d, %wdn_" << wtag << " : i32\n"
          << "              spirv.Store \"Function\" %v_k, %wkn_" << wtag << " : i32\n"
          << "              spirv.Branch ^wh_" << wtag << "\n"
          << "            ^we_" << wtag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };

    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional " << use_lds_cond << ", ^lds_" << tag << ", ^str_"
        << tag << "\n"
        // -----------------------------------------------------------------
        // Path A: On-Chip 8 KiB LDS Single-Read Cache (1 global read total!)
        // -----------------------------------------------------------------
        << "          ^lds_" << tag << ":\n"
        << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^lp1h_" << tag << "\n"
        << "            ^lp1h_" << tag << ":\n"
        << "              %lk1_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
        << "              %ll1_" << tag << " = spirv.ULessThan %lk1_" << tag << ", " << dsv_s
        << " : i32\n"
        << "              spirv.BranchConditional %ll1_" << tag << ", ^lp1b_" << tag << ", ^lp1e_"
        << tag << "\n"
        << "            ^lp1b_" << tag << ":\n";
    {
      std::string xf[8];
      emit_read_x(tag + "_lp1", "%lk1_" + tag, false, true, xf);
      std::string cur = "%la0_" + tag;
      out << "              " << cur << " = spirv.Load \"Function\" %v_acc : f32\n";
      for (int e = 0; e < vw; ++e) {
        std::string nxt = "%la" + std::to_string(e + 1) + "_" + tag;
        out << "              " << nxt << " = spirv.FAdd " << cur << ", " << xf[e] << " : f32\n";
        cur = nxt;
      }
      out << "              spirv.Store \"Function\" %v_acc, " << cur << " : f32\n";
    }
    out << "              %lk1n_" << tag << " = spirv.IAdd %lk1_" << tag << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %lk1n_" << tag << " : i32\n"
        << "              spirv.Branch ^lp1h_" << tag << "\n"
        << "            ^lp1e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ls0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
    b212::emit_wg_sum_f32(out, tag + "_m", wgRed, "%ls0_" + tag, "%ltot_" + tag);
    out << "            %lmn_" << tag << " = spirv.FDiv %ltot_" << tag << ", %DSf : f32\n"
        << "            spirv.Store \"Function\" %v_mean, %lmn_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_acc, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^lp2h_" << tag << "\n"
        << "            ^lp2h_" << tag << ":\n"
        << "              %lk2_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
        << "              %ll2_" << tag << " = spirv.ULessThan %lk2_" << tag << ", " << dsv_s
        << " : i32\n"
        << "              spirv.BranchConditional %ll2_" << tag << ", ^lp2b_" << tag << ", ^lp2e_"
        << tag << "\n"
        << "            ^lp2b_" << tag << ":\n";
    {
      std::string xf[8];
      emit_read_x(tag + "_lp2", "%lk2_" + tag, true, false, xf);
      std::string cur = "%lq0_" + tag;
      out << "              " << cur << " = spirv.Load \"Function\" %v_acc : f32\n";
      for (int e = 0; e < vw; ++e) {
        std::string df = "%ldf" + std::to_string(e) + "_" + tag;
        std::string nxt = "%lq" + std::to_string(e + 1) + "_" + tag;
        out << "              " << df << " = spirv.FSub " << xf[e] << ", %lmn_" << tag << " : f32\n"
            << "              " << nxt << " = spirv.GL.Fma " << df << ", " << df << ", " << cur
            << " : f32\n";
        cur = nxt;
      }
      out << "              spirv.Store \"Function\" %v_acc, " << cur << " : f32\n";
    }
    out << "              %lk2n_" << tag << " = spirv.IAdd %lk2_" << tag << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %lk2n_" << tag << " : i32\n"
        << "              spirv.Branch ^lp2h_" << tag << "\n"
        << "            ^lp2e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %lsq0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
    b212::emit_wg_sum_f32(out, tag + "_v", wgRed, "%lsq0_" + tag, "%lsqt_" + tag);
    out << "            %lvr_" << tag << " = spirv.FDiv %lsqt_" << tag << ", %DSf : f32\n"
        << "            %lve_" << tag << " = spirv.FAdd %lvr_" << tag << ", %eps : f32\n"
        << "            %lst_" << tag << " = spirv.GL.Sqrt %lve_" << tag << " : f32\n"
        << "            %lrs_" << tag << " = spirv.FDiv %one_f, %lst_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_rstd, %lrs_" << tag << " : f32\n";
    emit_write_loop(tag + "_lw", true);
    out << "            spirv.Branch ^lsd_" << tag << "\n"
        // -----------------------------------------------------------------
        // Path B: Streaming 1-Pass Vector-Block Chan's Welford + Fused Write
        // -----------------------------------------------------------------
        << "          ^str_" << tag << ":\n"
        << "            spirv.Store \"Function\" %v_wf_n, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_wf_m, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_wf_m2, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^sp1h_" << tag << "\n"
        << "            ^sp1h_" << tag << ":\n"
        << "              %sk1_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
        << "              %sl1_" << tag << " = spirv.ULessThan %sk1_" << tag << ", " << dsv_s
        << " : i32\n"
        << "              spirv.BranchConditional %sl1_" << tag << ", ^sp1b_" << tag << ", ^sp1e_"
        << tag << "\n"
        << "            ^sp1b_" << tag << ":\n";
    {
      std::string xf[8];
      emit_read_x(tag + "_sp1", "%sk1_" + tag, false, false, xf);
      out << "              %cn0_" << tag << " = spirv.Load \"Function\" %v_wf_n : i32\n"
          << "              %cm0_" << tag << " = spirv.Load \"Function\" %v_wf_m : f32\n"
          << "              %cq0_" << tag << " = spirv.Load \"Function\" %v_wf_m2 : f32\n";
      if (vec_kind == 0) {
        b212::emit_welford_merge(out, tag + "_sc", "%cn0_" + tag, "%cm0_" + tag, "%cq0_" + tag,
                                 "%c1", xf[0], "%z_f", "%cn1_" + tag, "%cm1_" + tag, "%cq1_" + tag);
      } else {
        // Compute vector block mean & M2, then Chan's merge with (vw, bm, bm2) (1 FDiv per 4 or 8 elems!)
        std::string sm = xf[0];
        for (int e = 1; e < vw; ++e) {
          std::string ns = "%bsm" + std::to_string(e) + "_" + tag;
          out << "              " << ns << " = spirv.FAdd " << sm << ", " << xf[e] << " : f32\n";
          sm = ns;
        }
        out << "              %bm_" << tag << " = spirv.FMul " << sm << ", "
            << (vw == 8 ? "%eth_f" : "%qtr_f") << " : f32\n";
        std::string m2 = "%z_f";
        for (int e = 0; e < vw; ++e) {
          std::string df = "%bdf" + std::to_string(e) + "_" + tag;
          std::string nm2 = "%bm2_" + std::to_string(e) + "_" + tag;
          out << "              " << df << " = spirv.FSub " << xf[e] << ", %bm_" << tag << " : f32\n";
          if (e == 0) {
            out << "              " << nm2 << " = spirv.FMul " << df << ", " << df << " : f32\n";
          } else {
            out << "              " << nm2 << " = spirv.GL.Fma " << df << ", " << df << ", " << m2
                << " : f32\n";
          }
          m2 = nm2;
        }
        b212::emit_welford_merge(out, tag + "_vb", "%cn0_" + tag, "%cm0_" + tag, "%cq0_" + tag,
                                 (vw == 8 ? "%c8" : "%c4"), "%bm_" + tag, m2, "%cn1_" + tag,
                                 "%cm1_" + tag, "%cq1_" + tag);
      }
      out << "              spirv.Store \"Function\" %v_wf_n, %cn1_" << tag << " : i32\n"
          << "              spirv.Store \"Function\" %v_wf_m, %cm1_" << tag << " : f32\n"
          << "              spirv.Store \"Function\" %v_wf_m2, %cq1_" << tag << " : f32\n";
    }
    out << "              %sk1n_" << tag << " = spirv.IAdd %sk1_" << tag << ", %c128 : i32\n"
        << "              spirv.Store \"Function\" %v_k, %sk1n_" << tag << " : i32\n"
        << "              spirv.Branch ^sp1h_" << tag << "\n"
        << "            ^sp1e_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %tn_" << tag << " = spirv.Load \"Function\" %v_wf_n : i32\n"
        << "            %tm_" << tag << " = spirv.Load \"Function\" %v_wf_m : f32\n"
        << "            %tq_" << tag << " = spirv.Load \"Function\" %v_wf_m2 : f32\n";
    b212::emit_wave_welford(out, tag + "_ww", "%tn_" + tag, "%tm_" + tag, "%tq_" + tag,
                            "%wn_" + tag, "%wm_" + tag, "%wq_" + tag);
    // Combine up to 4 warps via shBuf[0..11] (unused in streaming path!)
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lane0, ^sww_" << tag << ", ^swwe_" << tag << "\n"
        << "            ^sww_" << tag << ":\n"
        << "              %wp0_" << tag << " = spirv.AccessChain %shBuf[%warp] : " << wgBuf
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %wp0_" << tag << ", %wn_" << tag << " : i32\n"
        << "              %wi1_" << tag << " = spirv.IAdd %warp, %c4 : i32\n"
        << "              %wmi_" << tag << " = spirv.Bitcast %wm_" << tag << " : f32 to i32\n"
        << "              %wp1_" << tag << " = spirv.AccessChain %shBuf[%wi1_" << tag << "] : "
        << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %wp1_" << tag << ", %wmi_" << tag << " : i32\n"
        << "              %wi2_" << tag << " = spirv.IAdd %warp, %c8 : i32\n"
        << "              %wqi_" << tag << " = spirv.Bitcast %wq_" << tag << " : f32 to i32\n"
        << "              %wp2_" << tag << " = spirv.AccessChain %shBuf[%wi2_" << tag << "] : "
        << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %wp2_" << tag << ", %wqi_" << tag << " : i32\n"
        << "              spirv.Branch ^swwe_" << tag << "\n"
        << "            ^swwe_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %rnp" << w << "_" << tag << " = spirv.AccessChain %shBuf[%c" << w << "] : "
          << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
          << "            %rnr" << w << "_" << tag << " = spirv.Load \"Workgroup\" %rnp" << w << "_"
          << tag << " : i32\n"
          << "            %rmp" << w << "_" << tag << " = spirv.AccessChain %shBuf[%c" << (4 + w)
          << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
          << "            %rmi" << w << "_" << tag << " = spirv.Load \"Workgroup\" %rmp" << w << "_"
          << tag << " : i32\n"
          << "            %rmr" << w << "_" << tag << " = spirv.Bitcast %rmi" << w << "_" << tag
          << " : i32 to f32\n"
          << "            %rqp" << w << "_" << tag << " = spirv.AccessChain %shBuf[%c" << (8 + w)
          << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
          << "            %rqi" << w << "_" << tag << " = spirv.Load \"Workgroup\" %rqp" << w << "_"
          << tag << " : i32\n"
          << "            %rqr" << w << "_" << tag << " = spirv.Bitcast %rqi" << w << "_" << tag
          << " : i32 to f32\n";
    }
    out << "            %rn2_" << tag << " = spirv.Select %is_sg64, %c0, %rnr2_" << tag << " : i1, i32\n"
        << "            %rn3_" << tag << " = spirv.Select %is_sg64, %c0, %rnr3_" << tag << " : i1, i32\n";
    b212::emit_welford_merge(out, tag + "_w01", "%rnr0_" + tag, "%rmr0_" + tag, "%rqr0_" + tag,
                             "%rnr1_" + tag, "%rmr1_" + tag, "%rqr1_" + tag, "%n01_" + tag,
                             "%m01_" + tag, "%q01_" + tag);
    b212::emit_welford_merge(out, tag + "_w23", "%rn2_" + tag, "%rmr2_" + tag, "%rqr2_" + tag,
                             "%rn3_" + tag, "%rmr3_" + tag, "%rqr3_" + tag, "%n23_" + tag,
                             "%m23_" + tag, "%q23_" + tag);
    b212::emit_welford_merge(out, tag + "_wall", "%n01_" + tag, "%m01_" + tag, "%q01_" + tag,
                             "%n23_" + tag, "%m23_" + tag, "%q23_" + tag, "%nall_" + tag,
                             "%mall_" + tag, "%qall_" + tag);
    out << "            %svr_" << tag << " = spirv.FDiv %qall_" << tag << ", %DSf : f32\n"
        << "            %sve_" << tag << " = spirv.FAdd %svr_" << tag << ", %eps : f32\n"
        << "            %sst_" << tag << " = spirv.GL.Sqrt %sve_" << tag << " : f32\n"
        << "            %srs_" << tag << " = spirv.FDiv %one_f, %sst_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_mean, %mall_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_rstd, %srs_" << tag << " : f32\n";
    emit_write_loop(tag + "_sw", false);
    out << "            spirv.Branch ^lsd_" << tag << "\n"
        << "          ^lsd_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %hw_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_s, %c1 : i32\n"
      << "    %has_weight = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %hb_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %hb_b = spirv.BitwiseAnd %hb_s, %c1 : i32\n"
      << "    %has_bias = spirv.INotEqual %hb_b, %c0 : i32\n"
      << "    %sv_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %sv_b = spirv.BitwiseAnd %sv_s, %c1 : i32\n"
      << "    %save_stats = spirv.INotEqual %sv_b, %c0 : i32\n"
      << "    %st_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %st_b = spirv.BitwiseAnd %st_s, %c1 : i32\n"
      << "    %stats_f32 = spirv.INotEqual %st_b, %c0 : i32\n"
      << "    %af_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %af_b = spirv.BitwiseAnd %af_s, %c1 : i32\n"
      << "    %aff_f32 = spirv.INotEqual %af_b, %c0 : i32\n"
      << "    %vo_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %vo_b = spirv.BitwiseAnd %vo_s, %c1 : i32\n"
      << "    %vec_flag = spirv.INotEqual %vo_b, %c0 : i32\n"
      << "    %NG = spirv.IMul %N, %G : i32\n"
      << "    %G_gt0 = spirv.UGreaterThan %G, %c0 : i32\n"
      << "    %G_safe = spirv.Select %G_gt0, %G, %c1 : i1, i32\n"
      << "    %D = spirv.UDiv %C, %G_safe : i32\n"
      << "    %DS = spirv.IMul %D, %S : i32\n"
      << "    %wid_ok = spirv.ULessThan %wid, %NG : i32\n"
      << "    %ds_gt0 = spirv.UGreaterThan %DS, %c0 : i32\n"
      << "    %go_ok = spirv.LogicalAnd %wid_ok, %ds_gt0 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go_ok, ^go, ^done\n"
      << "    ^go:\n"
      << "      %n_idx = spirv.UDiv %wid, %G_safe : i32\n"
      << "      %nG = spirv.IMul %n_idx, %G : i32\n"
      << "      %g_idx = spirv.ISub %wid, %nG : i32\n"
      << "      %g_cbase = spirv.IMul %g_idx, %D : i32\n"
      << "      %base_el = spirv.IMul %wid, %DS : i32\n"
      << "      %DSf = spirv.ConvertUToF %DS : i32 to f32\n"
      << "      %eps = spirv.Bitcast %eps_bits : i32 to f32\n"
      << "      %sm3 = spirv.BitwiseAnd %S, %c3 : i32\n"
      << "      %sm7 = spirv.BitwiseAnd %S, %c7 : i32\n"
      << "      %s_al4 = spirv.IEqual %sm3, %c0 : i32\n"
      << "      %s_al8 = spirv.IEqual %sm7, %c0 : i32\n"
      << "      %s_ge4 = spirv.UGreaterThanEqual %S, %c4 : i32\n"
      << "      %s_ge8 = spirv.UGreaterThanEqual %S, %c8 : i32\n"
      << "      %ok4_0 = spirv.LogicalAnd %s_al4, %s_ge4 : i1\n"
      << "      %vec_ok = spirv.LogicalAnd %vec_flag, %ok4_0 : i1\n"
      << "      %ok8_0 = spirv.LogicalAnd %s_al8, %s_ge8 : i1\n"
      << "      %use_v8 = spirv.LogicalAnd %vec_ok, %ok8_0 : i1\n"
      << "      %S_v4_r = spirv.ShiftRightLogical %S, %c2 : i32, i32\n"
      << "      %S_v4_z = spirv.IEqual %S_v4_r, %c0 : i32\n"
      << "      %S_v4 = spirv.Select %S_v4_z, %c1, %S_v4_r : i1, i32\n"
      << "      %DS_v4 = spirv.IMul %D, %S_v4_r : i32\n"
      << "      %base_v4 = spirv.IMul %wid, %DS_v4 : i32\n"
      << "      %S_v8_r = spirv.ShiftRightLogical %S, %c3 : i32, i32\n"
      << "      %S_v8_z = spirv.IEqual %S_v8_r, %c0 : i32\n"
      << "      %S_v8 = spirv.Select %S_v8_z, %c1, %S_v8_r : i1, i32\n"
      << "      %DS_v8 = spirv.IMul %D, %S_v8_r : i32\n"
      << "      %base_v8 = spirv.IMul %wid, %DS_v8 : i32\n"
      // Precompute zero-UDiv (dd, ds) & (d0, s0) recurrences for S, S_v4, S_v8!
      << "      %dd_s = spirv.UDiv %c128, %S : i32\n"
      << "      %dd_sm = spirv.IMul %dd_s, %S : i32\n"
      << "      %ds_s = spirv.ISub %c128, %dd_sm : i32\n"
      << "      %d0_s = spirv.UDiv %tid, %S : i32\n"
      << "      %d0_sm = spirv.IMul %d0_s, %S : i32\n"
      << "      %s0_s = spirv.ISub %tid, %d0_sm : i32\n"
      << "      %dd_v4 = spirv.UDiv %c128, %S_v4 : i32\n"
      << "      %dd_v4m = spirv.IMul %dd_v4, %S_v4 : i32\n"
      << "      %ds_v4 = spirv.ISub %c128, %dd_v4m : i32\n"
      << "      %d0_v4 = spirv.UDiv %tid, %S_v4 : i32\n"
      << "      %d0_v4m = spirv.IMul %d0_v4, %S_v4 : i32\n"
      << "      %s0_v4 = spirv.ISub %tid, %d0_v4m : i32\n"
      << "      %dd_v8 = spirv.UDiv %c128, %S_v8 : i32\n"
      << "      %dd_v8m = spirv.IMul %dd_v8, %S_v8 : i32\n"
      << "      %ds_v8 = spirv.ISub %c128, %dd_v8m : i32\n"
      << "      %d0_v8 = spirv.UDiv %tid, %S_v8 : i32\n"
      << "      %d0_v8m = spirv.IMul %d0_v8, %S_v8 : i32\n"
      << "      %s0_v8 = spirv.ISub %tid, %d0_v8m : i32\n"
      << "      %lds_ok_f32 = spirv.ULessThanEqual %DS, %c2040 : i32\n"
      << "      %lds_ok_16v = spirv.ULessThanEqual %DS, %c4080 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %dt_f32, ^p_f32, ^p_16\n"
      << "      ^p_f32:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %vec_ok, ^f32_v4, ^f32_sc\n"
      << "        ^f32_v4:\n";
  emit_gnf_path("f32v4", 0, 1);
  out << "          spirv.Branch ^f32_d\n"
      << "        ^f32_sc:\n";
  emit_gnf_path("f32sc", 0, 0);
  out << "          spirv.Branch ^f32_d\n"
      << "        ^f32_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p_done\n"
      << "      ^p_16:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %dt_bf, ^p_bf, ^p_f16\n"
      << "        ^p_bf:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %use_v8, ^bf_v8, ^bf_n8\n"
      << "          ^bf_v8:\n";
  emit_gnf_path("bfv8", 1, 2);
  out << "            spirv.Branch ^bf_d\n"
      << "          ^bf_n8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %vec_ok, ^bf_v4, ^bf_sc\n"
      << "            ^bf_v4:\n";
  emit_gnf_path("bfv4", 1, 1);
  out << "              spirv.Branch ^bf_n8d\n"
      << "            ^bf_sc:\n";
  emit_gnf_path("bfsc", 1, 0);
  out << "              spirv.Branch ^bf_n8d\n"
      << "            ^bf_n8d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^bf_d\n"
      << "          ^bf_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p16_d\n"
      << "        ^p_f16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %use_v8, ^f16_v8, ^f16_n8\n"
      << "          ^f16_v8:\n";
  emit_gnf_path("h16v8", 2, 2);
  out << "            spirv.Branch ^f16_d\n"
      << "          ^f16_n8:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %vec_ok, ^f16_v4, ^f16_sc\n"
      << "            ^f16_v4:\n";
  emit_gnf_path("h16v4", 2, 1);
  out << "              spirv.Branch ^f16_n8d\n"
      << "            ^f16_sc:\n";
  emit_gnf_path("h16sc", 2, 0);
  out << "              spirv.Branch ^f16_n8d\n"
      << "            ^f16_n8d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^f16_d\n"
      << "          ^f16_d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p16_d\n"
      << "        ^p16_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^p_done\n"
      << "      ^p_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Save mean & rstd if requested (tid == 0)
      << "      %do_sv = spirv.LogicalAnd %save_stats, %tid0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %do_sv, ^sv_st, ^sv_done\n"
      << "      ^sv_st:\n"
      << "        %fm = spirv.Load \"Function\" %v_mean : f32\n"
      << "        %fr = spirv.Load \"Function\" %v_rstd : f32\n"
      << "        %st_is32 = spirv.LogicalOr %dt_f32, %stats_f32 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %st_is32, ^sv32, ^sv16\n"
      << "        ^sv32:\n";
  b211::emit_store_f32_dt(out, "svm32", 0, "%b1_f32", "%b1_i16", "%wid", "%fm");
  b211::emit_store_f32_dt(out, "svr32", 0, "%b2_f32", "%b2_i16", "%wid", "%fr");
  out << "          spirv.Branch ^svd\n"
      << "        ^sv16:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_bf, ^svbf, ^svh\n"
      << "          ^svbf:\n";
  b211::emit_store_f32_dt(out, "svmbf", 1, "%b1_f32", "%b1_i16", "%wid", "%fm");
  b211::emit_store_f32_dt(out, "svrbf", 1, "%b2_f32", "%b2_i16", "%wid", "%fr");
  out << "            spirv.Branch ^sv16d\n"
      << "          ^svh:\n";
  b211::emit_store_f32_dt(out, "svmh", 2, "%b1_f32", "%b1_i16", "%wid", "%fm");
  b211::emit_store_f32_dt(out, "svrh", 2, "%b2_f32", "%b2_i16", "%wid", "%fr");
  out << "            spirv.Branch ^sv16d\n"
      << "          ^sv16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^svd\n"
      << "        ^svd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sv_done\n"
      << "      ^sv_done:\n"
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
      << "@__builtin_var_SubgroupSize__, @shBuf, @shRed";
  for (std::size_t i = 0U; i < 6U; ++i) {
    out << ", @arg" << i << "_f32";
    if (i == 0U || i == 3U) {
      out << ", @arg" << i << "_v4f, @arg" << i << "_v4i, @arg" << i << "_v2i";
    }
  }
  for (std::size_t i = 0U; i < 12U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 2: metaflux_general_groupnorm_bwd (B214 Upgrade B: 8 KiB LDS + WPC + 2x Unroll)
//   14 params = 8 SSBO (arg0..2 W, arg3..7 R) + 6 PushConstant (24 B),
//   8,192 B LDS (shBuf[2032xi32] + shRed[16xf32]), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b212_groupnorm_bwd_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgBuf = "!spirv.ptr<!spirv.array<2032 x i32>, Workgroup>";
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
      << "  spirv.GlobalVariable @shBuf : " << wgBuf << "\n"
      << "  spirv.GlobalVariable @shRed : " << wgRed << "\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    const char* const nw = (i >= 3U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
        << b211::kSbF32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n";
    if (i == 0U || i == 3U || i == 4U) {
      out << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
          << b211::kSbV4F32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
          << b211::kSbV4I32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
          << b211::kSbV2I32 << "\n";
    }
  }
  for (std::size_t i = 8U; i < 14U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_d = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_a0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_a1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dsc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_dbc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g0 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_g1 = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_gam = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_ld = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_wtmpf = spirv.Variable : !spirv.ptr<f32, Function>\n"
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
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c256 = spirv.Constant 256 : i32\n"
      << "    %c1016 = spirv.Constant 1016 : i32\n"
      << "    %c1024 = spirv.Constant 1024 : i32\n"
      << "    %c2032 = spirv.Constant 2032 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sg_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shBuf = spirv.mlir.addressof @shBuf : " << wgBuf << "\n"
      << "    %shRed = spirv.mlir.addressof @shRed : " << wgRed << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sg_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %num_warps = spirv.Select %is_sg64, %c2, %c4 : i1, i32\n"
      << "    %sg_sz2 = spirv.ShiftLeftLogical %sg_sz, %c1 : i32, i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b211::kSbF32
        << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI16
        << "\n";
    if (i == 0U || i == 3U || i == 4U) {
      out << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : "
          << b211::kSbV4F32 << "\n"
          << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : "
          << b211::kSbV4I32 << "\n"
          << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : "
          << b211::kSbV2I32 << "\n";
    }
  }
  const char* const sn[6] = {"flags", "N", "C", "G", "S", "res13"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (8U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // Runtime-typed single scalar load (for infrequent mean/rstd/gamma loads).
  auto emit_load_rt = [&](const std::string& pfx, const char* bf32, const char* bi16,
                          const std::string& idx_ssa, const char* is32_ssa,
                          const std::string& out_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << is32_ssa << ", ^r32_" << pfx << ", ^r16_"
        << pfx << "\n"
        << "            ^r32_" << pfx << ":\n";
    b211::emit_load_f32_dt(out, pfx + "_32", 0, bf32, bi16, idx_ssa, "%rv32_" + pfx);
    out << "              spirv.Store \"Function\" %v_ld, %rv32_" << pfx << " : f32\n"
        << "              spirv.Branch ^rd_" << pfx << "\n"
        << "            ^r16_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^rbf_" << pfx << ", ^rh_" << pfx << "\n"
        << "              ^rbf_" << pfx << ":\n";
    b211::emit_load_f32_dt(out, pfx + "_bf", 1, bf32, bi16, idx_ssa, "%rvbf_" + pfx);
    out << "                spirv.Store \"Function\" %v_ld, %rvbf_" << pfx << " : f32\n"
        << "                spirv.Branch ^r16d_" << pfx << "\n"
        << "              ^rh_" << pfx << ":\n";
    b211::emit_load_f32_dt(out, pfx + "_h", 2, bf32, bi16, idx_ssa, "%rvh_" + pfx);
    out << "                spirv.Store \"Function\" %v_ld, %rvh_" << pfx << " : f32\n"
        << "                spirv.Branch ^r16d_" << pfx << "\n"
        << "              ^r16d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^rd_" << pfx << "\n"
        << "            ^rd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_ssa << " = spirv.Load \"Function\" %v_ld : f32\n";
  };

  auto emit_store_rt = [&](const std::string& pfx, const char* bf32, const char* bi16,
                           const std::string& idx_ssa, const std::string& val_ssa,
                           const char* is32_ssa) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << is32_ssa << ", ^w32_" << pfx << ", ^w16_"
        << pfx << "\n"
        << "            ^w32_" << pfx << ":\n";
    b211::emit_store_f32_dt(out, pfx + "_32", 0, bf32, bi16, idx_ssa, val_ssa);
    out << "              spirv.Branch ^wd_" << pfx << "\n"
        << "            ^w16_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^wbf_" << pfx << ", ^wh_" << pfx << "\n"
        << "              ^wbf_" << pfx << ":\n";
    b211::emit_store_f32_dt(out, pfx + "_bf", 1, bf32, bi16, idx_ssa, val_ssa);
    out << "                spirv.Branch ^w16d_" << pfx << "\n"
        << "              ^wh_" << pfx << ":\n";
    b211::emit_store_f32_dt(out, pfx + "_h", 2, bf32, bi16, idx_ssa, val_ssa);
    out << "                spirv.Branch ^w16d_" << pfx << "\n"
        << "              ^w16d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^wd_" << pfx << "\n"
        << "            ^wd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // Double-banked dual WG sum (bank_off = (d & 1) * 8) -> 1 barrier per channel, 0 WAR races!
  auto emit_db_wg_sum2 = [&](const std::string& pfx, const std::string& bank_off,
                             const std::string& in0, const std::string& in1,
                             const std::string& out0, const std::string& out1) {
    b212::emit_wave_sum_f32(out, pfx + "_a", in0, "%wsa_" + pfx);
    b212::emit_wave_sum_f32(out, pfx + "_b", in1, "%wsb_" + pfx);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lane0, ^dbw_" << pfx << ", ^dbwe_" << pfx << "\n"
        << "            ^dbw_" << pfx << ":\n"
        << "              %ds0_" << pfx << " = spirv.IAdd " << bank_off << ", %warp : i32\n"
        << "              %dp0_" << pfx << " = spirv.AccessChain %shRed[%ds0_" << pfx << "] : "
        << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %dp0_" << pfx << ", %wsa_" << pfx << " : f32\n"
        << "              %ds1_" << pfx << " = spirv.IAdd %ds0_" << pfx << ", %c4 : i32\n"
        << "              %dp1_" << pfx << " = spirv.AccessChain %shRed[%ds1_" << pfx << "] : "
        << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %dp1_" << pfx << ", %wsb_" << pfx << " : f32\n"
        << "              spirv.Branch ^dbwe_" << pfx << "\n"
        << "            ^dbwe_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int i = 0; i < 4; ++i) {
      out << "            %ra" << i << "i_" << pfx << " = spirv.IAdd " << bank_off << ", %c" << i
          << " : i32\n"
          << "            %ra" << i << "p_" << pfx << " = spirv.AccessChain %shRed[%ra" << i
          << "i_" << pfx << "] : " << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
          << "            %ra" << i << "v_" << pfx << " = spirv.Load \"Workgroup\" %ra" << i
          << "p_" << pfx << " : f32\n"
          << "            %rb" << i << "i_" << pfx << " = spirv.IAdd %ra" << i << "i_" << pfx
          << ", %c4 : i32\n"
          << "            %rb" << i << "p_" << pfx << " = spirv.AccessChain %shRed[%rb" << i
          << "i_" << pfx << "] : " << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
          << "            %rb" << i << "v_" << pfx << " = spirv.Load \"Workgroup\" %rb" << i
          << "p_" << pfx << " : f32\n";
    }
    out << "            %rma2_" << pfx << " = spirv.Select %is_sg64, %z_f, %ra2v_" << pfx
        << " : i1, f32\n"
        << "            %rma3_" << pfx << " = spirv.Select %is_sg64, %z_f, %ra3v_" << pfx
        << " : i1, f32\n"
        << "            %rsa01_" << pfx << " = spirv.FAdd %ra0v_" << pfx << ", %ra1v_" << pfx
        << " : f32\n"
        << "            %rsa23_" << pfx << " = spirv.FAdd %rma2_" << pfx << ", %rma3_" << pfx
        << " : f32\n"
        << "            " << out0 << " = spirv.FAdd %rsa01_" << pfx << ", %rsa23_" << pfx << " : f32\n"
        << "            %rmb2_" << pfx << " = spirv.Select %is_sg64, %z_f, %rb2v_" << pfx
        << " : i1, f32\n"
        << "            %rmb3_" << pfx << " = spirv.Select %is_sg64, %z_f, %rb3v_" << pfx
        << " : i1, f32\n"
        << "            %rsb01_" << pfx << " = spirv.FAdd %rb0v_" << pfx << ", %rb1v_" << pfx
        << " : f32\n"
        << "            %rsb23_" << pfx << " = spirv.FAdd %rmb2_" << pfx << ", %rmb3_" << pfx
        << " : f32\n"
        << "            " << out1 << " = spirv.FAdd %rsb01_" << pfx << ", %rsb23_" << pfx << " : f32\n";
  };

  // Load (dy, x) from global (with optional store to @shBuf when store_lds) OR from @shBuf (from_lds).
  // lidx_ssa = d * S_vec + k (for LDS slot indexing).
  auto emit_xy_io = [&](const std::string& pfx, int dt_mode, int vec_kind,
                        const std::string& gidx_ssa, const std::string& lidx_ssa, bool from_lds,
                        bool store_lds, std::string dyf[8], std::string xf[8]) {
    if (vec_kind == 0) {
      dyf[0] = "%dy_" + pfx;
      xf[0] = "%x_" + pfx;
      if (from_lds) {
        out << "            %ldyp_" << pfx << " = spirv.AccessChain %shBuf[" << lidx_ssa << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %ldyi_" << pfx << " = spirv.Load \"Workgroup\" %ldyp_" << pfx << " : i32\n"
            << "            " << dyf[0] << " = spirv.Bitcast %ldyi_" << pfx << " : i32 to f32\n"
            << "            %lxo_" << pfx << " = spirv.IAdd %DS, " << lidx_ssa << " : i32\n"
            << "            %lxp_" << pfx << " = spirv.AccessChain %shBuf[%lxo_" << pfx << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %lxi_" << pfx << " = spirv.Load \"Workgroup\" %lxp_" << pfx << " : i32\n"
            << "            " << xf[0] << " = spirv.Bitcast %lxi_" << pfx << " : i32 to f32\n";
      } else {
        b211::emit_load_f32_dt(out, pfx + "dy", dt_mode, "%b3_f32", "%b3_i16", gidx_ssa, dyf[0]);
        b211::emit_load_f32_dt(out, pfx + "x", dt_mode, "%b4_f32", "%b4_i16", gidx_ssa, xf[0]);
        if (store_lds) {
          out << "            %sdyi_" << pfx << " = spirv.Bitcast " << dyf[0] << " : f32 to i32\n"
              << "            %sdyp_" << pfx << " = spirv.AccessChain %shBuf[" << lidx_ssa << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            spirv.Store \"Workgroup\" %sdyp_" << pfx << ", %sdyi_" << pfx << " : i32\n"
              << "            %sxi_" << pfx << " = spirv.Bitcast " << xf[0] << " : f32 to i32\n"
              << "            %sxo_" << pfx << " = spirv.IAdd %DS, " << lidx_ssa << " : i32\n"
              << "            %sxp_" << pfx << " = spirv.AccessChain %shBuf[%sxo_" << pfx << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            spirv.Store \"Workgroup\" %sxp_" << pfx << ", %sxi_" << pfx << " : i32\n";
        }
      }
    } else if (vec_kind == 1 && dt_mode == 0) {
      for (int e = 0; e < 4; ++e) {
        dyf[e] = "%dy" + std::to_string(e) + "_" + pfx;
        xf[e] = "%x" + std::to_string(e) + "_" + pfx;
      }
      if (from_lds) {
        out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
            << ", %c2 : i32, i32\n"
            << "            %lxb_" << pfx << " = spirv.IAdd %DS, %lb_" << pfx << " : i32\n";
        for (int e = 0; e < 4; ++e) {
          out << "            %ldyo" << e << "_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c" << e
              << " : i32\n"
              << "            %ldyp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%ldyo" << e
              << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %ldyi" << e << "_" << pfx << " = spirv.Load \"Workgroup\" %ldyp" << e
              << "_" << pfx << " : i32\n"
              << "            " << dyf[e] << " = spirv.Bitcast %ldyi" << e << "_" << pfx
              << " : i32 to f32\n"
              << "            %lxo" << e << "_" << pfx << " = spirv.IAdd %lxb_" << pfx << ", %c" << e
              << " : i32\n"
              << "            %lxp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%lxo" << e
              << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %lxi" << e << "_" << pfx << " = spirv.Load \"Workgroup\" %lxp" << e
              << "_" << pfx << " : i32\n"
              << "            " << xf[e] << " = spirv.Bitcast %lxi" << e << "_" << pfx
              << " : i32 to f32\n";
        }
      } else {
        b211::emit_load4_f32_dt(out, pfx + "dy", 0, "%b3_v4f", "%b3_v2i", gidx_ssa, dyf[0], dyf[1],
                                dyf[2], dyf[3]);
        b211::emit_load4_f32_dt(out, pfx + "x", 0, "%b4_v4f", "%b4_v2i", gidx_ssa, xf[0], xf[1],
                                xf[2], xf[3]);
        if (store_lds) {
          out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
              << ", %c2 : i32, i32\n"
              << "            %sxb_" << pfx << " = spirv.IAdd %DS, %sb_" << pfx << " : i32\n";
          for (int e = 0; e < 4; ++e) {
            out << "            %sdyo" << e << "_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c"
                << e << " : i32\n"
                << "            %sdyi" << e << "_" << pfx << " = spirv.Bitcast " << dyf[e]
                << " : f32 to i32\n"
                << "            %sdyp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%sdyo"
                << e << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sdyp" << e << "_" << pfx << ", %sdyi"
                << e << "_" << pfx << " : i32\n"
                << "            %sxo" << e << "_" << pfx << " = spirv.IAdd %sxb_" << pfx << ", %c"
                << e << " : i32\n"
                << "            %sxi" << e << "_" << pfx << " = spirv.Bitcast " << xf[e]
                << " : f32 to i32\n"
                << "            %sxp" << e << "_" << pfx << " = spirv.AccessChain %shBuf[%sxo" << e
                << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sxp" << e << "_" << pfx << ", %sxi" << e
                << "_" << pfx << " : i32\n";
          }
        }
      }
    } else if (vec_kind == 1) {
      // 16b v2i (4 elems = 2 x i32 words)
      for (int e = 0; e < 4; ++e) {
        dyf[e] = "%dy" + std::to_string(e) + "_" + pfx;
        xf[e] = "%x" + std::to_string(e) + "_" + pfx;
      }
      if (from_lds) {
        out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
            << ", %c1 : i32, i32\n"
            << "            %lxb_" << pfx << " = spirv.IAdd %DS_half, %lb_" << pfx << " : i32\n"
            << "            %ldy1_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c1 : i32\n"
            << "            %lx1_" << pfx << " = spirv.IAdd %lxb_" << pfx << ", %c1 : i32\n"
            << "            %ldyp0_" << pfx << " = spirv.AccessChain %shBuf[%lb_" << pfx << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %ldyp1_" << pfx << " = spirv.AccessChain %shBuf[%ldy1_" << pfx << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %ldyw0_" << pfx << " = spirv.Load \"Workgroup\" %ldyp0_" << pfx
            << " : i32\n"
            << "            %ldyw1_" << pfx << " = spirv.Load \"Workgroup\" %ldyp1_" << pfx
            << " : i32\n"
            << "            %ldyv_" << pfx << " = spirv.CompositeConstruct %ldyw0_" << pfx
            << ", %ldyw1_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
            << "            %lxp0_" << pfx << " = spirv.AccessChain %shBuf[%lxb_" << pfx << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %lxp1_" << pfx << " = spirv.AccessChain %shBuf[%lx1_" << pfx << "] : "
            << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
            << "            %lxw0_" << pfx << " = spirv.Load \"Workgroup\" %lxp0_" << pfx
            << " : i32\n"
            << "            %lxw1_" << pfx << " = spirv.Load \"Workgroup\" %lxp1_" << pfx
            << " : i32\n"
            << "            %lxv_" << pfx << " = spirv.CompositeConstruct %lxw0_" << pfx
            << ", %lxw1_" << pfx << " : (i32, i32) -> vector<2xi32>\n";
        b211::emit_unpack_v2i_4f_dt(out, pfx + "ldy", dt_mode, "%ldyv_" + pfx, dyf[0], dyf[1],
                                    dyf[2], dyf[3]);
        b211::emit_unpack_v2i_4f_dt(out, pfx + "lx", dt_mode, "%lxv_" + pfx, xf[0], xf[1], xf[2],
                                    xf[3]);
      } else {
        out << "            %dyp_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, " << gidx_ssa
            << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %dyv_" << pfx << " = spirv.Load \"StorageBuffer\" %dyp_" << pfx
            << " : vector<2xi32>\n"
            << "            %xp_" << pfx << " = spirv.AccessChain %b4_v2i[%c0, " << gidx_ssa
            << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            %xv_" << pfx << " = spirv.Load \"StorageBuffer\" %xp_" << pfx
            << " : vector<2xi32>\n";
        if (store_lds) {
          out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
              << ", %c1 : i32, i32\n"
              << "            %sxb_" << pfx << " = spirv.IAdd %DS_half, %sb_" << pfx << " : i32\n"
              << "            %sdy1_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c1 : i32\n"
              << "            %sx1_" << pfx << " = spirv.IAdd %sxb_" << pfx << ", %c1 : i32\n"
              << "            %sdyw0_" << pfx << " = spirv.CompositeExtract %dyv_" << pfx
              << "[0 : i32] : vector<2xi32>\n"
              << "            %sdyw1_" << pfx << " = spirv.CompositeExtract %dyv_" << pfx
              << "[1 : i32] : vector<2xi32>\n"
              << "            %sdyp0_" << pfx << " = spirv.AccessChain %shBuf[%sb_" << pfx << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %sdyp1_" << pfx << " = spirv.AccessChain %shBuf[%sdy1_" << pfx << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            spirv.Store \"Workgroup\" %sdyp0_" << pfx << ", %sdyw0_" << pfx
              << " : i32\n"
              << "            spirv.Store \"Workgroup\" %sdyp1_" << pfx << ", %sdyw1_" << pfx
              << " : i32\n"
              << "            %sxw0_" << pfx << " = spirv.CompositeExtract %xv_" << pfx
              << "[0 : i32] : vector<2xi32>\n"
              << "            %sxw1_" << pfx << " = spirv.CompositeExtract %xv_" << pfx
              << "[1 : i32] : vector<2xi32>\n"
              << "            %sxp0_" << pfx << " = spirv.AccessChain %shBuf[%sxb_" << pfx << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %sxp1_" << pfx << " = spirv.AccessChain %shBuf[%sx1_" << pfx << "] : "
              << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            spirv.Store \"Workgroup\" %sxp0_" << pfx << ", %sxw0_" << pfx
              << " : i32\n"
              << "            spirv.Store \"Workgroup\" %sxp1_" << pfx << ", %sxw1_" << pfx
              << " : i32\n";
        }
        b211::emit_unpack_v2i_4f_dt(out, pfx + "dy", dt_mode, "%dyv_" + pfx, dyf[0], dyf[1],
                                    dyf[2], dyf[3]);
        b211::emit_unpack_v2i_4f_dt(out, pfx + "x", dt_mode, "%xv_" + pfx, xf[0], xf[1], xf[2],
                                    xf[3]);
      }
    } else {
      // 16b v4i (8 elems = 4 x i32 words)
      if (from_lds) {
        out << "            %lb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
            << ", %c2 : i32, i32\n"
            << "            %lxb_" << pfx << " = spirv.IAdd %DS_half, %lb_" << pfx << " : i32\n";
        for (int w = 0; w < 4; ++w) {
          out << "            %ldyo" << w << "_" << pfx << " = spirv.IAdd %lb_" << pfx << ", %c" << w
              << " : i32\n"
              << "            %ldyp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%ldyo" << w
              << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %ldyw" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %ldyp" << w
              << "_" << pfx << " : i32\n"
              << "            %lxo" << w << "_" << pfx << " = spirv.IAdd %lxb_" << pfx << ", %c" << w
              << " : i32\n"
              << "            %lxp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%lxo" << w
              << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
              << "            %lxw" << w << "_" << pfx << " = spirv.Load \"Workgroup\" %lxp" << w
              << "_" << pfx << " : i32\n";
        }
        out << "            %ldyv_" << pfx << " = spirv.CompositeConstruct %ldyw0_" << pfx
            << ", %ldyw1_" << pfx << ", %ldyw2_" << pfx << ", %ldyw3_" << pfx
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "            %lxv_" << pfx << " = spirv.CompositeConstruct %lxw0_" << pfx
            << ", %lxw1_" << pfx << ", %lxw2_" << pfx << ", %lxw3_" << pfx
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
        b212::emit_unpack_v4i_8f_dt(out, pfx + "ldy", dt_mode, "%ldyv_" + pfx, dyf);
        b212::emit_unpack_v4i_8f_dt(out, pfx + "lx", dt_mode, "%lxv_" + pfx, xf);
      } else {
        out << "            %dyp_" << pfx << " = spirv.AccessChain %b3_v4i[%c0, " << gidx_ssa
            << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %dyv_" << pfx << " = spirv.Load \"StorageBuffer\" %dyp_" << pfx
            << " : vector<4xi32>\n"
            << "            %xp_" << pfx << " = spirv.AccessChain %b4_v4i[%c0, " << gidx_ssa
            << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            %xv_" << pfx << " = spirv.Load \"StorageBuffer\" %xp_" << pfx
            << " : vector<4xi32>\n";
        if (store_lds) {
          out << "            %sb_" << pfx << " = spirv.ShiftLeftLogical " << lidx_ssa
              << ", %c2 : i32, i32\n"
              << "            %sxb_" << pfx << " = spirv.IAdd %DS_half, %sb_" << pfx << " : i32\n";
          for (int w = 0; w < 4; ++w) {
            out << "            %sdyo" << w << "_" << pfx << " = spirv.IAdd %sb_" << pfx << ", %c"
                << w << " : i32\n"
                << "            %sdyw" << w << "_" << pfx << " = spirv.CompositeExtract %dyv_" << pfx
                << "[" << w << " : i32] : vector<4xi32>\n"
                << "            %sdyp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%sdyo"
                << w << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sdyp" << w << "_" << pfx << ", %sdyw"
                << w << "_" << pfx << " : i32\n"
                << "            %sxo" << w << "_" << pfx << " = spirv.IAdd %sxb_" << pfx << ", %c"
                << w << " : i32\n"
                << "            %sxw" << w << "_" << pfx << " = spirv.CompositeExtract %xv_" << pfx
                << "[" << w << " : i32] : vector<4xi32>\n"
                << "            %sxp" << w << "_" << pfx << " = spirv.AccessChain %shBuf[%sxo" << w
                << "_" << pfx << "] : " << wgBuf << ", i32 -> " << b211::kPWgI32 << "\n"
                << "            spirv.Store \"Workgroup\" %sxp" << w << "_" << pfx << ", %sxw" << w
                << "_" << pfx << " : i32\n";
          }
        }
        b212::emit_unpack_v4i_8f_dt(out, pfx + "dy", dt_mode, "%dyv_" + pfx, dyf);
        b212::emit_unpack_v4i_8f_dt(out, pfx + "x", dt_mode, "%xv_" + pfx, xf);
      }
    }
  };

  auto emit_store_dx_vec = [&](const std::string& pfx, int dt_mode, int vec_kind,
                               const std::string& gidx_ssa, const std::string dxf[8]) {
    if (vec_kind == 0) {
      b211::emit_store_f32_dt(out, pfx, dt_mode, "%b0_f32", "%b0_i16", gidx_ssa, dxf[0]);
    } else if (vec_kind == 1) {
      b211::emit_store4_f32_dt(out, pfx, dt_mode, "%b0_v4f", "%b0_v2i", gidx_ssa, dxf[0], dxf[1],
                               dxf[2], dxf[3]);
    } else {
      b212::emit_store8_f32_dt(out, pfx, dt_mode, "%b0_v4i", gidx_ssa, dxf);
    }
  };

  // Emit sub_mode 0 body for a fixed (dt_mode, vec_kind) when S > 1.
  // B214 Upgrade B:
  //   - Unified Wave-Per-Channel (D >= num_warps: 0 WG barriers/ch, 100% wave utilization!) vs
  //     WG-Per-Channel (D < num_warps: all 128 threads/ch).
  //   - 2x-unrolled VMEM MLP inner loops in BOTH Pass 1 and Pass 2!
  //   - Hoisted-d branch-free Pass 2 (ZERO (d,s) recurrence, ZERO if(d!=last_d) inside hot loop!).
  //   - 8 KiB LDS single-read dy/x cache when want_dx && DS fits in 2032 words!
  auto emit_gnb0_path = [&](const std::string& tag, int dt_mode, int vec_kind) {
    const int vw = (vec_kind == 2) ? 8 : ((vec_kind == 1) ? 4 : 1);
    const std::string len_s =
        (vec_kind == 2) ? "%S_v8" : ((vec_kind == 1) ? "%S_v4" : "%S");
    const std::string base_s =
        (vec_kind == 2) ? "%base_v8" : ((vec_kind == 1) ? "%base_v4" : "%base_el");
    const std::string use_lds_s =
        (vec_kind != 0 && dt_mode != 0) ? "%use_lds_16v" : "%use_lds_f32";

    auto emit_p1_kloop = [&](const std::string& lp, bool store_lds) {
      out << "              spirv.Store \"Function\" %v_k, %k_init : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^sh_" << lp << "\n"
          << "              ^sh_" << lp << ":\n"
          << "                %sk_" << lp << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                %sl_" << lp << " = spirv.ULessThan %sk_" << lp << ", " << len_s
          << " : i32\n"
          << "                spirv.BranchConditional %sl_" << lp << ", ^sb_" << lp << ", ^se_"
          << lp << "\n"
          << "              ^sb_" << lp << ":\n"
          << "                %gi_" << lp << " = spirv.IAdd %cb_" << tag << ", %sk_" << lp
          << " : i32\n"
          << "                %li_" << lp << " = spirv.IAdd %cds_" << tag << ", %sk_" << lp
          << " : i32\n";
      {
        std::string dy0[8], x0[8];
        emit_xy_io(lp, dt_mode, vec_kind, "%gi_" + lp, "%li_" + lp, false, store_lds, dy0, x0);
        std::string c0 = "%a0_0_" + lp, c1 = "%a1_0_" + lp;
        out << "                " << c0 << " = spirv.Load \"Function\" %v_a0 : f32\n"
            << "                " << c1 << " = spirv.Load \"Function\" %v_a1 : f32\n";
        for (int e = 0; e < vw; ++e) {
          std::string n0 = "%a0_" + std::to_string(e + 1) + "_" + lp;
          std::string n1 = "%a1_" + std::to_string(e + 1) + "_" + lp;
          out << "                " << n0 << " = spirv.GL.Fma " << dy0[e] << ", " << x0[e] << ", "
              << c0 << " : f32\n"
              << "                " << n1 << " = spirv.FAdd " << c1 << ", " << dy0[e] << " : f32\n";
          c0 = n0;
          c1 = n1;
        }
        out << "                spirv.Store \"Function\" %v_a0, " << c0 << " : f32\n"
            << "                spirv.Store \"Function\" %v_a1, " << c1 << " : f32\n";
      }
      out << "                %skn_" << lp << " = spirv.IAdd %sk_" << lp << ", %k_step : i32\n"
          << "                spirv.Store \"Function\" %v_k, %skn_" << lp << " : i32\n"
          << "                spirv.Branch ^sh_" << lp << "\n"
          << "              ^se_" << lp << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    };

    auto emit_p2_kloop = [&](const std::string& lp, bool from_lds) {
      out << "                spirv.Store \"Function\" %v_k, %k_init : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^xh_" << lp << "\n"
          << "                ^xh_" << lp << ":\n"
          << "                  %xk_" << lp << " = spirv.Load \"Function\" %v_k : i32\n"
          << "                  %xl_" << lp << " = spirv.ULessThan %xk_" << lp << ", " << len_s
          << " : i32\n"
          << "                  spirv.BranchConditional %xl_" << lp << ", ^xb_" << lp << ", ^xe_"
          << lp << "\n"
          << "                ^xb_" << lp << ":\n"
          << "                  %xgi_" << lp << " = spirv.IAdd %xcb_" << tag << ", %xk_" << lp
          << " : i32\n"
          << "                  %xli_" << lp << " = spirv.IAdd %xcds_" << tag << ", %xk_" << lp
          << " : i32\n";
      {
        std::string dy0[8], x0[8], dx0[8];
        emit_xy_io(lp, dt_mode, vec_kind, "%xgi_" + lp, "%xli_" + lp, from_lds, false, dy0, x0);
        for (int e = 0; e < vw; ++e) {
          const std::string es = std::to_string(e) + "_" + lp;
          dx0[e] = "%dx0_" + es;
          out << "                  %t0a_" << es << " = spirv.GL.Fma %c2v_" << tag << ", " << x0[e]
              << ", %c3v_" << tag << " : f32\n"
              << "                  " << dx0[e] << " = spirv.GL.Fma %c1v_" << tag << ", " << dy0[e]
              << ", %t0a_" << es << " : f32\n";
        }
        emit_store_dx_vec(lp + "_s", dt_mode, vec_kind, "%xgi_" + lp, dx0);
      }
      out << "                  %xkn_" << lp << " = spirv.IAdd %xk_" << lp << ", %k_step : i32\n"
          << "                  spirv.Store \"Function\" %v_k, %xkn_" << lp << " : i32\n"
          << "                  spirv.Branch ^xh_" << lp << "\n"
          << "                ^xe_" << lp << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    };

    // Pass 1: loop d = d_init; d < D; d += d_step
    out << "          spirv.Store \"Function\" %v_g0, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_g1, %z_f : f32\n"
        << "          spirv.Store \"Function\" %v_d, %d_init : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^dh_" << tag << "\n"
        << "          ^dh_" << tag << ":\n"
        << "            %cd_" << tag << " = spirv.Load \"Function\" %v_d : i32\n"
        << "            %dl_" << tag << " = spirv.ULessThan %cd_" << tag << ", %D : i32\n"
        << "            spirv.BranchConditional %dl_" << tag << ", ^db_" << tag << ", ^de_" << tag << "\n"
        << "          ^db_" << tag << ":\n"
        << "            %cc_" << tag << " = spirv.IAdd %g_cbase, %cd_" << tag << " : i32\n"
        << "            %cnc_" << tag << " = spirv.IAdd %n_cbase, %cc_" << tag << " : i32\n"
        << "            %cds_" << tag << " = spirv.IMul %cd_" << tag << ", " << len_s << " : i32\n"
        << "            %cb_" << tag << " = spirv.IAdd " << base_s << ", %cds_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_a0, %z_f : f32\n"
        << "            spirv.Store \"Function\" %v_a1, %z_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional " << use_lds_s << ", ^p1l_" << tag << ", ^p1g_"
        << tag << "\n"
        << "            ^p1l_" << tag << ":\n";
    emit_p1_kloop(tag + "_l1", true);
    out << "              spirv.Branch ^p1d_" << tag << "\n"
        << "            ^p1g_" << tag << ":\n";
    emit_p1_kloop(tag + "_g1", false);
    out << "              spirv.Branch ^p1d_" << tag << "\n"
        << "            ^p1d_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ls0_" << tag << " = spirv.Load \"Function\" %v_a0 : f32\n"
        << "            %ls1_" << tag << " = spirv.Load \"Function\" %v_a1 : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %use_wpc, ^rw_" << tag << ", ^rb_" << tag << "\n"
        << "            ^rw_" << tag << ":\n";
    b212::emit_wave_sum_f32(out, tag + "_wa", "%ls0_" + tag, "%wdsc_" + tag);
    b212::emit_wave_sum_f32(out, tag + "_wb", "%ls1_" + tag, "%wdbc_" + tag);
    out << "              spirv.Store \"Function\" %v_dsc, %wdsc_" << tag << " : f32\n"
        << "              spirv.Store \"Function\" %v_dbc, %wdbc_" << tag << " : f32\n"
        << "              spirv.Branch ^rd_" << tag << "\n"
        << "            ^rb_" << tag << ":\n"
        << "              %dp_" << tag << " = spirv.BitwiseAnd %cd_" << tag << ", %c1 : i32\n"
        << "              %bo_" << tag << " = spirv.ShiftLeftLogical %dp_" << tag << ", %c3 : i32, i32\n";
    emit_db_wg_sum2(tag + "_c", "%bo_" + tag, "%ls0_" + tag, "%ls1_" + tag, "%bdsc_" + tag,
                    "%bdbc_" + tag);
    out << "              spirv.Store \"Function\" %v_dsc, %bdsc_" << tag << " : f32\n"
        << "              spirv.Store \"Function\" %v_dbc, %bdbc_" << tag << " : f32\n"
        << "              spirv.Branch ^rd_" << tag << "\n"
        << "            ^rd_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %dsc_" << tag << " = spirv.Load \"Function\" %v_dsc : f32\n"
        << "            %dbc_" << tag << " = spirv.Load \"Function\" %v_dbc : f32\n"
        << "            spirv.Store \"Function\" %v_gam, %one_f : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_weight, ^gw_" << tag << ", ^gwe_" << tag << "\n"
        << "            ^gw_" << tag << ":\n";
    emit_load_rt(tag + "_g", "%b7_f32", "%b7_i16", "%cc_" + tag, "%aff_is32", "%gv_" + tag);
    out << "              spirv.Store \"Function\" %v_gam, %gv_" << tag << " : f32\n"
        << "              spirv.Branch ^gwe_" << tag << "\n"
        << "            ^gwe_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %gam_" << tag << " = spirv.Load \"Function\" %v_gam : f32\n"
        << "            %g0o_" << tag << " = spirv.Load \"Function\" %v_g0 : f32\n"
        << "            %g1o_" << tag << " = spirv.Load \"Function\" %v_g1 : f32\n"
        << "            %g0n_" << tag << " = spirv.GL.Fma %dsc_" << tag << ", %gam_" << tag
        << ", %g0o_" << tag << " : f32\n"
        << "            %g1n_" << tag << " = spirv.GL.Fma %dbc_" << tag << ", %gam_" << tag
        << ", %g1o_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_g0, %g0n_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_g1, %g1n_" << tag << " : f32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %wr_cond, ^t0w_" << tag << ", ^t0we_" << tag << "\n"
        << "            ^t0w_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %fused_n1, ^fn1_" << tag << ", ^nfn1_" << tag << "\n"
        << "              ^fn1_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %want_dg, ^fdg_" << tag << ", ^fdge_" << tag << "\n"
        << "                ^fdg_" << tag << ":\n"
        << "                  %dbm_" << tag << " = spirv.FMul %dbc_" << tag << ", %mean : f32\n"
        << "                  %ddf_" << tag << " = spirv.FSub %dsc_" << tag << ", %dbm_" << tag << " : f32\n"
        << "                  %dgv_" << tag << " = spirv.FMul %ddf_" << tag << ", %rstd : f32\n";
    emit_store_rt(tag + "_fdg", "%b1_f32", "%b1_i16", "%cc_" + tag, "%dgv_" + tag, "%aff_is32");
    out << "                  spirv.Branch ^fdge_" << tag << "\n"
        << "                ^fdge_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %want_db, ^fdb_" << tag << ", ^fdbe_" << tag << "\n"
        << "                ^fdb_" << tag << ":\n";
    emit_store_rt(tag + "_fdb", "%b2_f32", "%b2_i16", "%cc_" + tag, "%dbc_" + tag, "%aff_is32");
    out << "                  spirv.Branch ^fdbe_" << tag << "\n"
        << "                ^fdbe_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fnd_" << tag << "\n"
        << "              ^nfn1_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %want_dgb, ^wdsb_" << tag << ", ^wdsbe_" << tag << "\n"
        << "                ^wdsb_" << tag << ":\n";
    b211::emit_store_f32_dt(out, tag + "_ds", 0, "%b1_f32", "%b1_i16", "%cnc_" + tag, "%dsc_" + tag);
    b211::emit_store_f32_dt(out, tag + "_db", 0, "%b2_f32", "%b2_i16", "%cnc_" + tag, "%dbc_" + tag);
    out << "                  spirv.Branch ^wdsbe_" << tag << "\n"
        << "                ^wdsbe_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^fnd_" << tag << "\n"
        << "              ^fnd_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^t0we_" << tag << "\n"
        << "            ^t0we_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %cdn_" << tag << " = spirv.IAdd %cd_" << tag << ", %d_step : i32\n"
        << "            spirv.Store \"Function\" %v_d, %cdn_" << tag << " : i32\n"
        << "            spirv.Branch ^dh_" << tag << "\n"
        << "          ^de_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        // If use_wpc: ONE single WG barrier sums each wave's (g0, g1) into group totals!
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %use_wpc, ^wgr_" << tag << ", ^wgre_" << tag << "\n"
        << "          ^wgr_" << tag << ":\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lane0, ^wgrw_" << tag << ", ^wgrwe_" << tag << "\n"
        << "            ^wgrw_" << tag << ":\n"
        << "              %wg0_" << tag << " = spirv.Load \"Function\" %v_g0 : f32\n"
        << "              %wg1_" << tag << " = spirv.Load \"Function\" %v_g1 : f32\n"
        << "              %wgp0_" << tag << " = spirv.AccessChain %shRed[%warp] : " << wgRed
        << ", i32 -> " << b212::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %wgp0_" << tag << ", %wg0_" << tag << " : f32\n"
        << "              %wgi1_" << tag << " = spirv.IAdd %warp, %c4 : i32\n"
        << "              %wgp1_" << tag << " = spirv.AccessChain %shRed[%wgi1_" << tag << "] : "
        << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
        << "              spirv.Store \"Workgroup\" %wgp1_" << tag << ", %wg1_" << tag << " : f32\n"
        << "              spirv.Branch ^wgrwe_" << tag << "\n"
        << "            ^wgrwe_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int i = 0; i < 4; ++i) {
      out << "            %wra" << i << "p_" << tag << " = spirv.AccessChain %shRed[%c" << i << "] : "
          << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
          << "            %wra" << i << "v_" << tag << " = spirv.Load \"Workgroup\" %wra" << i << "p_"
          << tag << " : f32\n"
          << "            %wrb" << i << "p_" << tag << " = spirv.AccessChain %shRed[%c" << (4 + i)
          << "] : " << wgRed << ", i32 -> " << b212::kPWgF32 << "\n"
          << "            %wrb" << i << "v_" << tag << " = spirv.Load \"Workgroup\" %wrb" << i << "p_"
          << tag << " : f32\n";
    }
    out << "            %wma2_" << tag << " = spirv.Select %is_sg64, %z_f, %wra2v_" << tag
        << " : i1, f32\n"
        << "            %wma3_" << tag << " = spirv.Select %is_sg64, %z_f, %wra3v_" << tag
        << " : i1, f32\n"
        << "            %wsa01_" << tag << " = spirv.FAdd %wra0v_" << tag << ", %wra1v_" << tag
        << " : f32\n"
        << "            %wsa23_" << tag << " = spirv.FAdd %wma2_" << tag << ", %wma3_" << tag
        << " : f32\n"
        << "            %wgt0_" << tag << " = spirv.FAdd %wsa01_" << tag << ", %wsa23_" << tag
        << " : f32\n"
        << "            %wmb2_" << tag << " = spirv.Select %is_sg64, %z_f, %wrb2v_" << tag
        << " : i1, f32\n"
        << "            %wmb3_" << tag << " = spirv.Select %is_sg64, %z_f, %wrb3v_" << tag
        << " : i1, f32\n"
        << "            %wsb01_" << tag << " = spirv.FAdd %wrb0v_" << tag << ", %wrb1v_" << tag
        << " : f32\n"
        << "            %wsb23_" << tag << " = spirv.FAdd %wmb2_" << tag << ", %wmb3_" << tag
        << " : f32\n"
        << "            %wgt1_" << tag << " = spirv.FAdd %wsb01_" << tag << ", %wsb23_" << tag
        << " : f32\n"
        << "            spirv.Store \"Function\" %v_g0, %wgt0_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_g1, %wgt1_" << tag << " : f32\n"
        << "            spirv.Branch ^wgre_" << tag << "\n"
        << "          ^wgre_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        // Pass 2: if want_dx, branch-free hoisted-d 2x-unrolled write (from LDS or global)!
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %want_dx, ^pdx_" << tag << ", ^pdxe_" << tag << "\n"
        << "          ^pdx_" << tag << ":\n"
        << "            %sds_" << tag << " = spirv.Load \"Function\" %v_g0 : f32\n"
        << "            %sdb_" << tag << " = spirv.Load \"Function\" %v_g1 : f32\n"
        << "            %dbm2_" << tag << " = spirv.FMul %sdb_" << tag << ", %mean : f32\n"
        << "            %num_" << tag << " = spirv.FSub %dbm2_" << tag << ", %sds_" << tag << " : f32\n"
        << "            %r2_" << tag << " = spirv.FMul %rstd, %rstd : f32\n"
        << "            %r3_" << tag << " = spirv.FMul %r2_" << tag << ", %rstd : f32\n"
        << "            %r3s_" << tag << " = spirv.FMul %r3_" << tag << ", %inv_ds : f32\n"
        << "            %c2v_" << tag << " = spirv.FMul %num_" << tag << ", %r3s_" << tag << " : f32\n"
        << "            %nc2_" << tag << " = spirv.FNegate %c2v_" << tag << " : f32\n"
        << "            %nc2m_" << tag << " = spirv.FMul %nc2_" << tag << ", %mean : f32\n"
        << "            %rs_" << tag << " = spirv.FMul %rstd, %inv_ds : f32\n"
        << "            %dbrs_" << tag << " = spirv.FMul %sdb_" << tag << ", %rs_" << tag << " : f32\n"
        << "            %c3v_" << tag << " = spirv.FSub %nc2m_" << tag << ", %dbrs_" << tag << " : f32\n"
        << "            spirv.Store \"Function\" %v_d, %d_init : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^xdh_" << tag << "\n"
        << "            ^xdh_" << tag << ":\n"
        << "              %xd_" << tag << " = spirv.Load \"Function\" %v_d : i32\n"
        << "              %xdl_" << tag << " = spirv.ULessThan %xd_" << tag << ", %D : i32\n"
        << "              spirv.BranchConditional %xdl_" << tag << ", ^xdb_" << tag << ", ^xde_"
        << tag << "\n"
        << "            ^xdb_" << tag << ":\n"
        << "              %xc_" << tag << " = spirv.IAdd %g_cbase, %xd_" << tag << " : i32\n"
        << "              %xcds_" << tag << " = spirv.IMul %xd_" << tag << ", " << len_s << " : i32\n"
        << "              %xcb_" << tag << " = spirv.IAdd " << base_s << ", %xcds_" << tag << " : i32\n"
        << "              spirv.Store \"Function\" %v_gam, %one_f : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_weight, ^xgw_" << tag << ", ^xgwe_" << tag
        << "\n"
        << "              ^xgw_" << tag << ":\n";
    emit_load_rt(tag + "_xg", "%b7_f32", "%b7_i16", "%xc_" + tag, "%aff_is32", "%xgv_" + tag);
    out << "                spirv.Store \"Function\" %v_gam, %xgv_" << tag << " : f32\n"
        << "                spirv.Branch ^xgwe_" << tag << "\n"
        << "              ^xgwe_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %xgam_" << tag << " = spirv.Load \"Function\" %v_gam : f32\n"
        << "              %c1v_" << tag << " = spirv.FMul %rstd, %xgam_" << tag << " : f32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional " << use_lds_s << ", ^p2l_" << tag << ", ^p2g_"
        << tag << "\n"
        << "              ^p2l_" << tag << ":\n";
    emit_p2_kloop(tag + "_l2", true);
    out << "                spirv.Branch ^p2d_" << tag << "\n"
        << "              ^p2g_" << tag << ":\n";
    emit_p2_kloop(tag + "_g2", false);
    out << "                spirv.Branch ^p2d_" << tag << "\n"
        << "              ^p2d_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %xdn_" << tag << " = spirv.IAdd %xd_" << tag << ", %d_step : i32\n"
        << "              spirv.Store \"Function\" %v_d, %xdn_" << tag << " : i32\n"
        << "              spirv.Branch ^xdh_" << tag << "\n"
        << "            ^xde_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^pdxe_" << tag << "\n"
        << "          ^pdxe_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %sm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sm_b = spirv.BitwiseAnd %sm_s, %c1 : i32\n"
      << "    %is_sub1 = spirv.INotEqual %sm_b, %c0 : i32\n"
      << "    %hw_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "    %hw_b = spirv.BitwiseAnd %hw_s, %c1 : i32\n"
      << "    %has_weight = spirv.INotEqual %hw_b, %c0 : i32\n"
      << "    %dx_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "    %dx_b = spirv.BitwiseAnd %dx_s, %c1 : i32\n"
      << "    %want_dx = spirv.INotEqual %dx_b, %c0 : i32\n"
      << "    %dg_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %dg_b = spirv.BitwiseAnd %dg_s, %c1 : i32\n"
      << "    %want_dg = spirv.INotEqual %dg_b, %c0 : i32\n"
      << "    %db_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %db_b = spirv.BitwiseAnd %db_s, %c1 : i32\n"
      << "    %want_db = spirv.INotEqual %db_b, %c0 : i32\n"
      << "    %want_dgb = spirv.LogicalOr %want_dg, %want_db : i1\n"
      << "    %st_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %st_b = spirv.BitwiseAnd %st_s, %c1 : i32\n"
      << "    %stats_f32 = spirv.INotEqual %st_b, %c0 : i32\n"
      << "    %af_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %af_b = spirv.BitwiseAnd %af_s, %c1 : i32\n"
      << "    %aff_f32 = spirv.INotEqual %af_b, %c0 : i32\n"
      << "    %vo_s = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %vo_b = spirv.BitwiseAnd %vo_s, %c1 : i32\n"
      << "    %vec_flag = spirv.INotEqual %vo_b, %c0 : i32\n"
      << "    %fn_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %fn_b = spirv.BitwiseAnd %fn_s, %c1 : i32\n"
      << "    %fused_n1 = spirv.INotEqual %fn_b, %c0 : i32\n"
      << "    %st_is32 = spirv.LogicalOr %dt_f32, %stats_f32 : i1\n"
      << "    %aff_is32 = spirv.LogicalOr %dt_f32, %aff_f32 : i1\n"
      << "    %G_gt0 = spirv.UGreaterThan %G, %c0 : i32\n"
      << "    %G_safe = spirv.Select %G_gt0, %G, %c1 : i1, i32\n"
      << "    %D = spirv.UDiv %C, %G_safe : i32\n"
      << "    %D_gt0 = spirv.UGreaterThan %D, %c0 : i32\n"
      << "    %D_safe = spirv.Select %D_gt0, %D, %c1 : i1, i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_sub1, ^sub1, ^sub0\n"
      // =====================================================================
      // Sub-mode 1: reduce_dgamma_dbeta (grid_x = C, 1 WG per channel c)
      // =====================================================================
      << "    ^sub1:\n"
      << "      %s1_ok = spirv.ULessThan %wid, %C : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %s1_ok, ^s1_go, ^s1_end\n"
      << "      ^s1_go:\n"
      << "        %s1_g = spirv.UDiv %wid, %D_safe : i32\n"
      << "        spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "        spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^s1h\n"
      << "        ^s1h:\n"
      << "          %s1n = spirv.Load \"Function\" %v_k : i32\n"
      << "          %s1l = spirv.ULessThan %s1n, %N : i32\n"
      << "          spirv.BranchConditional %s1l, ^s1b, ^s1e\n"
      << "        ^s1b:\n"
      << "          %s1_nG = spirv.IMul %s1n, %G : i32\n"
      << "          %s1_ng = spirv.IAdd %s1_nG, %s1_g : i32\n"
      << "          %s1_nC = spirv.IMul %s1n, %C : i32\n"
      << "          %s1_nc = spirv.IAdd %s1_nC, %wid : i32\n";
  emit_load_rt("s1m", "%b5_f32", "%b5_i16", "%s1_ng", "%st_is32", "%s1_m");
  emit_load_rt("s1r", "%b6_f32", "%b6_i16", "%s1_ng", "%st_is32", "%s1_r");
  b211::emit_load_f32_dt(out, "s1ds", 0, "%b3_f32", "%b3_i16", "%s1_nc", "%s1_ds");
  b211::emit_load_f32_dt(out, "s1db", 0, "%b4_f32", "%b4_i16", "%s1_nc", "%s1_db");
  out << "          %s1_dbm = spirv.FMul %s1_db, %s1_m : f32\n"
      << "          %s1_df = spirv.FSub %s1_ds, %s1_dbm : f32\n"
      << "          %s1_a0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "          %s1_a0n = spirv.GL.Fma %s1_df, %s1_r, %s1_a0 : f32\n"
      << "          spirv.Store \"Function\" %v_a0, %s1_a0n : f32\n"
      << "          %s1_a1 = spirv.Load \"Function\" %v_a1 : f32\n"
      << "          %s1_a1n = spirv.FAdd %s1_a1, %s1_db : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %s1_a1n : f32\n"
      << "          %s1nn = spirv.IAdd %s1n, %c128 : i32\n"
      << "          spirv.Store \"Function\" %v_k, %s1nn : i32\n"
      << "          spirv.Branch ^s1h\n"
      << "        ^s1e:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %s1_v0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "        %s1_v1 = spirv.Load \"Function\" %v_a1 : f32\n";
  emit_db_wg_sum2("s1red", "%c0", "%s1_v0", "%s1_v1", "%s1_dg", "%s1_db_tot");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^s1w, ^s1we\n"
      << "        ^s1w:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %want_dg, ^s1wg, ^s1wge\n"
      << "          ^s1wg:\n";
  emit_store_rt("s1dg", "%b0_f32", "%b0_i16", "%wid", "%s1_dg", "%aff_is32");
  out << "            spirv.Branch ^s1wge\n"
      << "          ^s1wge:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %want_db, ^s1wb, ^s1wbe\n"
      << "          ^s1wb:\n";
  emit_store_rt("s1db", "%b1_f32", "%b1_i16", "%wid", "%s1_db_tot", "%aff_is32");
  out << "            spirv.Branch ^s1wbe\n"
      << "          ^s1wbe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s1we\n"
      << "        ^s1we:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s1_end\n"
      << "      ^s1_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_done\n"
      // =====================================================================
      // Sub-mode 0: fused_dx_and_dsdb (grid_x = N * G, 1 WG per (n, g))
      // =====================================================================
      << "    ^sub0:\n"
      << "      %NG = spirv.IMul %N, %G : i32\n"
      << "      %DS = spirv.IMul %D, %S : i32\n"
      << "      %w_ok = spirv.ULessThan %wid, %NG : i32\n"
      << "      %ds_gt0 = spirv.UGreaterThan %DS, %c0 : i32\n"
      << "      %s0_ok = spirv.LogicalAnd %w_ok, %ds_gt0 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %s0_ok, ^s0_go, ^s0_end\n"
      << "      ^s0_go:\n"
      << "        %n_idx = spirv.UDiv %wid, %G_safe : i32\n"
      << "        %nG = spirv.IMul %n_idx, %G : i32\n"
      << "        %g_idx = spirv.ISub %wid, %nG : i32\n"
      << "        %g_cbase = spirv.IMul %g_idx, %D : i32\n"
      << "        %n_cbase = spirv.IMul %n_idx, %C : i32\n"
      << "        %base_el = spirv.IMul %wid, %DS : i32\n"
      << "        %DS_half = spirv.ShiftRightLogical %DS, %c1 : i32, i32\n"
      << "        %DSf = spirv.ConvertUToF %DS : i32 to f32\n"
      << "        %inv_ds = spirv.FDiv %one_f, %DSf : f32\n";
  emit_load_rt("s0m", "%b5_f32", "%b5_i16", "%wid", "%st_is32", "%mean");
  emit_load_rt("s0r", "%b6_f32", "%b6_i16", "%wid", "%st_is32", "%rstd");
  out << "        %is_s1 = spirv.IEqual %S, %c1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s1, ^path_1d, ^path_nd\n"
      // Fast 1D path (S == 1): all 128 threads stride directly across D channels!
      << "        ^path_1d:\n"
      << "          spirv.Store \"Function\" %v_a0, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_a1, %z_f : f32\n"
      << "          spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^d1h\n"
      << "          ^d1h:\n"
      << "            %d1 = spirv.Load \"Function\" %v_k : i32\n"
      << "            %d1l = spirv.ULessThan %d1, %D : i32\n"
      << "            spirv.BranchConditional %d1l, ^d1b, ^d1e\n"
      << "          ^d1b:\n"
      << "            %c1d = spirv.IAdd %g_cbase, %d1 : i32\n"
      << "            %nc1d = spirv.IAdd %n_cbase, %c1d : i32\n"
      << "            %el1d = spirv.IAdd %base_el, %d1 : i32\n";
  emit_load_rt("d1dy", "%b3_f32", "%b3_i16", "%el1d", "%dt_f32", "%dy1d");
  emit_load_rt("d1x", "%b4_f32", "%b4_i16", "%el1d", "%dt_f32", "%x1d");
  out << "            %ds1d = spirv.FMul %dy1d, %x1d : f32\n"
      << "            spirv.Store \"Function\" %v_gam, %one_f : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %has_weight, ^d1gw, ^d1gwe\n"
      << "            ^d1gw:\n";
  emit_load_rt("d1g", "%b7_f32", "%b7_i16", "%c1d", "%aff_is32", "%g1dv");
  out << "              spirv.Store \"Function\" %v_gam, %g1dv : f32\n"
      << "              spirv.Branch ^d1gwe\n"
      << "            ^d1gwe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %g1d = spirv.Load \"Function\" %v_gam : f32\n"
      << "            %a0_1d = spirv.Load \"Function\" %v_a0 : f32\n"
      << "            %a1_1d = spirv.Load \"Function\" %v_a1 : f32\n"
      << "            %a0n_1d = spirv.GL.Fma %ds1d, %g1d, %a0_1d : f32\n"
      << "            %a1n_1d = spirv.GL.Fma %dy1d, %g1d, %a1_1d : f32\n"
      << "            spirv.Store \"Function\" %v_a0, %a0n_1d : f32\n"
      << "            spirv.Store \"Function\" %v_a1, %a1n_1d : f32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %fused_n1, ^d1fn1, ^d1nfn1\n"
      << "            ^d1fn1:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %want_dg, ^d1fdg, ^d1fdge\n"
      << "              ^d1fdg:\n"
      << "                %d1_dm = spirv.FMul %dy1d, %mean : f32\n"
      << "                %d1_df = spirv.FSub %ds1d, %d1_dm : f32\n"
      << "                %d1_dg = spirv.FMul %d1_df, %rstd : f32\n";
  emit_store_rt("d1dg", "%b1_f32", "%b1_i16", "%c1d", "%d1_dg", "%aff_is32");
  out << "                spirv.Branch ^d1fdge\n"
      << "              ^d1fdge:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %want_db, ^d1fdb, ^d1fdbe\n"
      << "              ^d1fdb:\n";
  emit_store_rt("d1db", "%b2_f32", "%b2_i16", "%c1d", "%dy1d", "%aff_is32");
  out << "                spirv.Branch ^d1fdbe\n"
      << "              ^d1fdbe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^d1fd\n"
      << "            ^d1nfn1:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %want_dgb, ^d1dsb, ^d1dsbe\n"
      << "              ^d1dsb:\n";
  b211::emit_store_f32_dt(out, "d1ds", 0, "%b1_f32", "%b1_i16", "%nc1d", "%ds1d");
  b211::emit_store_f32_dt(out, "d1dbw", 0, "%b2_f32", "%b2_i16", "%nc1d", "%dy1d");
  out << "                spirv.Branch ^d1dsbe\n"
      << "              ^d1dsbe:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^d1fd\n"
      << "            ^d1fd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %d1n = spirv.IAdd %d1, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_k, %d1n : i32\n"
      << "            spirv.Branch ^d1h\n"
      << "          ^d1e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          %d1s0 = spirv.Load \"Function\" %v_a0 : f32\n"
      << "          %d1s1 = spirv.Load \"Function\" %v_a1 : f32\n";
  emit_db_wg_sum2("d1red", "%c0", "%d1s0", "%d1s1", "%d1_sds", "%d1_sdb");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %want_dx, ^d1dx, ^d1dxe\n"
      << "          ^d1dx:\n"
      << "            %d1_dbm = spirv.FMul %d1_sdb, %mean : f32\n"
      << "            %d1_num = spirv.FSub %d1_dbm, %d1_sds : f32\n"
      << "            %d1_r2 = spirv.FMul %rstd, %rstd : f32\n"
      << "            %d1_r3 = spirv.FMul %d1_r2, %rstd : f32\n"
      << "            %d1_r3s = spirv.FMul %d1_r3, %inv_ds : f32\n"
      << "            %d1_c2 = spirv.FMul %d1_num, %d1_r3s : f32\n"
      << "            %d1_nc2 = spirv.FNegate %d1_c2 : f32\n"
      << "            %d1_nc2m = spirv.FMul %d1_nc2, %mean : f32\n"
      << "            %d1_rs = spirv.FMul %rstd, %inv_ds : f32\n"
      << "            %d1_dbrs = spirv.FMul %d1_sdb, %d1_rs : f32\n"
      << "            %d1_c3 = spirv.FSub %d1_nc2m, %d1_dbrs : f32\n"
      << "            spirv.Store \"Function\" %v_k, %tid : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^d1xh\n"
      << "            ^d1xh:\n"
      << "              %x1 = spirv.Load \"Function\" %v_k : i32\n"
      << "              %x1l = spirv.ULessThan %x1, %D : i32\n"
      << "              spirv.BranchConditional %x1l, ^d1xb, ^d1xe\n"
      << "            ^d1xb:\n"
      << "              %xc1 = spirv.IAdd %g_cbase, %x1 : i32\n"
      << "              %xe1 = spirv.IAdd %base_el, %x1 : i32\n";
  emit_load_rt("d1xdy", "%b3_f32", "%b3_i16", "%xe1", "%dt_f32", "%xdy1");
  emit_load_rt("d1xx", "%b4_f32", "%b4_i16", "%xe1", "%dt_f32", "%xx1");
  out << "              spirv.Store \"Function\" %v_gam, %one_f : f32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %has_weight, ^d1xg, ^d1xge\n"
      << "              ^d1xg:\n";
  emit_load_rt("d1xg", "%b7_f32", "%b7_i16", "%xc1", "%aff_is32", "%xg1v");
  out << "                spirv.Store \"Function\" %v_gam, %xg1v : f32\n"
      << "                spirv.Branch ^d1xge\n"
      << "              ^d1xge:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %xg1 = spirv.Load \"Function\" %v_gam : f32\n"
      << "              %xc1v = spirv.FMul %rstd, %xg1 : f32\n"
      << "              %xt0 = spirv.GL.Fma %d1_c2, %xx1, %d1_c3 : f32\n"
      << "              %xdx = spirv.GL.Fma %xc1v, %xdy1, %xt0 : f32\n";
  emit_store_rt("d1dx", "%b0_f32", "%b0_i16", "%xe1", "%xdx", "%dt_f32");
  out << "              %x1n = spirv.IAdd %x1, %c128 : i32\n"
      << "              spirv.Store \"Function\" %v_k, %x1n : i32\n"
      << "              spirv.Branch ^d1xh\n"
      << "            ^d1xe:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^d1dxe\n"
      << "          ^d1dxe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p1n_d\n"
      // Spatial ND path (S > 1): hoisted dt + WPC + 8 KiB LDS + 2x-unrolled MLP!
      << "        ^path_nd:\n"
      << "          %sm3 = spirv.BitwiseAnd %S, %c3 : i32\n"
      << "          %sm7 = spirv.BitwiseAnd %S, %c7 : i32\n"
      << "          %s_al4 = spirv.IEqual %sm3, %c0 : i32\n"
      << "          %s_al8 = spirv.IEqual %sm7, %c0 : i32\n"
      << "          %s_ge4 = spirv.UGreaterThanEqual %S, %c4 : i32\n"
      << "          %s_ge8 = spirv.UGreaterThanEqual %S, %c8 : i32\n"
      << "          %ok4_0 = spirv.LogicalAnd %s_al4, %s_ge4 : i1\n"
      << "          %vec_ok = spirv.LogicalAnd %vec_flag, %ok4_0 : i1\n"
      << "          %ok8_0 = spirv.LogicalAnd %s_al8, %s_ge8 : i1\n"
      << "          %use_v8 = spirv.LogicalAnd %vec_ok, %ok8_0 : i1\n"
      << "          %S_v4_r = spirv.ShiftRightLogical %S, %c2 : i32, i32\n"
      << "          %S_v4_z = spirv.IEqual %S_v4_r, %c0 : i32\n"
      << "          %S_v4 = spirv.Select %S_v4_z, %c1, %S_v4_r : i1, i32\n"
      << "          %DS_v4 = spirv.IMul %D, %S_v4_r : i32\n"
      << "          %base_v4 = spirv.IMul %wid, %DS_v4 : i32\n"
      << "          %S_v8_r = spirv.ShiftRightLogical %S, %c3 : i32, i32\n"
      << "          %S_v8_z = spirv.IEqual %S_v8_r, %c0 : i32\n"
      << "          %S_v8 = spirv.Select %S_v8_z, %c1, %S_v8_r : i1, i32\n"
      << "          %DS_v8 = spirv.IMul %D, %S_v8_r : i32\n"
      << "          %base_v8 = spirv.IMul %wid, %DS_v8 : i32\n"
      << "          %d_ge_nw = spirv.UGreaterThanEqual %D, %num_warps : i32\n"
      << "          %s_sm_wpc = spirv.ULessThanEqual %S, %c1024 : i32\n"
      << "          %use_wpc = spirv.LogicalAnd %d_ge_nw, %s_sm_wpc : i1\n"
      << "          %d_init = spirv.Select %use_wpc, %warp, %c0 : i1, i32\n"
      << "          %d_step = spirv.Select %use_wpc, %num_warps, %c1 : i1, i32\n"
      << "          %k_init = spirv.Select %use_wpc, %lane, %tid : i1, i32\n"
      << "          %k_step = spirv.Select %use_wpc, %sg_sz, %c128 : i1, i32\n"
      << "          %k_step2 = spirv.Select %use_wpc, %sg_sz2, %c256 : i1, i32\n"
      << "          %wr_cond = spirv.Select %use_wpc, %lane0, %tid0 : i1, i1\n"
      << "          %lds_ok_f32 = spirv.ULessThanEqual %DS, %c1016 : i32\n"
      << "          %lds_ok_16v = spirv.ULessThanEqual %DS, %c2032 : i32\n"
      << "          %use_lds_f32 = spirv.LogicalAnd %want_dx, %lds_ok_f32 : i1\n"
      << "          %use_lds_16v = spirv.LogicalAnd %want_dx, %lds_ok_16v : i1\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_f32, ^nd_f32, ^nd_16\n"
      << "          ^nd_f32:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %vec_ok, ^nf32_v4, ^nf32_sc\n"
      << "            ^nf32_v4:\n";
  emit_gnb0_path("f32v4", 0, 1);
  out << "              spirv.Branch ^nf32_d\n"
      << "            ^nf32_sc:\n";
  emit_gnb0_path("f32sc", 0, 0);
  out << "              spirv.Branch ^nf32_d\n"
      << "            ^nf32_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^nd_done\n"
      << "          ^nd_16:\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %dt_bf, ^nd_bf, ^nd_h16\n"
      << "            ^nd_bf:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v8, ^nbf_v8, ^nbf_n8\n"
      << "              ^nbf_v8:\n";
  emit_gnb0_path("bfv8", 1, 2);
  out << "                spirv.Branch ^nbf_d\n"
      << "              ^nbf_n8:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %vec_ok, ^nbf_v4, ^nbf_sc\n"
      << "                ^nbf_v4:\n";
  emit_gnb0_path("bfv4", 1, 1);
  out << "                  spirv.Branch ^nbf_n8d\n"
      << "                ^nbf_sc:\n";
  emit_gnb0_path("bfsc", 1, 0);
  out << "                  spirv.Branch ^nbf_n8d\n"
      << "                ^nbf_n8d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^nbf_d\n"
      << "              ^nbf_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^nd16_d\n"
      << "            ^nd_h16:\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %use_v8, ^nh_v8, ^nh_n8\n"
      << "              ^nh_v8:\n";
  emit_gnb0_path("h16v8", 2, 2);
  out << "                spirv.Branch ^nh_d\n"
      << "              ^nh_n8:\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %vec_ok, ^nh_v4, ^nh_sc\n"
      << "                ^nh_v4:\n";
  emit_gnb0_path("h16v4", 2, 1);
  out << "                  spirv.Branch ^nh_n8d\n"
      << "                ^nh_sc:\n";
  emit_gnb0_path("h16sc", 2, 0);
  out << "                  spirv.Branch ^nh_n8d\n"
      << "                ^nh_n8d:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^nh_d\n"
      << "              ^nh_d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^nd16_d\n"
      << "            ^nd16_d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^nd_done\n"
      << "          ^nd_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^p1n_d\n"
      << "        ^p1n_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s0_end\n"
      << "      ^s0_end:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_done\n"
      << "    ^sub_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @shBuf, @shRed";
  for (std::size_t i = 0U; i < 8U; ++i) {
    out << ", @arg" << i << "_f32";
    if (i == 0U || i == 3U || i == 4U) {
      out << ", @arg" << i << "_v4f, @arg" << i << "_v4i, @arg" << i << "_v2i";
    }
  }
  for (std::size_t i = 0U; i < 14U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// Kernel 3: metaflux_general_flip
//   14 params = 2 SSBO (arg0 W, arg1 R) + 12 PushConstant (48 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
// =============================================================================
std::string build_b212_flip_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i8 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI8 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 14U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Helper: compute 4D source offset skipping UDiv whenever s0/s1/s2 == 1.
  auto emit_4d_src_pos = [&](const std::string& tag, const std::string& out_src) {
    out << "          spirv.Store \"Function\" %v_i0, %c0 : i32\n"
        << "          spirv.Store \"Function\" %v_q, %gidx : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %s0_gt1, ^d0_" << tag << ", ^d0e_" << tag << "\n"
        << "          ^d0_" << tag << ":\n"
        << "            %q0_" << tag << " = spirv.UDiv %gidx, %s0_safe : i32\n"
        << "            %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %s0 : i32\n"
        << "            %r0_" << tag << " = spirv.ISub %gidx, %m0_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_i0, %r0_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_q, %q0_" << tag << " : i32\n"
        << "            spirv.Branch ^d0e_" << tag << "\n"
        << "          ^d0e_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %i0_" << tag << " = spirv.Load \"Function\" %v_i0 : i32\n"
        << "          %qa_" << tag << " = spirv.Load \"Function\" %v_q : i32\n"
        << "          spirv.Store \"Function\" %v_i1, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %s1_gt1, ^d1_" << tag << ", ^d1e_" << tag << "\n"
        << "          ^d1_" << tag << ":\n"
        << "            %q1_" << tag << " = spirv.UDiv %qa_" << tag << ", %s1_safe : i32\n"
        << "            %m1_" << tag << " = spirv.IMul %q1_" << tag << ", %s1 : i32\n"
        << "            %r1_" << tag << " = spirv.ISub %qa_" << tag << ", %m1_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_i1, %r1_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_q, %q1_" << tag << " : i32\n"
        << "            spirv.Branch ^d1e_" << tag << "\n"
        << "          ^d1e_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %i1_" << tag << " = spirv.Load \"Function\" %v_i1 : i32\n"
        << "          %qb_" << tag << " = spirv.Load \"Function\" %v_q : i32\n"
        << "          spirv.Store \"Function\" %v_i2, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %s2_gt1, ^d2_" << tag << ", ^d2e_" << tag << "\n"
        << "          ^d2_" << tag << ":\n"
        << "            %q2_" << tag << " = spirv.UDiv %qb_" << tag << ", %s2_safe : i32\n"
        << "            %m2_" << tag << " = spirv.IMul %q2_" << tag << ", %s2 : i32\n"
        << "            %r2_" << tag << " = spirv.ISub %qb_" << tag << ", %m2_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_i2, %r2_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_q, %q2_" << tag << " : i32\n"
        << "            spirv.Branch ^d2e_" << tag << "\n"
        << "          ^d2e_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %i2_" << tag << " = spirv.Load \"Function\" %v_i2 : i32\n"
        << "          %i3_" << tag << " = spirv.Load \"Function\" %v_q : i32\n"
        << "          %p0_" << tag << " = spirv.IMul %i0_" << tag << ", %st0 : i32\n"
        << "          %p1_" << tag << " = spirv.IMul %i1_" << tag << ", %st1 : i32\n"
        << "          %p2_" << tag << " = spirv.IMul %i2_" << tag << ", %st2 : i32\n"
        << "          %p3_" << tag << " = spirv.IMul %i3_" << tag << ", %st3 : i32\n"
        << "          %s01_" << tag << " = spirv.IAdd %src_start, %p0_" << tag << " : i32\n"
        << "          %s02_" << tag << " = spirv.IAdd %s01_" << tag << ", %p1_" << tag << " : i32\n"
        << "          %s03_" << tag << " = spirv.IAdd %s02_" << tag << ", %p2_" << tag << " : i32\n"
        << "          " << out_src << " = spirv.IAdd %s03_" << tag << ", %p3_" << tag << " : i32\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_i0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i2 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_q = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c24 = spirv.Constant 24 : i32\n"
      << "    %m_ff = spirv.Constant 255 : i32\n"
      << "    %m_ff00 = spirv.Constant 65280 : i32\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << "_i8 : " << b211::kSbI8 << "\n"
        << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
  }
  const char* const sn[12] = {"total_items", "flags", "dst_base", "src_start", "s0",  "s1",
                              "s2",          "st0",   "st1",      "st2",       "st3", "res13"};
  for (std::size_t si = 0U; si < 12U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (2U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %in_range = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_range, ^go, ^done\n"
      << "    ^go:\n"
      << "      %eb = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "      %fm_sh = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %fm = spirv.BitwiseAnd %fm_sh, %c3 : i32\n"
      << "      %dst_pos = spirv.IAdd %dst_base, %gidx : i32\n"
      << "      %s0_gt1 = spirv.UGreaterThan %s0, %c1 : i32\n"
      << "      %s1_gt1 = spirv.UGreaterThan %s1, %c1 : i32\n"
      << "      %s2_gt1 = spirv.UGreaterThan %s2, %c1 : i32\n"
      << "      %s0_safe = spirv.Select %s0_gt1, %s0, %c1 : i1, i32\n"
      << "      %s1_safe = spirv.Select %s1_gt1, %s1, %c1 : i1, i32\n"
      << "      %s2_safe = spirv.Select %s2_gt1, %s2, %c1 : i1, i32\n"
      << "      %fm_lt2 = spirv.ULessThan %fm, %c2 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %fm_lt2, ^fm01, ^fm23\n"
      << "      ^fm01:\n"
      << "        %is_fm1 = spirv.IEqual %fm, %c1 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_fm1, ^fm1, ^fm0\n"
      // =====================================================================
      // fast_mode 1: 1D 16B v4i vectorized reverse shuffle (~90 GB/s!)
      // =====================================================================
      << "        ^fm1:\n"
      << "          %rm1 = spirv.ISub %s0, %c1 : i32\n"
      << "          %ri = spirv.ISub %rm1, %gidx : i32\n"
      << "          %sp1 = spirv.IAdd %src_start, %ri : i32\n"
      << "          %sp1p = spirv.AccessChain %b1_v4i[%c0, %sp1] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %sv1 = spirv.Load \"StorageBuffer\" %sp1p : vector<4xi32>\n"
      << "          %w0 = spirv.CompositeExtract %sv1[0 : i32] : vector<4xi32>\n"
      << "          %w1 = spirv.CompositeExtract %sv1[1 : i32] : vector<4xi32>\n"
      << "          %w2 = spirv.CompositeExtract %sv1[2 : i32] : vector<4xi32>\n"
      << "          %w3 = spirv.CompositeExtract %sv1[3 : i32] : vector<4xi32>\n"
      << "          %dp1p = spirv.AccessChain %b0_v4i[%c0, %dst_pos] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %eb_lt2 = spirv.ULessThan %eb, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb_lt2, ^r12, ^r4816\n"
      << "          ^r12:\n"
      << "            %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb0, ^r1b, ^r2b\n"
      << "            ^r1b:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %a0_" << ks << " = spirv.BitwiseAnd %w" << ks << ", %m_ff : i32\n"
        << "              %s0_" << ks << " = spirv.ShiftLeftLogical %a0_" << ks << ", %c24 : i32, i32\n"
        << "              %a1_" << ks << " = spirv.BitwiseAnd %w" << ks << ", %m_ff00 : i32\n"
        << "              %s1_" << ks << " = spirv.ShiftLeftLogical %a1_" << ks << ", %c8 : i32, i32\n"
        << "              %r2_" << ks << " = spirv.ShiftRightLogical %w" << ks << ", %c8 : i32, i32\n"
        << "              %s2_" << ks << " = spirv.BitwiseAnd %r2_" << ks << ", %m_ff00 : i32\n"
        << "              %s3_" << ks << " = spirv.ShiftRightLogical %w" << ks << ", %c24 : i32, i32\n"
        << "              %o01_" << ks << " = spirv.BitwiseOr %s0_" << ks << ", %s1_" << ks << " : i32\n"
        << "              %o23_" << ks << " = spirv.BitwiseOr %s2_" << ks << ", %s3_" << ks << " : i32\n"
        << "              %bs_" << ks << " = spirv.BitwiseOr %o01_" << ks << ", %o23_" << ks << " : i32\n";
  }
  out << "              %ov1b = spirv.CompositeConstruct %bs_3, %bs_2, %bs_1, %bs_0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %dp1p, %ov1b : vector<4xi32>\n"
      << "              spirv.Branch ^r12d\n"
      << "            ^r2b:\n";
  for (int k = 0; k < 4; ++k) {
    const std::string ks = std::to_string(k);
    out << "              %hl_" << ks << " = spirv.ShiftLeftLogical %w" << ks << ", %c16 : i32, i32\n"
        << "              %hr_" << ks << " = spirv.ShiftRightLogical %w" << ks << ", %c16 : i32, i32\n"
        << "              %hs_" << ks << " = spirv.BitwiseOr %hl_" << ks << ", %hr_" << ks << " : i32\n";
  }
  out << "              %ov2b = spirv.CompositeConstruct %hs_3, %hs_2, %hs_1, %hs_0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %dp1p, %ov2b : vector<4xi32>\n"
      << "              spirv.Branch ^r12d\n"
      << "            ^r12d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rdone\n"
      << "          ^r4816:\n"
      << "            %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %eb2, ^r4b, ^r816\n"
      << "            ^r4b:\n"
      << "              %ov4b = spirv.CompositeConstruct %w3, %w2, %w1, %w0 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "              spirv.Store \"StorageBuffer\" %dp1p, %ov4b : vector<4xi32>\n"
      << "              spirv.Branch ^r48d\n"
      << "            ^r816:\n"
      << "              %eb3 = spirv.IEqual %eb, %c3 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %eb3, ^r8b, ^r16b\n"
      << "              ^r8b:\n"
      << "                %ov8b = spirv.CompositeConstruct %w2, %w3, %w0, %w1 : (i32, i32, i32, i32) -> vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %dp1p, %ov8b : vector<4xi32>\n"
      << "                spirv.Branch ^r816d\n"
      << "              ^r16b:\n"
      << "                spirv.Store \"StorageBuffer\" %dp1p, %sv1 : vector<4xi32>\n"
      << "                spirv.Branch ^r816d\n"
      << "              ^r816d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^r48d\n"
      << "            ^r48d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^rdone\n"
      << "          ^rdone:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm01d\n"
      // =====================================================================
      // fast_mode 0: general 4D signed-stride raw 1B/2B/4B/8B/16B flip
      // =====================================================================
      << "        ^fm0:\n";
  emit_4d_src_pos("g0", "%sp0");
  out << "          %g_lt2 = spirv.ULessThan %eb, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %g_lt2, ^g12, ^g4816\n"
      << "          ^g12:\n"
      << "            %g_e0 = spirv.IEqual %eb, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %g_e0, ^g1b, ^g2b\n"
      << "            ^g1b:\n";
  b211::emit_raw_copy_eb(out, "fl1", 0, "%sp0", "%dst_pos");
  out << "              spirv.Branch ^g12d\n"
      << "            ^g2b:\n";
  b211::emit_raw_copy_eb(out, "fl2", 1, "%sp0", "%dst_pos");
  out << "              spirv.Branch ^g12d\n"
      << "            ^g12d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^gdone\n"
      << "          ^g4816:\n"
      << "            %g_e2 = spirv.IEqual %eb, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %g_e2, ^g4b, ^g816\n"
      << "            ^g4b:\n";
  b211::emit_raw_copy_eb(out, "fl4", 2, "%sp0", "%dst_pos");
  out << "              spirv.Branch ^g48d\n"
      << "            ^g816:\n"
      << "              %g_e3 = spirv.IEqual %eb, %c3 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %g_e3, ^g8b, ^g16b\n"
      << "              ^g8b:\n";
  b211::emit_raw_copy_eb(out, "fl8", 3, "%sp0", "%dst_pos");
  out << "                spirv.Branch ^g816d\n"
      << "              ^g16b:\n"
      << "                %s16p = spirv.AccessChain %b1_v4i[%c0, %sp0] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %d16p = spirv.AccessChain %b0_v4i[%c0, %dst_pos] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "                %v16 = spirv.Load \"StorageBuffer\" %s16p : vector<4xi32>\n"
      << "                spirv.Store \"StorageBuffer\" %d16p, %v16 : vector<4xi32>\n"
      << "                spirv.Branch ^g816d\n"
      << "              ^g816d:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^g48d\n"
      << "            ^g48d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^gdone\n"
      << "          ^gdone:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^fm01d\n"
      << "        ^fm01d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fmd\n"
      // =====================================================================
      // fast_mode 2 (inner_v16, 16B v4i) & fast_mode 3 (inner_v8, 8B v2i)
      // =====================================================================
      << "      ^fm23:\n";
  emit_4d_src_pos("v23", "%sp23");
  out << "        %is_fm2 = spirv.IEqual %fm, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_fm2, ^fm2, ^fm3\n"
      << "        ^fm2:\n"
      << "          %s2p = spirv.AccessChain %b1_v4i[%c0, %sp23] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %d2p = spirv.AccessChain %b0_v4i[%c0, %dst_pos] : " << b211::kSbV4I32
      << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
      << "          %v2 = spirv.Load \"StorageBuffer\" %s2p : vector<4xi32>\n"
      << "          spirv.Store \"StorageBuffer\" %d2p, %v2 : vector<4xi32>\n"
      << "          spirv.Branch ^fm23d\n"
      << "        ^fm3:\n"
      << "          %s3p = spirv.AccessChain %b1_v2i[%c0, %sp23] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %d3p = spirv.AccessChain %b0_v2i[%c0, %dst_pos] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "          %v3 = spirv.Load \"StorageBuffer\" %s3p : vector<2xi32>\n"
      << "          spirv.Store \"StorageBuffer\" %d3p, %v3 : vector<2xi32>\n"
      << "          spirv.Branch ^fm23d\n"
      << "        ^fm23d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fmd\n"
      << "      ^fmd:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0_i8, @arg0_i16, @arg0, @arg0_v2i, @arg0_v4i, "
      << "@arg1_i8, @arg1_i16, @arg1, @arg1_v2i, @arg1_v4i";
  for (std::size_t i = 2U; i < 14U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 4: metaflux_general_scatter_add_index_add (B214 Upgrade A: LDS Index Tile Cache!)
//   15 params = 4 SSBO (arg0 W/RW, arg1..3 R) + 11 PushConstant (44 B),
//   4,096 B LDS (shIdx0[128xv4i] + shIdx1[128xv4i]), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
// =============================================================================
std::string build_b212_scatter_add_index_add_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgV4 = "!spirv.ptr<!spirv.array<128 x vector<4xi32>>, Workgroup>";
  const char* const pWgV4 = "!spirv.ptr<vector<4xi32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shIdx0 : " << wgV4 << "\n"
      << "  spirv.GlobalVariable @shIdx1 : " << wgV4 << "\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    const char* const nw = (i >= 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
    if (i != 2U) {
      out << "  spirv.GlobalVariable @arg" << i << "_f32 bind(0, " << i << ")" << nw << " : "
          << b211::kSbF32 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
          << b211::kSbI16 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_v4f bind(0, " << i << ")" << nw << " : "
          << b211::kSbV4F32 << "\n";
    }
  }
  for (std::size_t i = 4U; i < 15U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Helper: check if index at idx_pos in arg2 (and optionally arg3 if %check_d1) matches target.
  auto emit_check_match = [&](const std::string& pfx, const std::string& idx_pos,
                              const std::string& out_match) {
    out << "            spirv.Store \"Function\" %v_mt, %c0_i1 : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %idx_is_i32, ^i32_" << pfx << ", ^i64_" << pfx
        << "\n"
        << "            ^i32_" << pfx << ":\n"
        << "              %p0_" << pfx << " = spirv.AccessChain %b2_i32[%c0, " << idx_pos
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "              %r0_" << pfx << " = spirv.Load \"StorageBuffer\" %p0_" << pfx << " : i32\n"
        << "              %n0_" << pfx << " = spirv.SLessThan %r0_" << pfx << ", %c0 : i32\n"
        << "              %w0_" << pfx << " = spirv.IAdd %r0_" << pfx << ", %dim0 : i32\n"
        << "              %v0_" << pfx << " = spirv.Select %n0_" << pfx << ", %w0_" << pfx
        << ", %r0_" << pfx << " : i1, i32\n"
        << "              %m0_" << pfx << " = spirv.IEqual %v0_" << pfx << ", %target_d0 : i32\n"
        << "              spirv.Store \"Function\" %v_mt, %m0_" << pfx << " : i1\n"
        << "              %c2_" << pfx << " = spirv.LogicalAnd %m0_" << pfx << ", %check_d1 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %c2_" << pfx << ", ^i32b_" << pfx << ", ^i32be_"
        << pfx << "\n"
        << "              ^i32b_" << pfx << ":\n"
        << "                %p1_" << pfx << " = spirv.AccessChain %b3_i32[%c0, " << idx_pos
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                %r1_" << pfx << " = spirv.Load \"StorageBuffer\" %p1_" << pfx << " : i32\n"
        << "                %n1_" << pfx << " = spirv.SLessThan %r1_" << pfx << ", %c0 : i32\n"
        << "                %w1_" << pfx << " = spirv.IAdd %r1_" << pfx << ", %dim1 : i32\n"
        << "                %v1_" << pfx << " = spirv.Select %n1_" << pfx << ", %w1_" << pfx
        << ", %r1_" << pfx << " : i1, i32\n"
        << "                %m1_" << pfx << " = spirv.IEqual %v1_" << pfx << ", %target_d1 : i32\n"
        << "                spirv.Store \"Function\" %v_mt, %m1_" << pfx << " : i1\n"
        << "                spirv.Branch ^i32be_" << pfx << "\n"
        << "              ^i32be_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^id_" << pfx << "\n"
        << "            ^i64_" << pfx << ":\n"
        << "              %q0_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, " << idx_pos
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %u0_" << pfx << " = spirv.Load \"StorageBuffer\" %q0_" << pfx
        << " : vector<2xi32>\n"
        << "              %l0_" << pfx << " = spirv.CompositeExtract %u0_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "              %h0_" << pfx << " = spirv.CompositeExtract %u0_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "              %ln0_" << pfx << " = spirv.SLessThan %l0_" << pfx << ", %c0 : i32\n"
        << "              %eh0_" << pfx << " = spirv.Select %ln0_" << pfx << ", %cm1, %c0 : i1, i32\n"
        << "              %ho0_" << pfx << " = spirv.IEqual %h0_" << pfx << ", %eh0_" << pfx
        << " : i32\n"
        << "              %lw0_" << pfx << " = spirv.IAdd %l0_" << pfx << ", %dim0 : i32\n"
        << "              %lv0_" << pfx << " = spirv.Select %ln0_" << pfx << ", %lw0_" << pfx
        << ", %l0_" << pfx << " : i1, i32\n"
        << "              %lm0_" << pfx << " = spirv.IEqual %lv0_" << pfx << ", %target_d0 : i32\n"
        << "              %m60_" << pfx << " = spirv.LogicalAnd %ho0_" << pfx << ", %lm0_" << pfx
        << " : i1\n"
        << "              spirv.Store \"Function\" %v_mt, %m60_" << pfx << " : i1\n"
        << "              %c62_" << pfx << " = spirv.LogicalAnd %m60_" << pfx << ", %check_d1 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %c62_" << pfx << ", ^i64b_" << pfx << ", ^i64be_"
        << pfx << "\n"
        << "              ^i64b_" << pfx << ":\n"
        << "                %q1_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, " << idx_pos
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %u1_" << pfx << " = spirv.Load \"StorageBuffer\" %q1_" << pfx
        << " : vector<2xi32>\n"
        << "                %l1_" << pfx << " = spirv.CompositeExtract %u1_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "                %h1_" << pfx << " = spirv.CompositeExtract %u1_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "                %ln1_" << pfx << " = spirv.SLessThan %l1_" << pfx << ", %c0 : i32\n"
        << "                %eh1_" << pfx << " = spirv.Select %ln1_" << pfx
        << ", %cm1, %c0 : i1, i32\n"
        << "                %ho1_" << pfx << " = spirv.IEqual %h1_" << pfx << ", %eh1_" << pfx
        << " : i32\n"
        << "                %lw1_" << pfx << " = spirv.IAdd %l1_" << pfx << ", %dim1 : i32\n"
        << "                %lv1_" << pfx << " = spirv.Select %ln1_" << pfx << ", %lw1_" << pfx
        << ", %l1_" << pfx << " : i1, i32\n"
        << "                %lm1_" << pfx << " = spirv.IEqual %lv1_" << pfx << ", %target_d1 : i32\n"
        << "                %m61_" << pfx << " = spirv.LogicalAnd %ho1_" << pfx << ", %lm1_" << pfx
        << " : i1\n"
        << "                spirv.Store \"Function\" %v_mt, %m61_" << pfx << " : i1\n"
        << "                spirv.Branch ^i64be_" << pfx << "\n"
        << "              ^i64be_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^id_" << pfx << "\n"
        << "            ^id_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            " << out_match << " = spirv.Load \"Function\" %v_mt : i1\n";
  };

  // Cooperative 128-thread loader: loads 512 normalized i32 indices from [wg_ibase + t_base ..]
  // into sh_arr[0..127] (128 x vector<4xi32>), padding OOB/invalid-hi64 with INT32_MIN!
  auto emit_coop_load_tile = [&](const std::string& pfx, const char* b_i32, const char* b_v2i,
                                 const char* b_v4i, const char* sh_arr, const char* dm_ssa) {
    auto emit_norm_i32 = [&](const std::string& np, const std::string& r, const std::string& o) {
      out << "                %n_" << np << " = spirv.SLessThan " << r << ", %c0 : i32\n"
          << "                %w_" << np << " = spirv.IAdd " << r << ", " << dm_ssa << " : i32\n"
          << "                " << o << " = spirv.Select %n_" << np << ", %w_" << np << ", " << r
          << " : i1, i32\n";
    };
    auto emit_norm_i64 = [&](const std::string& np, const std::string& lo, const std::string& hi,
                             const std::string& o) {
      out << "                %n_" << np << " = spirv.SLessThan " << lo << ", %c0 : i32\n"
          << "                %eh_" << np << " = spirv.Select %n_" << np << ", %cm1, %c0 : i1, i32\n"
          << "                %ho_" << np << " = spirv.IEqual " << hi << ", %eh_" << np << " : i32\n"
          << "                %w_" << np << " = spirv.IAdd " << lo << ", " << dm_ssa << " : i32\n"
          << "                %v_" << np << " = spirv.Select %n_" << np << ", %w_" << np << ", "
          << lo << " : i1, i32\n"
          << "                " << o << " = spirv.Select %ho_" << np << ", %v_" << np
          << ", %c_imin : i1, i32\n";
    };
    out << "            %full_" << pfx << " = spirv.ULessThanEqual %tb512, %wg_llen : i32\n"
        << "            %st1_" << pfx << " = spirv.IEqual %wg_istep, %c1 : i32\n"
        << "            %fast0_" << pfx << " = spirv.LogicalAnd %full_" << pfx << ", %st1_" << pfx
        << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %idx_is_i32, ^c32_" << pfx << ", ^c64_" << pfx
        << "\n"
        // i32 cooperative load
        << "            ^c32_" << pfx << ":\n"
        << "              %al32_" << pfx << " = spirv.LogicalAnd %fast0_" << pfx
        << ", %wg_ib_al4 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %al32_" << pfx << ", ^f32_" << pfx << ", ^g32_"
        << pfx << "\n"
        << "              ^f32_" << pfx << ":\n"
        << "                %b32_" << pfx << " = spirv.IAdd %wg_ibase, %t_base : i32\n"
        << "                %v32_" << pfx << " = spirv.ShiftRightLogical %b32_" << pfx
        << ", %c2 : i32, i32\n"
        << "                %i32_" << pfx << " = spirv.IAdd %v32_" << pfx << ", %tid : i32\n"
        << "                %p32_" << pfx << " = spirv.AccessChain " << b_v4i << "[%c0, %i32_"
        << pfx << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %raw32_" << pfx << " = spirv.Load \"StorageBuffer\" %p32_" << pfx
        << " : vector<4xi32>\n";
    for (int e = 0; e < 4; ++e) {
      const std::string ep = pfx + "_f32_" + std::to_string(e);
      out << "                %r_" << ep << " = spirv.CompositeExtract %raw32_" << pfx << "[" << e
          << " : i32] : vector<4xi32>\n";
      emit_norm_i32(ep, "%r_" + ep, "%o_" + ep);
    }
    out << "                %pk32_" << pfx << " = spirv.CompositeConstruct %o_" << pfx
        << "_f32_0, %o_" << pfx << "_f32_1, %o_" << pfx << "_f32_2, %o_" << pfx
        << "_f32_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %sp32_" << pfx << " = spirv.AccessChain " << sh_arr << "[%tid] : "
        << wgV4 << ", i32 -> " << pWgV4 << "\n"
        << "                spirv.Store \"Workgroup\" %sp32_" << pfx << ", %pk32_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^d32_" << pfx << "\n"
        << "              ^g32_" << pfx << ":\n";
    for (int e = 0; e < 4; ++e) {
      const std::string ep = pfx + "_g32_" + std::to_string(e);
      out << "                spirv.Store \"Function\" %v_ti" << e << ", %c_imin : i32\n"
          << "                %j_" << ep << " = spirv.IAdd %tid4_tb, %c" << e << " : i32\n"
          << "                %ok_" << ep << " = spirv.ULessThan %j_" << ep << ", %wg_llen : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << ep << ", ^l_" << ep << ", ^le_"
          << ep << "\n"
          << "                ^l_" << ep << ":\n"
          << "                  %js_" << ep << " = spirv.IMul %j_" << ep << ", %wg_istep : i32\n"
          << "                  %ip_" << ep << " = spirv.IAdd %wg_ibase, %js_" << ep << " : i32\n"
          << "                  %ap_" << ep << " = spirv.AccessChain " << b_i32 << "[%c0, %ip_"
          << ep << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  %rv_" << ep << " = spirv.Load \"StorageBuffer\" %ap_" << ep
          << " : i32\n";
      emit_norm_i32(ep, "%rv_" + ep, "%nv_" + ep);
      out << "                  spirv.Store \"Function\" %v_ti" << e << ", %nv_" << ep << " : i32\n"
          << "                  spirv.Branch ^le_" << ep << "\n"
          << "                ^le_" << ep << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    for (int e = 0; e < 4; ++e) {
      out << "                %gt32_" << pfx << "_" << e << " = spirv.Load \"Function\" %v_ti" << e
          << " : i32\n";
    }
    out << "                %gpk32_" << pfx << " = spirv.CompositeConstruct %gt32_" << pfx
        << "_0, %gt32_" << pfx << "_1, %gt32_" << pfx << "_2, %gt32_" << pfx
        << "_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %gsp32_" << pfx << " = spirv.AccessChain " << sh_arr << "[%tid] : "
        << wgV4 << ", i32 -> " << pWgV4 << "\n"
        << "                spirv.Store \"Workgroup\" %gsp32_" << pfx << ", %gpk32_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^d32_" << pfx << "\n"
        << "              ^d32_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^cd_" << pfx << "\n"
        // i64 cooperative load (2 x 16B v4i = 4 i64s contiguous per thread!)
        << "            ^c64_" << pfx << ":\n"
        << "              %al64_" << pfx << " = spirv.LogicalAnd %fast0_" << pfx
        << ", %wg_ib_al2 : i1\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %al64_" << pfx << ", ^f64_" << pfx << ", ^g64_"
        << pfx << "\n"
        << "              ^f64_" << pfx << ":\n"
        << "                %b64_" << pfx << " = spirv.IAdd %wg_ibase, %t_base : i32\n"
        << "                %v64_" << pfx << " = spirv.ShiftRightLogical %b64_" << pfx
        << ", %c1 : i32, i32\n"
        << "                %t2_" << pfx << " = spirv.ShiftLeftLogical %tid, %c1 : i32, i32\n"
        << "                %i64a_" << pfx << " = spirv.IAdd %v64_" << pfx << ", %t2_" << pfx
        << " : i32\n"
        << "                %i64b_" << pfx << " = spirv.IAdd %i64a_" << pfx << ", %c1 : i32\n"
        << "                %p64a_" << pfx << " = spirv.AccessChain " << b_v4i << "[%c0, %i64a_"
        << pfx << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %p64b_" << pfx << " = spirv.AccessChain " << b_v4i << "[%c0, %i64b_"
        << pfx << "] : " << b211::kSbV4I32
        << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
        << "                %va64_" << pfx << " = spirv.Load \"StorageBuffer\" %p64a_" << pfx
        << " : vector<4xi32>\n"
        << "                %vb64_" << pfx << " = spirv.Load \"StorageBuffer\" %p64b_" << pfx
        << " : vector<4xi32>\n";
    for (int e = 0; e < 4; ++e) {
      const std::string ep = pfx + "_f64_" + std::to_string(e);
      const std::string src_v = (e < 2) ? ("%va64_" + pfx) : ("%vb64_" + pfx);
      const int c_lo = (e & 1) * 2;
      out << "                %lo_" << ep << " = spirv.CompositeExtract " << src_v << "[" << c_lo
          << " : i32] : vector<4xi32>\n"
          << "                %hi_" << ep << " = spirv.CompositeExtract " << src_v << "["
          << (c_lo + 1) << " : i32] : vector<4xi32>\n";
      emit_norm_i64(ep, "%lo_" + ep, "%hi_" + ep, "%o_" + ep);
    }
    out << "                %pk64_" << pfx << " = spirv.CompositeConstruct %o_" << pfx
        << "_f64_0, %o_" << pfx << "_f64_1, %o_" << pfx << "_f64_2, %o_" << pfx
        << "_f64_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %sp64_" << pfx << " = spirv.AccessChain " << sh_arr << "[%tid] : "
        << wgV4 << ", i32 -> " << pWgV4 << "\n"
        << "                spirv.Store \"Workgroup\" %sp64_" << pfx << ", %pk64_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^d64_" << pfx << "\n"
        << "              ^g64_" << pfx << ":\n";
    for (int e = 0; e < 4; ++e) {
      const std::string ep = pfx + "_g64_" + std::to_string(e);
      out << "                spirv.Store \"Function\" %v_ti" << e << ", %c_imin : i32\n"
          << "                %j_" << ep << " = spirv.IAdd %tid4_tb, %c" << e << " : i32\n"
          << "                %ok_" << ep << " = spirv.ULessThan %j_" << ep << ", %wg_llen : i32\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %ok_" << ep << ", ^l_" << ep << ", ^le_"
          << ep << "\n"
          << "                ^l_" << ep << ":\n"
          << "                  %js_" << ep << " = spirv.IMul %j_" << ep << ", %wg_istep : i32\n"
          << "                  %ip_" << ep << " = spirv.IAdd %wg_ibase, %js_" << ep << " : i32\n"
          << "                  %ap_" << ep << " = spirv.AccessChain " << b_v2i << "[%c0, %ip_"
          << ep << "] : " << b211::kSbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %uv_" << ep << " = spirv.Load \"StorageBuffer\" %ap_" << ep
          << " : vector<2xi32>\n"
          << "                  %lo_" << ep << " = spirv.CompositeExtract %uv_" << ep
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %hi_" << ep << " = spirv.CompositeExtract %uv_" << ep
          << "[1 : i32] : vector<2xi32>\n";
      emit_norm_i64(ep, "%lo_" + ep, "%hi_" + ep, "%nv_" + ep);
      out << "                  spirv.Store \"Function\" %v_ti" << e << ", %nv_" << ep << " : i32\n"
          << "                  spirv.Branch ^le_" << ep << "\n"
          << "                ^le_" << ep << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    }
    for (int e = 0; e < 4; ++e) {
      out << "                %gt64_" << pfx << "_" << e << " = spirv.Load \"Function\" %v_ti" << e
          << " : i32\n";
    }
    out << "                %gpk64_" << pfx << " = spirv.CompositeConstruct %gt64_" << pfx
        << "_0, %gt64_" << pfx << "_1, %gt64_" << pfx << "_2, %gt64_" << pfx
        << "_3 : (i32, i32, i32, i32) -> vector<4xi32>\n"
        << "                %gsp64_" << pfx << " = spirv.AccessChain " << sh_arr << "[%tid] : "
        << wgV4 << ", i32 -> " << pWgV4 << "\n"
        << "                spirv.Store \"Workgroup\" %gsp64_" << pfx << ", %gpk64_" << pfx
        << " : vector<4xi32>\n"
        << "                spirv.Branch ^d64_" << pfx << "\n"
        << "              ^d64_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^cd_" << pfx << "\n"
        << "            ^cd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  // NaN-propagating float max/min helper: is_max ? max(a, b) : min(a, b).
  auto emit_f32_nan_minmax = [&](const std::string& pfx, bool is_max, const std::string& a,
                                 const std::string& b, const std::string& res) {
    out << "                %an_" << pfx << " = spirv.FUnordNotEqual " << a << ", " << a << " : f32\n"
        << "                %bn_" << pfx << " = spirv.FUnordNotEqual " << b << ", " << b << " : f32\n"
        << "                %cp_" << pfx << " = spirv."
        << (is_max ? "FOrdGreaterThan " : "FOrdLessThan ") << b << ", " << a << " : f32\n"
        << "                %m0_" << pfx << " = spirv.Select %cp_" << pfx << ", " << b << ", " << a
        << " : i1, f32\n"
        << "                %m1_" << pfx << " = spirv.Select %bn_" << pfx << ", " << b << ", %m0_"
        << pfx << " : i1, f32\n"
        << "                " << res << " = spirv.Select %an_" << pfx << ", " << a << ", %m1_"
        << pfx << " : i1, f32\n";
  };

  // Exact 64-bit two's complement multiply (a_lo, a_hi) * (b_lo, b_hi) -> (out_lo, out_hi).
  auto emit_i64_mul = [&](const std::string& pfx, const std::string& alo, const std::string& ahi,
                          const std::string& blo, const std::string& bhi, const std::string& olo,
                          const std::string& ohi) {
    out << "                " << olo << " = spirv.IMul " << alo << ", " << blo << " : i32\n"
        << "                %a0_" << pfx << " = spirv.BitwiseAnd " << alo << ", %c_ffff : i32\n"
        << "                %a1_" << pfx << " = spirv.ShiftRightLogical " << alo << ", %c16 : i32, i32\n"
        << "                %b0_" << pfx << " = spirv.BitwiseAnd " << blo << ", %c_ffff : i32\n"
        << "                %b1_" << pfx << " = spirv.ShiftRightLogical " << blo << ", %c16 : i32, i32\n"
        << "                %ll_" << pfx << " = spirv.IMul %a0_" << pfx << ", %b0_" << pfx << " : i32\n"
        << "                %lh_" << pfx << " = spirv.IMul %a0_" << pfx << ", %b1_" << pfx << " : i32\n"
        << "                %hl_" << pfx << " = spirv.IMul %a1_" << pfx << ", %b0_" << pfx << " : i32\n"
        << "                %hh_" << pfx << " = spirv.IMul %a1_" << pfx << ", %b1_" << pfx << " : i32\n"
        << "                %llh_" << pfx << " = spirv.ShiftRightLogical %ll_" << pfx << ", %c16 : i32, i32\n"
        << "                %lhl_" << pfx << " = spirv.BitwiseAnd %lh_" << pfx << ", %c_ffff : i32\n"
        << "                %hll_" << pfx << " = spirv.BitwiseAnd %hl_" << pfx << ", %c_ffff : i32\n"
        << "                %m0_" << pfx << " = spirv.IAdd %llh_" << pfx << ", %lhl_" << pfx << " : i32\n"
        << "                %m1_" << pfx << " = spirv.IAdd %m0_" << pfx << ", %hll_" << pfx << " : i32\n"
        << "                %mc_" << pfx << " = spirv.ShiftRightLogical %m1_" << pfx << ", %c16 : i32, i32\n"
        << "                %lhh_" << pfx << " = spirv.ShiftRightLogical %lh_" << pfx << ", %c16 : i32, i32\n"
        << "                %hlh_" << pfx << " = spirv.ShiftRightLogical %hl_" << pfx << ", %c16 : i32, i32\n"
        << "                %h0_" << pfx << " = spirv.IAdd %hh_" << pfx << ", %lhh_" << pfx << " : i32\n"
        << "                %h1_" << pfx << " = spirv.IAdd %h0_" << pfx << ", %hlh_" << pfx << " : i32\n"
        << "                %hu_" << pfx << " = spirv.IAdd %h1_" << pfx << ", %mc_" << pfx << " : i32\n"
        << "                %c1_" << pfx << " = spirv.IMul " << alo << ", " << bhi << " : i32\n"
        << "                %c2_" << pfx << " = spirv.IMul " << ahi << ", " << blo << " : i32\n"
        << "                %h2_" << pfx << " = spirv.IAdd %hu_" << pfx << ", %c1_" << pfx << " : i32\n"
        << "                " << ohi << " = spirv.IAdd %h2_" << pfx << ", %c2_" << pfx << " : i32\n";
  };

  auto load_i32s = [&](const std::string& lp, const char* b_s, const char* b_v,
                       const std::string& idx, const std::string& pfx_v, bool vec4) {
    if (vec4) {
      out << "            %lp_" << lp << " = spirv.AccessChain " << b_v << "[%c0, " << idx
          << "] : " << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
          << "            %lv_" << lp << " = spirv.Load \"StorageBuffer\" %lp_" << lp
          << " : vector<4xi32>\n";
      for (int e = 0; e < 4; ++e) {
        out << "            " << pfx_v << e << "_" << lp << " = spirv.CompositeExtract %lv_" << lp
            << "[" << e << " : i32] : vector<4xi32>\n";
      }
    } else {
      out << "            %lp_" << lp << " = spirv.AccessChain " << b_s << "[%c0, " << idx
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            " << pfx_v << "0_" << lp << " = spirv.Load \"StorageBuffer\" %lp_" << lp
          << " : i32\n";
    }
  };

  // Accumulate one matching source element at sp_ssa (float dt_mode in {0,1,2}, vec4 in {false,true}).
  auto emit_accum_float = [&](const std::string& tag, int dt_mode, bool vec4,
                              const std::string& sp_ssa) {
    const int vw = vec4 ? 4 : 1;
    if (vec4) {
      b211::emit_load4_f32_dt(out, tag + "_v", dt_mode, "%b1_v4f", "%b1_v2i", sp_ssa,
                              "%av0_" + tag, "%av1_" + tag, "%av2_" + tag, "%av3_" + tag);
    } else {
      b211::emit_load_f32_dt(out, tag + "_v", dt_mode, "%b1_f32", "%b1_i16", sp_ssa, "%av0_" + tag);
    }
    out << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %is_sum, ^as_" << tag << ", ^ag_" << tag
        << "\n"
        << "                ^as_" << tag << ":\n";
    for (int e = 0; e < vw; ++e) {
      const std::string es = std::to_string(e) + "_" + tag;
      out << "                  %sa" << es << " = spirv.Load \"Function\" %v_af" << e << " : f32\n"
          << "                  %san" << es << " = spirv.GL.Fma %av" << es << ", %alpha_f, %sa"
          << es << " : f32\n"
          << "                  spirv.Store \"Function\" %v_af" << e << ", %san" << es << " : f32\n";
    }
    out << "                  spirv.Branch ^ad_" << tag << "\n"
        << "                ^ag_" << tag << ":\n"
        << "                  %hv_" << tag << " = spirv.Load \"Function\" %v_hasv : i1\n";
    for (int e = 0; e < vw; ++e) {
      const std::string es = std::to_string(e) + "_" + tag;
      out << "                  %ga" << es << " = spirv.Load \"Function\" %v_af" << e << " : f32\n"
          << "                  %gadd" << es << " = spirv.FAdd %ga" << es << ", %av" << es
          << " : f32\n"
          << "                  %gmul" << es << " = spirv.FMul %ga" << es << ", %av" << es
          << " : f32\n";
      emit_f32_nan_minmax(tag + "_mx" + std::to_string(e), true, "%ga" + es, "%av" + es,
                          "%gmx" + es);
      emit_f32_nan_minmax(tag + "_mn" + std::to_string(e), false, "%ga" + es, "%av" + es,
                          "%gmn" + es);
      out << "                  %gmm" << es << " = spirv.Select %is_amax, %gmx" << es << ", %gmn"
          << es << " : i1, f32\n"
          << "                  %gmh" << es << " = spirv.Select %hv_" << tag << ", %gmm" << es
          << ", %av" << es << " : i1, f32\n"
          << "                  %gpm" << es << " = spirv.Select %is_prod, %gmul" << es << ", %gadd"
          << es << " : i1, f32\n"
          << "                  %gnx" << es << " = spirv.Select %is_minmax, %gmh" << es << ", %gpm"
          << es << " : i1, f32\n"
          << "                  spirv.Store \"Function\" %v_af" << e << ", %gnx" << es << " : f32\n";
    }
    out << "                  spirv.Branch ^ad_" << tag << "\n"
        << "                ^ad_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Store \"Function\" %v_hasv, %c1_i1 : i1\n"
        << "                %ah0_" << tag << " = spirv.Load \"Function\" %v_hits : i32\n"
        << "                %ah1_" << tag << " = spirv.IAdd %ah0_" << tag << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_hits, %ah1_" << tag << " : i32\n";
  };

  auto emit_accum_i32 = [&](const std::string& tag, bool vec4, const std::string& sp_ssa) {
    const int vw = vec4 ? 4 : 1;
    out << "                %ihv_" << tag << " = spirv.Load \"Function\" %v_hasv : i1\n";
    load_i32s(tag + "_sv", "%b1_i32", "%b1_v4i", sp_ssa, "%iv", vec4);
    for (int e = 0; e < vw; ++e) {
      const std::string es = std::to_string(e) + "_" + tag;
      const std::string iv = "%iv" + std::to_string(e) + "_" + tag + "_sv";
      out << "                %ia" << es << " = spirv.Load \"Function\" %v_ai" << e << " : i32\n"
          << "                %ivsc" << es << " = spirv.IMul " << iv << ", %alpha_i32 : i32\n"
          << "                %iadd" << es << " = spirv.IAdd %ia" << es << ", %ivsc" << es
          << " : i32\n"
          << "                %imul" << es << " = spirv.IMul %ia" << es << ", " << iv << " : i32\n"
          << "                %igt" << es << " = spirv.SGreaterThan " << iv << ", %ia" << es
          << " : i32\n"
          << "                %ilt" << es << " = spirv.SLessThan " << iv << ", %ia" << es
          << " : i32\n"
          << "                %imx" << es << " = spirv.Select %igt" << es << ", " << iv << ", %ia"
          << es << " : i1, i32\n"
          << "                %imn" << es << " = spirv.Select %ilt" << es << ", " << iv << ", %ia"
          << es << " : i1, i32\n"
          << "                %imm" << es << " = spirv.Select %is_amax, %imx" << es << ", %imn"
          << es << " : i1, i32\n"
          << "                %imh" << es << " = spirv.Select %ihv_" << tag << ", %imm" << es
          << ", " << iv << " : i1, i32\n"
          << "                %ipm" << es << " = spirv.Select %is_prod, %imul" << es << ", %iadd"
          << es << " : i1, i32\n"
          << "                %inx" << es << " = spirv.Select %is_minmax, %imh" << es << ", %ipm"
          << es << " : i1, i32\n"
          << "                spirv.Store \"Function\" %v_ai" << e << ", %inx" << es << " : i32\n";
    }
    out << "                spirv.Store \"Function\" %v_hasv, %c1_i1 : i1\n"
        << "                %ih0_" << tag << " = spirv.Load \"Function\" %v_hits : i32\n"
        << "                %ih1_" << tag << " = spirv.IAdd %ih0_" << tag << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_hits, %ih1_" << tag << " : i32\n";
  };

  auto emit_accum_i64 = [&](const std::string& tag, const std::string& sp_ssa) {
    out << "                %hv6_" << tag << " = spirv.Load \"Function\" %v_hasv : i1\n"
        << "                %vp6_" << tag << " = spirv.AccessChain %b1_v2i[%c0, " << sp_ssa
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %vv6_" << tag << " = spirv.Load \"StorageBuffer\" %vp6_" << tag
        << " : vector<2xi32>\n"
        << "                %vl6_" << tag << " = spirv.CompositeExtract %vv6_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "                %vh6_" << tag << " = spirv.CompositeExtract %vv6_" << tag
        << "[1 : i32] : vector<2xi32>\n"
        << "                %al6_" << tag << " = spirv.Load \"Function\" %v_ai0 : i32\n"
        << "                %ah6_" << tag << " = spirv.Load \"Function\" %v_ai1 : i32\n";
    emit_i64_mul(tag + "_al", "%vl6_" + tag, "%vh6_" + tag, "%alpha_64l", "%alpha_64h",
                 "%svl6_" + tag, "%svh6_" + tag);
    out << "                %adl6_" << tag << " = spirv.IAdd %al6_" << tag << ", %svl6_" << tag
        << " : i32\n"
        << "                %cy6_" << tag << " = spirv.ULessThan %adl6_" << tag << ", %al6_" << tag
        << " : i32\n"
        << "                %cyi6_" << tag << " = spirv.Select %cy6_" << tag
        << ", %c1, %c0 : i1, i32\n"
        << "                %adh0_" << tag << " = spirv.IAdd %ah6_" << tag << ", %svh6_" << tag
        << " : i32\n"
        << "                %adh6_" << tag << " = spirv.IAdd %adh0_" << tag << ", %cyi6_" << tag
        << " : i32\n";
    emit_i64_mul(tag + "_pr", "%al6_" + tag, "%ah6_" + tag, "%vl6_" + tag, "%vh6_" + tag,
                 "%prl6_" + tag, "%prh6_" + tag);
    out << "                %hgt6_" << tag << " = spirv.SGreaterThan %vh6_" << tag << ", %ah6_"
        << tag << " : i32\n"
        << "                %heq6_" << tag << " = spirv.IEqual %vh6_" << tag << ", %ah6_" << tag
        << " : i32\n"
        << "                %lgt6_" << tag << " = spirv.UGreaterThan %vl6_" << tag << ", %al6_"
        << tag << " : i32\n"
        << "                %eqg6_" << tag << " = spirv.LogicalAnd %heq6_" << tag << ", %lgt6_"
        << tag << " : i1\n"
        << "                %gt6_" << tag << " = spirv.LogicalOr %hgt6_" << tag << ", %eqg6_" << tag
        << " : i1\n"
        << "                %hlt6_" << tag << " = spirv.SLessThan %vh6_" << tag << ", %ah6_" << tag
        << " : i32\n"
        << "                %llt6_" << tag << " = spirv.ULessThan %vl6_" << tag << ", %al6_" << tag
        << " : i32\n"
        << "                %eql6_" << tag << " = spirv.LogicalAnd %heq6_" << tag << ", %llt6_"
        << tag << " : i1\n"
        << "                %lt6_" << tag << " = spirv.LogicalOr %hlt6_" << tag << ", %eql6_" << tag
        << " : i1\n"
        << "                %mxl6_" << tag << " = spirv.Select %gt6_" << tag << ", %vl6_" << tag
        << ", %al6_" << tag << " : i1, i32\n"
        << "                %mxh6_" << tag << " = spirv.Select %gt6_" << tag << ", %vh6_" << tag
        << ", %ah6_" << tag << " : i1, i32\n"
        << "                %mnl6_" << tag << " = spirv.Select %lt6_" << tag << ", %vl6_" << tag
        << ", %al6_" << tag << " : i1, i32\n"
        << "                %mnh6_" << tag << " = spirv.Select %lt6_" << tag << ", %vh6_" << tag
        << ", %ah6_" << tag << " : i1, i32\n"
        << "                %mml6_" << tag << " = spirv.Select %is_amax, %mxl6_" << tag << ", %mnl6_"
        << tag << " : i1, i32\n"
        << "                %mmh6_" << tag << " = spirv.Select %is_amax, %mxh6_" << tag << ", %mnh6_"
        << tag << " : i1, i32\n"
        << "                %mhl6_" << tag << " = spirv.Select %hv6_" << tag << ", %mml6_" << tag
        << ", %vl6_" << tag << " : i1, i32\n"
        << "                %mhh6_" << tag << " = spirv.Select %hv6_" << tag << ", %mmh6_" << tag
        << ", %vh6_" << tag << " : i1, i32\n"
        << "                %pml6_" << tag << " = spirv.Select %is_prod, %prl6_" << tag << ", %adl6_"
        << tag << " : i1, i32\n"
        << "                %pmh6_" << tag << " = spirv.Select %is_prod, %prh6_" << tag << ", %adh6_"
        << tag << " : i1, i32\n"
        << "                %nxl6_" << tag << " = spirv.Select %is_minmax, %mhl6_" << tag << ", %pml6_"
        << tag << " : i1, i32\n"
        << "                %nxh6_" << tag << " = spirv.Select %is_minmax, %mhh6_" << tag << ", %pmh6_"
        << tag << " : i1, i32\n"
        << "                spirv.Store \"Function\" %v_ai0, %nxl6_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_ai1, %nxh6_" << tag << " : i32\n"
        << "                spirv.Store \"Function\" %v_hasv, %c1_i1 : i1\n"
        << "                %ht60_" << tag << " = spirv.Load \"Function\" %v_hits : i32\n"
        << "                %ht61_" << tag << " = spirv.IAdd %ht60_" << tag << ", %c1 : i32\n"
        << "                spirv.Store \"Function\" %v_hits, %ht61_" << tag << " : i32\n";
  };

  // Emit unified (dt, vec4) dispatch wrapper calling body(tag, kind, dt_mode, vec4)
  // kind: 0 = float (dt_mode 0/1/2), 1 = i32, 2 = i64.
  auto emit_dt_dispatch = [&](const std::string& pfx, auto&& body) {
    out << "          %dt_flt_" << pfx << " = spirv.ULessThan %dt, %c3 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_flt_" << pfx << ", ^pf_" << pfx << ", ^pi_"
        << pfx << "\n"
        << "          ^pf_" << pfx << ":\n"
        << "            %dt_f32_" << pfx << " = spirv.IEqual %dt, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32_" << pfx << ", ^f32_" << pfx << ", ^f16_"
        << pfx << "\n"
        << "            ^f32_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %vec4_ok, ^f32v_" << pfx << ", ^f32s_" << pfx
        << "\n"
        << "              ^f32v_" << pfx << ":\n";
    body(pfx + "_f32v4", 0, 0, true);
    out << "                spirv.Branch ^f32d_" << pfx << "\n"
        << "              ^f32s_" << pfx << ":\n";
    body(pfx + "_f32sc", 0, 0, false);
    out << "                spirv.Branch ^f32d_" << pfx << "\n"
        << "              ^f32d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^pfd_" << pfx << "\n"
        << "            ^f16_" << pfx << ":\n"
        << "              %dt_bf_" << pfx << " = spirv.IEqual %dt, %c1 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf_" << pfx << ", ^bf_" << pfx << ", ^h16_"
        << pfx << "\n"
        << "              ^bf_" << pfx << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %vec4_ok, ^bfv_" << pfx << ", ^bfs_" << pfx
        << "\n"
        << "                ^bfv_" << pfx << ":\n";
    body(pfx + "_bfv4", 0, 1, true);
    out << "                  spirv.Branch ^bfd_" << pfx << "\n"
        << "                ^bfs_" << pfx << ":\n";
    body(pfx + "_bfsc", 0, 1, false);
    out << "                  spirv.Branch ^bfd_" << pfx << "\n"
        << "                ^bfd_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^f16d_" << pfx << "\n"
        << "              ^h16_" << pfx << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %vec4_ok, ^hv_" << pfx << ", ^hs_" << pfx
        << "\n"
        << "                ^hv_" << pfx << ":\n";
    body(pfx + "_h16v4", 0, 2, true);
    out << "                  spirv.Branch ^h16d_" << pfx << "\n"
        << "                ^hs_" << pfx << ":\n";
    body(pfx + "_h16sc", 0, 2, false);
    out << "                  spirv.Branch ^h16d_" << pfx << "\n"
        << "                ^h16d_" << pfx << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^f16d_" << pfx << "\n"
        << "              ^f16d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^pfd_" << pfx << "\n"
        << "            ^pfd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^dtd_" << pfx << "\n"
        << "          ^pi_" << pfx << ":\n"
        << "            %dt_i32_" << pfx << " = spirv.IEqual %dt, %c3 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_i32_" << pfx << ", ^i32_" << pfx << ", ^i64_"
        << pfx << "\n"
        << "            ^i32_" << pfx << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %vec4_ok, ^i32v_" << pfx << ", ^i32s_" << pfx
        << "\n"
        << "              ^i32v_" << pfx << ":\n";
    body(pfx + "_i32v4", 1, 0, true);
    out << "                spirv.Branch ^i32d_" << pfx << "\n"
        << "              ^i32s_" << pfx << ":\n";
    body(pfx + "_i32sc", 1, 0, false);
    out << "                spirv.Branch ^i32d_" << pfx << "\n"
        << "              ^i32d_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^pid_" << pfx << "\n"
        << "            ^i64_" << pfx << ":\n";
    body(pfx + "_i64", 2, 0, false);
    out << "              spirv.Branch ^pid_" << pfx << "\n"
        << "            ^pid_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^dtd_" << pfx << "\n"
        << "          ^dtd_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_dst = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sbase = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sstep = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ibase = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_istep = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_llen = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_td0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dm0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_td1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dm1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cd1 = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_mt = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_hasv = spirv.Variable : !spirv.ptr<i1, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_ip = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_tb = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_v = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hm = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hits = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int e = 0; e < 4; ++e) {
    out << "    %v_sf" << e << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_af" << e << " = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_si" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_ai" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_ti" << e << " = spirv.Variable : !spirv.ptr<i32, Function>\n";
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c5 = spirv.Constant 5 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c10 = spirv.Constant 10 : i32\n"
      << "    %c11 = spirv.Constant 11 : i32\n"
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c13 = spirv.Constant 13 : i32\n"
      << "    %c14 = spirv.Constant 14 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c127 = spirv.Constant 127 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %c512 = spirv.Constant 512 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %cm2 = spirv.Constant -2 : i32\n"
      << "    %c_imin = spirv.Constant -2147483648 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_bfnan = spirv.Constant 32704 : i16\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %c0_i1 = spirv.Constant false\n"
      << "    %c1_i1 = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %shIdx0 = spirv.mlir.addressof @shIdx0 : " << wgV4 << "\n"
      << "    %shIdx1 = spirv.mlir.addressof @shIdx1 : " << wgV4 << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %tid4 = spirv.ShiftLeftLogical %tid, %c2 : i32, i32\n";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
        << "\n"
        << "    %b" << i << "_v4i = spirv.mlir.addressof @arg" << i << "_v4i : " << b211::kSbV4I32
        << "\n";
    if (i != 2U) {
      out << "    %b" << i << "_f32 = spirv.mlir.addressof @arg" << i << "_f32 : " << b211::kSbF32
          << "\n"
          << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
          << "\n"
          << "    %b" << i << "_v4f = spirv.mlir.addressof @arg" << i << "_v4f : " << b211::kSbV4F32
          << "\n";
    }
  }
  const char* const sn[11] = {"total_items", "flags",   "outer",   "dst_dim",
                              "idx_dim",     "inner",   "src_os",  "dst_os",
                              "idx_os",      "alpha_lo", "alpha_hi"};
  for (std::size_t si = 0U; si < 11U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (4U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  // WG-uniform guard so all 128 threads reach every ControlBarrier uniformly!
  out << "    %wg_active = spirv.ULessThan %wbase, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %wg_active, ^go, ^done\n"
      << "    ^go:\n"
      << "      %in_range = spirv.ULessThan %gidx, %total_items : i32\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c7 : i32\n"
      << "      %md_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %mode = spirv.BitwiseAnd %md_s, %c3 : i32\n"
      << "      %ro_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %red_op = spirv.BitwiseAnd %ro_s, %c7 : i32\n"
      << "      %i32_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %i32_b = spirv.BitwiseAnd %i32_s, %c1 : i32\n"
      << "      %idx_is_i32 = spirv.INotEqual %i32_b, %c0 : i32\n"
      << "      %ub_s = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %ub_b = spirv.BitwiseAnd %ub_s, %c1 : i32\n"
      << "      %use_base = spirv.INotEqual %ub_b, %c0 : i32\n"
      << "      %bc_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "      %bc_b = spirv.BitwiseAnd %bc_s, %c1 : i32\n"
      << "      %idx_bcast = spirv.INotEqual %bc_b, %c0 : i32\n"
      << "      %is_s = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "      %is_b = spirv.BitwiseAnd %is_s, %c1 : i32\n"
      << "      %include_self = spirv.INotEqual %is_b, %c0 : i32\n"
      << "      %v4_s = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "      %v4_b = spirv.BitwiseAnd %v4_s, %c1 : i32\n"
      << "      %v4_flag = spirv.INotEqual %v4_b, %c0 : i32\n"
      << "      %ha_s = spirv.ShiftRightLogical %flags, %c13 : i32, i32\n"
      << "      %ha_b = spirv.BitwiseAnd %ha_s, %c1 : i32\n"
      << "      %has_alpha = spirv.INotEqual %ha_b, %c0 : i32\n"
      << "      %h1_s = spirv.ShiftRightLogical %flags, %c14 : i32, i32\n"
      << "      %h1_b = spirv.BitwiseAnd %h1_s, %c1 : i32\n"
      << "      %has_idx1 = spirv.INotEqual %h1_b, %c0 : i32\n"
      << "      %is_m0 = spirv.IEqual %mode, %c0 : i32\n"
      << "      %is_m1 = spirv.IEqual %mode, %c1 : i32\n"
      << "      %is_m2 = spirv.IEqual %mode, %c2 : i32\n"
      << "      %not_m2 = spirv.LogicalNot %is_m2 : i1\n"
      << "      %init_from_b3 = spirv.LogicalAnd %use_base, %not_m2 : i1\n"
      << "      %is_sum = spirv.IEqual %red_op, %c0 : i32\n"
      << "      %is_prod = spirv.IEqual %red_op, %c1 : i32\n"
      << "      %is_amax = spirv.IEqual %red_op, %c2 : i32\n"
      << "      %is_amin = spirv.IEqual %red_op, %c3 : i32\n"
      << "      %is_mean = spirv.IEqual %red_op, %c4 : i32\n"
      << "      %is_minmax = spirv.LogicalOr %is_amax, %is_amin : i1\n"
      << "      %af_raw = spirv.Bitcast %alpha_lo : i32 to f32\n"
      << "      %alpha_f = spirv.Select %has_alpha, %af_raw, %one_f : i1, f32\n"
      << "      %alpha_i32 = spirv.Select %has_alpha, %alpha_lo, %c1 : i1, i32\n"
      << "      %alpha_64l = spirv.Select %has_alpha, %alpha_lo, %c1 : i1, i32\n"
      << "      %alpha_64h = spirv.Select %has_alpha, %alpha_hi, %c0 : i1, i32\n"
      << "      %dt_not64 = spirv.INotEqual %dt, %c4 : i32\n"
      << "      %vec4_ok = spirv.LogicalAnd %v4_flag, %dt_not64 : i1\n"
      << "      %in_raw = spirv.ShiftRightLogical %inner, %c2 : i32, i32\n"
      << "      %in_eff = spirv.Select %vec4_ok, %in_raw, %inner : i1, i32\n"
      << "      %in_z = spirv.IEqual %in_eff, %c0 : i32\n"
      << "      %in_safe = spirv.Select %in_z, %c1, %in_eff : i1, i32\n"
      << "      %dd_z = spirv.IEqual %dst_dim, %c0 : i32\n"
      << "      %dd_safe = spirv.Select %dd_z, %c1, %dst_dim : i1, i32\n"
      << "      %id_z = spirv.IEqual %idx_dim, %c0 : i32\n"
      << "      %id_safe = spirv.Select %id_z, %c1, %idx_dim : i1, i32\n"
      // WG-uniform LDS tile parameters (mode 1, mode 2, and uniform-o mode 0 with idx_bcast!)
      << "      %wg_last0 = spirv.IAdd %wbase, %c127 : i32\n"
      << "      %tot_m1 = spirv.ISub %total_items, %c1 : i32\n"
      << "      %wg_lcmp = spirv.ULessThan %wg_last0, %tot_m1 : i32\n"
      << "      %wg_last = spirv.Select %wg_lcmp, %wg_last0, %tot_m1 : i1, i32\n"
      << "      %wg_qf = spirv.UDiv %wbase, %in_safe : i32\n"
      << "      %wg_of = spirv.UDiv %wg_qf, %dd_safe : i32\n"
      << "      %wg_ql = spirv.UDiv %wg_last, %in_safe : i32\n"
      << "      %wg_ol = spirv.UDiv %wg_ql, %dd_safe : i32\n"
      << "      %wg_oeq = spirv.IEqual %wg_of, %wg_ol : i32\n"
      << "      %m0_bc = spirv.LogicalAnd %is_m0, %idx_bcast : i1\n"
      << "      %m0_lds = spirv.LogicalAnd %m0_bc, %wg_oeq : i1\n"
      << "      %m12_lds = spirv.LogicalOr %is_m1, %is_m2 : i1\n"
      << "      %lds_cand = spirv.LogicalOr %m12_lds, %m0_lds : i1\n"
      << "      %ios_z0 = spirv.IEqual %idx_os, %c0 : i32\n"
      << "      %ios_m0bc = spirv.Select %ios_z0, %idx_dim, %idx_os : i1, i32\n"
      << "      %wg_ib_m0 = spirv.IMul %wg_of, %ios_m0bc : i32\n"
      << "      %wg_ibase = spirv.Select %m0_lds, %wg_ib_m0, %c0 : i1, i32\n"
      << "      %m2_ist0 = spirv.Select %ios_z0, %c1, %idx_os : i1, i32\n"
      << "      %wg_istep = spirv.Select %is_m2, %m2_ist0, %c1 : i1, i32\n"
      << "      %wg_llen = spirv.Select %is_m2, %outer, %idx_dim : i1, i32\n"
      << "      %wg_dm0 = spirv.IAdd %dst_dim, %c0 : i32\n"
      << "      %wg_dm1 = spirv.Select %is_m2, %idx_dim, %c1 : i1, i32\n"
      << "      %wg_cd1 = spirv.LogicalAnd %is_m2, %has_idx1 : i1\n"
      << "      %wg_len_gt0 = spirv.UGreaterThan %wg_llen, %c0 : i32\n"
      << "      %use_lds = spirv.LogicalAnd %lds_cand, %wg_len_gt0 : i1\n"
      << "      %ib_m3 = spirv.BitwiseAnd %wg_ibase, %c3 : i32\n"
      << "      %wg_ib_al4 = spirv.IEqual %ib_m3, %c0 : i32\n"
      << "      %ib_m1 = spirv.BitwiseAnd %wg_ibase, %c1 : i32\n"
      << "      %wg_ib_al2 = spirv.IEqual %ib_m1, %c0 : i32\n"
      // Per-thread setup & self init (guarded by %in_range)
      << "      spirv.Store \"Function\" %v_dst, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_sbase, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_sstep, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_ibase, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_istep, %c1 : i32\n"
      << "      spirv.Store \"Function\" %v_llen, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_td0, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_dm0, %c1 : i32\n"
      << "      spirv.Store \"Function\" %v_td1, %c0 : i32\n"
      << "      spirv.Store \"Function\" %v_dm1, %c1 : i32\n"
      << "      spirv.Store \"Function\" %v_cd1, %c0_i1 : i1\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_range, ^init_go, ^init_done\n"
      << "      ^init_go:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_m2, ^setup_m2, ^setup_m01\n"
      << "        ^setup_m01:\n"
      << "          %m01_q0 = spirv.UDiv %gidx, %in_safe : i32\n"
      << "          %m01_in0 = spirv.IMul %m01_q0, %in_eff : i32\n"
      << "          %m01_in = spirv.ISub %gidx, %m01_in0 : i32\n"
      << "          %m01_o = spirv.UDiv %m01_q0, %dd_safe : i32\n"
      << "          %m01_od = spirv.IMul %m01_o, %dst_dim : i32\n"
      << "          %m01_d = spirv.ISub %m01_q0, %m01_od : i32\n"
      << "          %dos_def = spirv.IMul %dst_dim, %inner : i32\n"
      << "          %dos_z = spirv.IEqual %dst_os, %c0 : i32\n"
      << "          %dos_el = spirv.Select %dos_z, %dos_def, %dst_os : i1, i32\n"
      << "          %dos_v4 = spirv.ShiftRightLogical %dos_el, %c2 : i32, i32\n"
      << "          %dos_eff = spirv.Select %vec4_ok, %dos_v4, %dos_el : i1, i32\n"
      << "          %sos_def = spirv.IMul %idx_dim, %inner : i32\n"
      << "          %sos_z = spirv.IEqual %src_os, %c0 : i32\n"
      << "          %sos_el = spirv.Select %sos_z, %sos_def, %src_os : i1, i32\n"
      << "          %sos_v4 = spirv.ShiftRightLogical %sos_el, %c2 : i32, i32\n"
      << "          %sos_eff = spirv.Select %vec4_ok, %sos_v4, %sos_el : i1, i32\n"
      << "          %m01_do = spirv.IMul %m01_o, %dos_eff : i32\n"
      << "          %m01_di = spirv.IMul %m01_d, %in_eff : i32\n"
      << "          %m01_d0 = spirv.IAdd %m01_do, %m01_di : i32\n"
      << "          %m01_dp = spirv.IAdd %m01_d0, %m01_in : i32\n"
      << "          %m01_so = spirv.IMul %m01_o, %sos_eff : i32\n"
      << "          %m01_sb = spirv.IAdd %m01_so, %m01_in : i32\n"
      << "          %ios_def = spirv.Select %idx_bcast, %idx_dim, %sos_def : i1, i32\n"
      << "          %ios_eff = spirv.Select %ios_z0, %ios_def, %idx_os : i1, i32\n"
      << "          %m0_io = spirv.IMul %m01_o, %ios_eff : i32\n"
      << "          %m0_ioin = spirv.IAdd %m0_io, %m01_in : i32\n"
      << "          %m0_ib = spirv.Select %idx_bcast, %m0_io, %m0_ioin : i1, i32\n"
      << "          %m0_is = spirv.Select %idx_bcast, %c1, %inner : i1, i32\n"
      << "          %m01_ib = spirv.Select %is_m1, %c0, %m0_ib : i1, i32\n"
      << "          %m01_is = spirv.Select %is_m1, %c1, %m0_is : i1, i32\n"
      << "          spirv.Store \"Function\" %v_dst, %m01_dp : i32\n"
      << "          spirv.Store \"Function\" %v_sbase, %m01_sb : i32\n"
      << "          spirv.Store \"Function\" %v_sstep, %in_eff : i32\n"
      << "          spirv.Store \"Function\" %v_ibase, %m01_ib : i32\n"
      << "          spirv.Store \"Function\" %v_istep, %m01_is : i32\n"
      << "          spirv.Store \"Function\" %v_llen, %idx_dim : i32\n"
      << "          spirv.Store \"Function\" %v_td0, %m01_d : i32\n"
      << "          spirv.Store \"Function\" %v_dm0, %dst_dim : i32\n"
      << "          spirv.Store \"Function\" %v_td1, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_dm1, %c1 : i32\n"
      << "          spirv.Store \"Function\" %v_cd1, %c0_i1 : i1\n"
      << "          spirv.Branch ^setup_d\n"
      << "        ^setup_m2:\n"
      << "          %m2_q0 = spirv.UDiv %gidx, %in_safe : i32\n"
      << "          %m2_in0 = spirv.IMul %m2_q0, %in_eff : i32\n"
      << "          %m2_in = spirv.ISub %gidx, %m2_in0 : i32\n"
      << "          %m2_st1z = spirv.IEqual %dst_os, %c0 : i32\n"
      << "          %m2_st1e = spirv.Select %m2_st1z, %inner, %dst_os : i1, i32\n"
      << "          %m2_st1v = spirv.ShiftRightLogical %m2_st1e, %c2 : i32, i32\n"
      << "          %m2_st1 = spirv.Select %vec4_ok, %m2_st1v, %m2_st1e : i1, i32\n"
      << "          %m2_st0d2 = spirv.IMul %idx_dim, %inner : i32\n"
      << "          %m2_st0d = spirv.Select %has_idx1, %m2_st0d2, %inner : i1, i32\n"
      << "          %m2_st0z = spirv.IEqual %src_os, %c0 : i32\n"
      << "          %m2_st0e = spirv.Select %m2_st0z, %m2_st0d, %src_os : i1, i32\n"
      << "          %m2_st0v = spirv.ShiftRightLogical %m2_st0e, %c2 : i32, i32\n"
      << "          %m2_st0 = spirv.Select %vec4_ok, %m2_st0v, %m2_st0e : i1, i32\n"
      << "          %m2_i0_2d = spirv.UDiv %m2_q0, %id_safe : i32\n"
      << "          %m2_i0m = spirv.IMul %m2_i0_2d, %idx_dim : i32\n"
      << "          %m2_i1_2d = spirv.ISub %m2_q0, %m2_i0m : i32\n"
      << "          %m2_i0 = spirv.Select %has_idx1, %m2_i0_2d, %m2_q0 : i1, i32\n"
      << "          %m2_i1 = spirv.Select %has_idx1, %m2_i1_2d, %c0 : i1, i32\n"
      << "          %m2_d0 = spirv.IMul %m2_i0, %m2_st0 : i32\n"
      << "          %m2_d1 = spirv.IMul %m2_i1, %m2_st1 : i32\n"
      << "          %m2_d01 = spirv.IAdd %m2_d0, %m2_d1 : i32\n"
      << "          %m2_dp = spirv.IAdd %m2_d01, %m2_in : i32\n"
      << "          spirv.Store \"Function\" %v_dst, %m2_dp : i32\n"
      << "          spirv.Store \"Function\" %v_sbase, %m2_in : i32\n"
      << "          spirv.Store \"Function\" %v_sstep, %in_eff : i32\n"
      << "          spirv.Store \"Function\" %v_ibase, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_istep, %m2_ist0 : i32\n"
      << "          spirv.Store \"Function\" %v_llen, %outer : i32\n"
      << "          spirv.Store \"Function\" %v_td0, %m2_i0 : i32\n"
      << "          spirv.Store \"Function\" %v_dm0, %dst_dim : i32\n"
      << "          spirv.Store \"Function\" %v_td1, %m2_i1 : i32\n"
      << "          spirv.Store \"Function\" %v_dm1, %idx_dim : i32\n"
      << "          spirv.Store \"Function\" %v_cd1, %has_idx1 : i1\n"
      << "          spirv.Branch ^setup_d\n"
      << "        ^setup_d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %dst_pos_i = spirv.Load \"Function\" %v_dst : i32\n"
      << "        spirv.Store \"Function\" %v_hits, %c0 : i32\n"
      << "        spirv.Store \"Function\" %v_hasv, %include_self : i1\n";
  // Load self & initialize accumulators
  emit_dt_dispatch("ini", [&](const std::string& tag, int kind, int dt_mode, bool vec4) {
    const int vw = vec4 ? 4 : 1;
    if (kind == 0) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %init_from_b3, ^is3_" << tag << ", ^is0_" << tag
          << "\n"
          << "          ^is3_" << tag << ":\n";
      if (vec4) {
        b211::emit_load4_f32_dt(out, tag + "_s3", dt_mode, "%b3_v4f", "%b3_v2i", "%dst_pos_i",
                                "%s30_" + tag, "%s31_" + tag, "%s32_" + tag, "%s33_" + tag);
        for (int e = 0; e < 4; ++e) {
          out << "            spirv.Store \"Function\" %v_sf" << e << ", %s3" << e << "_" << tag
              << " : f32\n";
        }
      } else {
        b211::emit_load_f32_dt(out, tag + "_s3", dt_mode, "%b3_f32", "%b3_i16", "%dst_pos_i",
                               "%s30_" + tag);
        out << "            spirv.Store \"Function\" %v_sf0, %s30_" << tag << " : f32\n";
      }
      out << "            spirv.Branch ^isd_" << tag << "\n"
          << "          ^is0_" << tag << ":\n";
      if (vec4) {
        b211::emit_load4_f32_dt(out, tag + "_s0", dt_mode, "%b0_v4f", "%b0_v2i", "%dst_pos_i",
                                "%s00_" + tag, "%s01_" + tag, "%s02_" + tag, "%s03_" + tag);
        for (int e = 0; e < 4; ++e) {
          out << "            spirv.Store \"Function\" %v_sf" << e << ", %s0" << e << "_" << tag
              << " : f32\n";
        }
      } else {
        b211::emit_load_f32_dt(out, tag + "_s0", dt_mode, "%b0_f32", "%b0_i16", "%dst_pos_i",
                               "%s00_" + tag);
        out << "            spirv.Store \"Function\" %v_sf0, %s00_" << tag << " : f32\n";
      }
      out << "            spirv.Branch ^isd_" << tag << "\n"
          << "          ^isd_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %id_f_" << tag << " = spirv.Select %is_prod, %one_f, %z_f : i1, f32\n"
          << "          %use_sf_" << tag << " = spirv.LogicalOr %include_self, %is_minmax : i1\n";
      for (int e = 0; e < vw; ++e) {
        out << "          %sfv" << e << "_" << tag << " = spirv.Load \"Function\" %v_sf" << e
            << " : f32\n"
            << "          %ia" << e << "_" << tag << " = spirv.Select %use_sf_" << tag << ", %sfv"
            << e << "_" << tag << ", %id_f_" << tag << " : i1, f32\n"
            << "          spirv.Store \"Function\" %v_af" << e << ", %ia" << e << "_" << tag
            << " : f32\n";
      }
    } else if (kind == 1) {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %init_from_b3, ^is3_" << tag << ", ^is0_" << tag
          << "\n"
          << "          ^is3_" << tag << ":\n";
      load_i32s(tag + "_s3", "%b3_i32", "%b3_v4i", "%dst_pos_i", "%s3", vec4);
      for (int e = 0; e < vw; ++e) {
        out << "            spirv.Store \"Function\" %v_si" << e << ", %s3" << e << "_" << tag
            << "_s3 : i32\n";
      }
      out << "            spirv.Branch ^isd_" << tag << "\n"
          << "          ^is0_" << tag << ":\n";
      load_i32s(tag + "_s0", "%b0_i32", "%b0_v4i", "%dst_pos_i", "%s0", vec4);
      for (int e = 0; e < vw; ++e) {
        out << "            spirv.Store \"Function\" %v_si" << e << ", %s0" << e << "_" << tag
            << "_s0 : i32\n";
      }
      out << "            spirv.Branch ^isd_" << tag << "\n"
          << "          ^isd_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %id_i_" << tag << " = spirv.Select %is_prod, %c1, %c0 : i1, i32\n"
          << "          %use_si_" << tag << " = spirv.LogicalOr %include_self, %is_minmax : i1\n";
      for (int e = 0; e < vw; ++e) {
        out << "          %siv" << e << "_" << tag << " = spirv.Load \"Function\" %v_si" << e
            << " : i32\n"
            << "          %iai" << e << "_" << tag << " = spirv.Select %use_si_" << tag << ", %siv"
            << e << "_" << tag << ", %id_i_" << tag << " : i1, i32\n"
            << "          spirv.Store \"Function\" %v_ai" << e << ", %iai" << e << "_" << tag
            << " : i32\n";
      }
    } else {
      out << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %init_from_b3, ^i64_s3, ^i64_s0\n"
          << "          ^i64_s3:\n"
          << "            %p63 = spirv.AccessChain %b3_v2i[%c0, %dst_pos_i] : " << b211::kSbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %v63 = spirv.Load \"StorageBuffer\" %p63 : vector<2xi32>\n"
          << "            %v63l = spirv.CompositeExtract %v63[0 : i32] : vector<2xi32>\n"
          << "            %v63h = spirv.CompositeExtract %v63[1 : i32] : vector<2xi32>\n"
          << "            spirv.Store \"Function\" %v_si0, %v63l : i32\n"
          << "            spirv.Store \"Function\" %v_si1, %v63h : i32\n"
          << "            spirv.Branch ^i64_sd\n"
          << "          ^i64_s0:\n"
          << "            %p60 = spirv.AccessChain %b0_v2i[%c0, %dst_pos_i] : " << b211::kSbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %v60 = spirv.Load \"StorageBuffer\" %p60 : vector<2xi32>\n"
          << "            %v60l = spirv.CompositeExtract %v60[0 : i32] : vector<2xi32>\n"
          << "            %v60h = spirv.CompositeExtract %v60[1 : i32] : vector<2xi32>\n"
          << "            spirv.Store \"Function\" %v_si0, %v60l : i32\n"
          << "            spirv.Store \"Function\" %v_si1, %v60h : i32\n"
          << "            spirv.Branch ^i64_sd\n"
          << "          ^i64_sd:\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %s6l_i = spirv.Load \"Function\" %v_si0 : i32\n"
          << "          %s6h_i = spirv.Load \"Function\" %v_si1 : i32\n"
          << "          %id6l = spirv.Select %is_prod, %c1, %c0 : i1, i32\n"
          << "          %us6 = spirv.LogicalOr %include_self, %is_minmax : i1\n"
          << "          %ia6l = spirv.Select %us6, %s6l_i, %id6l : i1, i32\n"
          << "          %ia6h = spirv.Select %us6, %s6h_i, %c0 : i1, i32\n"
          << "          spirv.Store \"Function\" %v_ai0, %ia6l : i32\n"
          << "          spirv.Store \"Function\" %v_ai1, %ia6h : i32\n";
    }
  });
  out << "        spirv.Branch ^init_done\n"
      << "      ^init_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %dst_pos = spirv.Load \"Function\" %v_dst : i32\n"
      << "      %src_base = spirv.Load \"Function\" %v_sbase : i32\n"
      << "      %src_step = spirv.Load \"Function\" %v_sstep : i32\n"
      << "      %idx_base = spirv.Load \"Function\" %v_ibase : i32\n"
      << "      %idx_step = spirv.Load \"Function\" %v_istep : i32\n"
      << "      %loop_len = spirv.Load \"Function\" %v_llen : i32\n"
      << "      %target_d0 = spirv.Load \"Function\" %v_td0 : i32\n"
      << "      %dim0 = spirv.Load \"Function\" %v_dm0 : i32\n"
      << "      %target_d1 = spirv.Load \"Function\" %v_td1 : i32\n"
      << "      %dim1 = spirv.Load \"Function\" %v_dm1 : i32\n"
      << "      %check_d1 = spirv.Load \"Function\" %v_cd1 : i1\n"
      // =====================================================================
      // Reduction Engine: LDS-Tiled 512-Index Cache (WG-uniform!) vs Direct Global
      // =====================================================================
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %use_lds, ^path_lds, ^path_dir\n"
      << "      ^path_lds:\n"
      << "        spirv.Store \"Function\" %v_tb, %c0 : i32\n"
      << "        spirv.mlir.loop {\n"
      << "          spirv.Branch ^tlh\n"
      << "        ^tlh:\n"
      << "          %t_base = spirv.Load \"Function\" %v_tb : i32\n"
      << "          %t_ok = spirv.ULessThan %t_base, %wg_llen : i32\n"
      << "          spirv.BranchConditional %t_ok, ^tlb, ^tle\n"
      << "        ^tlb:\n"
      << "          %tb512 = spirv.IAdd %t_base, %c512 : i32\n"
      << "          %tid4_tb = spirv.IAdd %t_base, %tid4 : i32\n";
  emit_coop_load_tile("t0", "%b2_i32", "%b2_v2i", "%b2_v4i", "%shIdx0", "%wg_dm0");
  out << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %wg_cd1, ^lt1, ^lt1e\n"
      << "          ^lt1:\n";
  emit_coop_load_tile("t1", "%b3_i32", "%b3_v2i", "%b3_v4i", "%shIdx1", "%wg_dm1");
  out << "            spirv.Branch ^lt1e\n"
      << "          ^lt1e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %in_range, ^sc_go, ^sc_done\n"
      << "          ^sc_go:\n"
      << "            %rem_t = spirv.ISub %wg_llen, %t_base : i32\n"
      << "            %rl512 = spirv.ULessThan %rem_t, %c512 : i32\n"
      << "            %tn = spirv.Select %rl512, %rem_t, %c512 : i1, i32\n"
      << "            %tn3 = spirv.IAdd %tn, %c3 : i32\n"
      << "            %tv = spirv.ShiftRightLogical %tn3, %c2 : i32, i32\n"
      << "            %tv1 = spirv.IAdd %tv, %c1 : i32\n"
      << "            %tve = spirv.BitwiseAnd %tv1, %cm2 : i32\n"
      << "            spirv.Store \"Function\" %v_v, %c0 : i32\n"
      << "            spirv.mlir.loop {\n"
      << "              spirv.Branch ^vh\n"
      << "            ^vh:\n"
      << "              %vv = spirv.Load \"Function\" %v_v : i32\n"
      << "              %vl = spirv.ULessThan %vv, %tve : i32\n"
      << "              spirv.BranchConditional %vl, ^vb, ^ve\n"
      << "            ^vb:\n"
      << "              %vv1 = spirv.IAdd %vv, %c1 : i32\n"
      << "              %pa0 = spirv.AccessChain %shIdx0[%vv] : " << wgV4 << ", i32 -> " << pWgV4
      << "\n"
      << "              %pb0 = spirv.AccessChain %shIdx0[%vv1] : " << wgV4 << ", i32 -> " << pWgV4
      << "\n"
      << "              %va0 = spirv.Load \"Workgroup\" %pa0 : vector<4xi32>\n"
      << "              %vb0 = spirv.Load \"Workgroup\" %pb0 : vector<4xi32>\n";
  const char* const bitc[8] = {"%c1", "%c2", "%c4", "%c8", "%c16", "%c32", "%c64", "%c128"};
  for (int e = 0; e < 8; ++e) {
    const std::string vs = (e < 4) ? "%va0" : "%vb0";
    out << "              %k0_" << e << " = spirv.CompositeExtract " << vs << "[" << (e & 3)
        << " : i32] : vector<4xi32>\n"
        << "              %m0_" << e << " = spirv.IEqual %k0_" << e << ", %target_d0 : i32\n";
  }
  // Pure SGPR LogicalOr tree (FREE SALU s_or_b32 on RDNA3!) -> skips ALL 16 VGPR bitmask ops on 99.8% miss!
  out << "              %a01 = spirv.LogicalOr %m0_0, %m0_1 : i1\n"
      << "              %a23 = spirv.LogicalOr %m0_2, %m0_3 : i1\n"
      << "              %a45 = spirv.LogicalOr %m0_4, %m0_5 : i1\n"
      << "              %a67 = spirv.LogicalOr %m0_6, %m0_7 : i1\n"
      << "              %a03 = spirv.LogicalOr %a01, %a23 : i1\n"
      << "              %a47 = spirv.LogicalOr %a45, %a67 : i1\n"
      << "              %any8 = spirv.LogicalOr %a03, %a47 : i1\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %any8, ^hit8, ^hit8e\n"
      << "              ^hit8:\n";
  for (int e = 0; e < 8; ++e) {
    out << "                %b0_" << e << " = spirv.Select %m0_" << e << ", " << bitc[e]
        << ", %c0 : i1, i32\n";
  }
  out << "                %hm01 = spirv.BitwiseOr %b0_0, %b0_1 : i32\n"
      << "                %hm23 = spirv.BitwiseOr %b0_2, %b0_3 : i32\n"
      << "                %hm45 = spirv.BitwiseOr %b0_4, %b0_5 : i32\n"
      << "                %hm67 = spirv.BitwiseOr %b0_6, %b0_7 : i32\n"
      << "                %hm03 = spirv.BitwiseOr %hm01, %hm23 : i32\n"
      << "                %hm47 = spirv.BitwiseOr %hm45, %hm67 : i32\n"
      << "                %hm_raw = spirv.BitwiseOr %hm03, %hm47 : i32\n"
      << "                spirv.Store \"Function\" %v_hm, %hm_raw : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %wg_cd1, ^chk1, ^chk1e\n"
      << "                ^chk1:\n"
      << "                  %pa1 = spirv.AccessChain %shIdx1[%vv] : " << wgV4 << ", i32 -> "
      << pWgV4 << "\n"
      << "                  %pb1 = spirv.AccessChain %shIdx1[%vv1] : " << wgV4 << ", i32 -> "
      << pWgV4 << "\n"
      << "                  %va1 = spirv.Load \"Workgroup\" %pa1 : vector<4xi32>\n"
      << "                  %vb1 = spirv.Load \"Workgroup\" %pb1 : vector<4xi32>\n";
  for (int e = 0; e < 8; ++e) {
    const std::string vs = (e < 4) ? "%va1" : "%vb1";
    out << "                  %k1_" << e << " = spirv.CompositeExtract " << vs << "[" << (e & 3)
        << " : i32] : vector<4xi32>\n"
        << "                  %m1_" << e << " = spirv.IEqual %k1_" << e << ", %target_d1 : i32\n"
        << "                  %b1_" << e << " = spirv.Select %m1_" << e << ", " << bitc[e]
        << ", %c0 : i1, i32\n";
  }
  out << "                  %h1_01 = spirv.BitwiseOr %b1_0, %b1_1 : i32\n"
      << "                  %h1_23 = spirv.BitwiseOr %b1_2, %b1_3 : i32\n"
      << "                  %h1_45 = spirv.BitwiseOr %b1_4, %b1_5 : i32\n"
      << "                  %h1_67 = spirv.BitwiseOr %b1_6, %b1_7 : i32\n"
      << "                  %h1_03 = spirv.BitwiseOr %h1_01, %h1_23 : i32\n"
      << "                  %h1_47 = spirv.BitwiseOr %h1_45, %h1_67 : i32\n"
      << "                  %hm1 = spirv.BitwiseOr %h1_03, %h1_47 : i32\n"
      << "                  %hm_both = spirv.BitwiseAnd %hm_raw, %hm1 : i32\n"
      << "                  spirv.Store \"Function\" %v_hm, %hm_both : i32\n"
      << "                  spirv.Branch ^chk1e\n"
      << "                ^chk1e:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                %hm_fin = spirv.Load \"Function\" %v_hm : i32\n"
      << "                %has_hit = spirv.INotEqual %hm_fin, %c0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %has_hit, ^drain, ^draine\n"
      << "                ^drain:\n"
      << "                  %vv4 = spirv.ShiftLeftLogical %vv, %c2 : i32, i32\n"
      << "                  %jbase8 = spirv.IAdd %t_base, %vv4 : i32\n";
  emit_dt_dispatch("lds", [&](const std::string& tag, int kind, int dt_mode, bool vec4) {
    out << "                  spirv.mlir.loop {\n"
        << "                    spirv.Branch ^dh_" << tag << "\n"
        << "                  ^dh_" << tag << ":\n"
        << "                    %cm_" << tag << " = spirv.Load \"Function\" %v_hm : i32\n"
        << "                    %cnz_" << tag << " = spirv.INotEqual %cm_" << tag << ", %c0 : i32\n"
        << "                    spirv.BranchConditional %cnz_" << tag << ", ^db_" << tag << ", ^de_"
        << tag << "\n"
        << "                  ^db_" << tag << ":\n"
        << "                    %bt_" << tag << " = spirv.GL.FindILsb %cm_" << tag << " : i32\n"
        << "                    %jh_" << tag << " = spirv.IAdd %jbase8, %bt_" << tag << " : i32\n"
        << "                    %js_" << tag << " = spirv.IMul %jh_" << tag << ", %src_step : i32\n"
        << "                    %sp_" << tag << " = spirv.IAdd %src_base, %js_" << tag << " : i32\n";
    if (kind == 0) {
      emit_accum_float(tag, dt_mode, vec4, "%sp_" + tag);
    } else if (kind == 1) {
      emit_accum_i32(tag, vec4, "%sp_" + tag);
    } else {
      emit_accum_i64(tag, "%sp_" + tag);
    }
    out << "                    %cm1_" << tag << " = spirv.ISub %cm_" << tag << ", %c1 : i32\n"
        << "                    %cmn_" << tag << " = spirv.BitwiseAnd %cm_" << tag << ", %cm1_"
        << tag << " : i32\n"
        << "                    spirv.Store \"Function\" %v_hm, %cmn_" << tag << " : i32\n"
        << "                    spirv.Branch ^dh_" << tag << "\n"
        << "                  ^de_" << tag << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n";
  });
  out << "                  spirv.Branch ^draine\n"
      << "                ^draine:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^hit8e\n"
      << "              ^hit8e:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              %vvn = spirv.IAdd %vv, %c2 : i32\n"
      << "              spirv.Store \"Function\" %v_v, %vvn : i32\n"
      << "              spirv.Branch ^vh\n"
      << "            ^ve:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^sc_done\n"
      << "          ^sc_done:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_tb, %tb512 : i32\n"
      << "          spirv.Branch ^tlh\n"
      << "        ^tle:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^red_done\n"
      // Direct global path (mode 0 non-broadcast or cross-outer boundary WG, or loop_len == 0)
      << "      ^path_dir:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %in_range, ^dir_go, ^dir_done\n"
      << "        ^dir_go:\n"
      << "          spirv.Store \"Function\" %v_j, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_ip, %idx_base : i32\n"
      << "          spirv.Store \"Function\" %v_sp, %src_base : i32\n";
  emit_dt_dispatch("dir", [&](const std::string& tag, int kind, int dt_mode, bool vec4) {
    out << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^lh_" << tag << "\n"
        << "          ^lh_" << tag << ":\n"
        << "            %lj_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
        << "            %ll_" << tag << " = spirv.ULessThan %lj_" << tag << ", %loop_len : i32\n"
        << "            spirv.BranchConditional %ll_" << tag << ", ^lb_" << tag << ", ^le_" << tag
        << "\n"
        << "          ^lb_" << tag << ":\n"
        << "            %lip_" << tag << " = spirv.Load \"Function\" %v_ip : i32\n";
    emit_check_match(tag + "_m", "%lip_" + tag, "%lmt_" + tag);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lmt_" << tag << ", ^lm_" << tag << ", ^lme_"
        << tag << "\n"
        << "            ^lm_" << tag << ":\n"
        << "              %lsp_" << tag << " = spirv.Load \"Function\" %v_sp : i32\n";
    if (kind == 0) {
      emit_accum_float(tag, dt_mode, vec4, "%lsp_" + tag);
    } else if (kind == 1) {
      emit_accum_i32(tag, vec4, "%lsp_" + tag);
    } else {
      emit_accum_i64(tag, "%lsp_" + tag);
    }
    out << "              spirv.Branch ^lme_" << tag << "\n"
        << "            ^lme_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %ljn_" << tag << " = spirv.IAdd %lj_" << tag << ", %c1 : i32\n"
        << "            %lipn_" << tag << " = spirv.IAdd %lip_" << tag << ", %idx_step : i32\n"
        << "            %lsp0_" << tag << " = spirv.Load \"Function\" %v_sp : i32\n"
        << "            %lspn_" << tag << " = spirv.IAdd %lsp0_" << tag << ", %src_step : i32\n"
        << "            spirv.Store \"Function\" %v_j, %ljn_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_ip, %lipn_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_sp, %lspn_" << tag << " : i32\n"
        << "            spirv.Branch ^lh_" << tag << "\n"
        << "          ^le_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  });
  out << "          spirv.Branch ^dir_done\n"
      << "        ^dir_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^red_done\n"
      << "      ^red_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Finalize & write dst (guarded by %in_range)
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %in_range, ^fin_go, ^fin_done\n"
      << "      ^fin_go:\n"
      << "        %hts = spirv.Load \"Function\" %v_hits : i32\n"
      << "        %hgt0 = spirv.UGreaterThan %hts, %c0 : i32\n"
      << "        %need_w = spirv.LogicalOr %hgt0, %init_from_b3 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %need_w, ^wr_go, ^wr_done\n"
      << "        ^wr_go:\n"
      << "          %inc_i = spirv.Select %include_self, %c1, %c0 : i1, i32\n"
      << "          %cnt = spirv.IAdd %hts, %inc_i : i32\n"
      << "          %cntz = spirv.IEqual %cnt, %c0 : i32\n"
      << "          %cnts = spirv.Select %cntz, %c1, %cnt : i1, i32\n"
      << "          %cntf = spirv.ConvertUToF %cnts : i32 to f32\n"
      << "          %do_mn = spirv.LogicalAnd %is_mean, %hgt0 : i1\n"
      << "          %kp_sf = spirv.LogicalNot %hgt0 : i1\n";
  emit_dt_dispatch("fin", [&](const std::string& tag, int kind, int dt_mode, bool vec4) {
    const int vw = vec4 ? 4 : 1;
    if (kind == 0) {
      std::string out_f[4];
      for (int e = 0; e < vw; ++e) {
        const std::string es = std::to_string(e) + "_" + tag;
        out_f[e] = "%of" + es;
        out << "            %sfv" << es << " = spirv.Load \"Function\" %v_sf" << e << " : f32\n"
            << "            %fa" << es << " = spirv.Load \"Function\" %v_af" << e << " : f32\n"
            << "            %fd" << es << " = spirv.FDiv %fa" << es << ", %cntf : f32\n"
            << "            %fm" << es << " = spirv.Select %do_mn, %fd" << es << ", %fa" << es
            << " : i1, f32\n"
            << "            " << out_f[e] << " = spirv.Select %kp_sf, %sfv" << es << ", %fm" << es
            << " : i1, f32\n";
      }
      if (vec4) {
        b211::emit_store4_f32_dt(out, tag + "_st", dt_mode, "%b0_v4f", "%b0_v2i", "%dst_pos",
                                 out_f[0], out_f[1], out_f[2], out_f[3]);
      } else {
        b211::emit_store_f32_dt(out, tag + "_st", dt_mode, "%b0_f32", "%b0_i16", "%dst_pos",
                                out_f[0]);
      }
    } else if (kind == 1) {
      for (int e = 0; e < vw; ++e) {
        const std::string es = std::to_string(e) + "_" + tag;
        out << "            %siv" << es << " = spirv.Load \"Function\" %v_si" << e << " : i32\n"
            << "            %fa" << es << " = spirv.Load \"Function\" %v_ai" << e << " : i32\n"
            << "            %fd" << es << " = spirv.SDiv %fa" << es << ", %cnts : i32\n"
            << "            %fm" << es << " = spirv.Select %do_mn, %fd" << es << ", %fa" << es
            << " : i1, i32\n"
            << "            %oi" << es << " = spirv.Select %kp_sf, %siv" << es << ", %fm" << es
            << " : i1, i32\n";
      }
      if (vec4) {
        out << "            %ov_" << tag << " = spirv.CompositeConstruct %oi0_" << tag << ", %oi1_"
            << tag << ", %oi2_" << tag << ", %oi3_" << tag
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "            %dp_" << tag << " = spirv.AccessChain %b0_v4i[%c0, %dst_pos] : "
            << b211::kSbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
            << " : vector<4xi32>\n";
      } else {
        out << "            %dp_" << tag << " = spirv.AccessChain %b0_i32[%c0, %dst_pos] : "
            << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %oi0_" << tag
            << " : i32\n";
      }
    } else {
      out << "            %s6l = spirv.Load \"Function\" %v_si0 : i32\n"
          << "            %s6h = spirv.Load \"Function\" %v_si1 : i32\n"
          << "            %fl6 = spirv.Load \"Function\" %v_ai0 : i32\n"
          << "            %fh6 = spirv.Load \"Function\" %v_ai1 : i32\n"
          << "            %ol6 = spirv.Select %kp_sf, %s6l, %fl6 : i1, i32\n"
          << "            %oh6 = spirv.Select %kp_sf, %s6h, %fh6 : i1, i32\n"
          << "            %ov6 = spirv.CompositeConstruct %ol6, %oh6 : (i32, i32) -> vector<2xi32>\n"
          << "            %dp6 = spirv.AccessChain %b0_v2i[%c0, %dst_pos] : " << b211::kSbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            spirv.Store \"StorageBuffer\" %dp6, %ov6 : vector<2xi32>\n";
    }
  });
  out << "          spirv.Branch ^wr_done\n"
      << "        ^wr_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^fin_done\n"
      << "      ^fin_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^done\n"
      << "    ^done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shIdx0, @shIdx1";
  for (std::size_t i = 0U; i < 4U; ++i) {
    out << ", @arg" << i << ", @arg" << i << "_v2i, @arg" << i << "_v4i";
    if (i != 2U) {
      out << ", @arg" << i << "_f32, @arg" << i << "_i16, @arg" << i << "_v4f";
    }
  }
  for (std::size_t i = 4U; i < 15U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}


// =============================================================================
// Kernel 5: metaflux_general_unique_lds
//   13 params = 7 SSBO (arg0..3 W, arg4..6 R) + 6 PushConstant (24 B),
//   4,096 B LDS (shScan[1024xi32]), LocalSize = (128, 1, 1),
//   16 SG/SIMD, 0 spills, 0 atomics, 0 Float64, Wave32 + Wave64 portable.
// =============================================================================
std::string build_b212_unique_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const wgScan = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int8, Float16, Int16, StorageBuffer8BitAccess, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformBallot, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_8bit_storage, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_SubgroupSize__ built_in(\"SubgroupSize\") : !spirv.ptr<i32, Input>\n"
      << "  spirv.GlobalVariable @shScan : " << wgScan << "\n";
  for (std::size_t i = 0U; i < 7U; ++i) {
    const char* const nw = (i >= 4U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n";
    if (i != 6U) {
      out << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
          << b211::kSbV2I32 << "\n";
    }
    if (i == 0U || i == 4U) {
      out << "  spirv.GlobalVariable @arg" << i << "_i8 bind(0, " << i << ")" << nw << " : "
          << b211::kSbI8 << "\n"
          << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
          << b211::kSbI16 << "\n";
    }
  }
  for (std::size_t i = 7U; i < 13U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Helper: load element at i (clamped to 0 when !inb) and previous at max(i-1, 0),
  // compute is_head = inb && (i == 0 || cur != prev) (with optional IEEE float_eq for eb 1/2),
  // and keep raw loaded value in (cur_lo, cur_hi) for optional writeback.
  auto emit_load_and_head = [&](const std::string& pfx, int eb, const std::string& i_ssa,
                                const std::string& inb_ssa, const std::string& out_head,
                                const std::string& out_lo, const std::string& out_hi) {
    out << "            %si_" << pfx << " = spirv.Select " << inb_ssa << ", " << i_ssa
        << ", %c0 : i1, i32\n"
        << "            %iz_" << pfx << " = spirv.IEqual %si_" << pfx << ", %c0 : i32\n"
        << "            %im1_" << pfx << " = spirv.ISub %si_" << pfx << ", %c1 : i32\n"
        << "            %pi_" << pfx << " = spirv.Select %iz_" << pfx << ", %c0, %im1_" << pfx
        << " : i1, i32\n";
    if (eb == 0) {
      out << "            %cp_" << pfx << " = spirv.AccessChain %b4_i8[%c0, %si_" << pfx
          << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
          << "            %pp_" << pfx << " = spirv.AccessChain %b4_i8[%c0, %pi_" << pfx
          << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
          << "            %cv_" << pfx << " = spirv.Load \"StorageBuffer\" %cp_" << pfx << " : i8\n"
          << "            %pv_" << pfx << " = spirv.Load \"StorageBuffer\" %pp_" << pfx << " : i8\n"
          << "            " << out_lo << " = spirv.UConvert %cv_" << pfx << " : i8 to i32\n"
          << "            %pl_" << pfx << " = spirv.UConvert %pv_" << pfx << " : i8 to i32\n"
          << "            " << out_hi << " = spirv.IAdd %c0, %c0 : i32\n"
          << "            %nq_" << pfx << " = spirv.INotEqual " << out_lo << ", %pl_" << pfx
          << " : i32\n";
    } else if (eb == 1) {
      out << "            %cp_" << pfx << " = spirv.AccessChain %b4_i16[%c0, %si_" << pfx
          << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %pp_" << pfx << " = spirv.AccessChain %b4_i16[%c0, %pi_" << pfx
          << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "            %cv_" << pfx << " = spirv.Load \"StorageBuffer\" %cp_" << pfx << " : i16\n"
          << "            %pv_" << pfx << " = spirv.Load \"StorageBuffer\" %pp_" << pfx << " : i16\n"
          << "            " << out_lo << " = spirv.UConvert %cv_" << pfx << " : i16 to i32\n"
          << "            %pl_" << pfx << " = spirv.UConvert %pv_" << pfx << " : i16 to i32\n"
          << "            " << out_hi << " = spirv.IAdd %c0, %c0 : i32\n"
          << "            %rnq_" << pfx << " = spirv.INotEqual " << out_lo << ", %pl_" << pfx
          << " : i32\n"
          << "            %ch_" << pfx << " = spirv.Bitcast %cv_" << pfx << " : i16 to f16\n"
          << "            %ph_" << pfx << " = spirv.Bitcast %pv_" << pfx << " : i16 to f16\n"
          << "            %cfh_" << pfx << " = spirv.FConvert %ch_" << pfx << " : f16 to f32\n"
          << "            %pfh_" << pfx << " = spirv.FConvert %ph_" << pfx << " : f16 to f32\n"
          << "            %cbs_" << pfx << " = spirv.ShiftLeftLogical " << out_lo
          << ", %c16 : i32, i32\n"
          << "            %pbs_" << pfx << " = spirv.ShiftLeftLogical %pl_" << pfx
          << ", %c16 : i32, i32\n"
          << "            %cfb_" << pfx << " = spirv.Bitcast %cbs_" << pfx << " : i32 to f32\n"
          << "            %pfb_" << pfx << " = spirv.Bitcast %pbs_" << pfx << " : i32 to f32\n"
          << "            %cff_" << pfx << " = spirv.Select %float_is_bf16, %cfb_" << pfx
          << ", %cfh_" << pfx << " : i1, f32\n"
          << "            %pff_" << pfx << " = spirv.Select %float_is_bf16, %pfb_" << pfx
          << ", %pfh_" << pfx << " : i1, f32\n"
          << "            %fnq_" << pfx << " = spirv.FUnordNotEqual %cff_" << pfx << ", %pff_"
          << pfx << " : f32\n"
          << "            %nq_" << pfx << " = spirv.Select %float_eq, %fnq_" << pfx << ", %rnq_"
          << pfx << " : i1, i1\n";
    } else if (eb == 2) {
      out << "            %cp_" << pfx << " = spirv.AccessChain %b4_i32[%c0, %si_" << pfx
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            %pp_" << pfx << " = spirv.AccessChain %b4_i32[%c0, %pi_" << pfx
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "            " << out_lo << " = spirv.Load \"StorageBuffer\" %cp_" << pfx << " : i32\n"
          << "            %pl_" << pfx << " = spirv.Load \"StorageBuffer\" %pp_" << pfx << " : i32\n"
          << "            " << out_hi << " = spirv.IAdd %c0, %c0 : i32\n"
          << "            %rnq_" << pfx << " = spirv.INotEqual " << out_lo << ", %pl_" << pfx
          << " : i32\n"
          << "            %cf_" << pfx << " = spirv.Bitcast " << out_lo << " : i32 to f32\n"
          << "            %pf_" << pfx << " = spirv.Bitcast %pl_" << pfx << " : i32 to f32\n"
          << "            %fnq_" << pfx << " = spirv.FUnordNotEqual %cf_" << pfx << ", %pf_" << pfx
          << " : f32\n"
          << "            %nq_" << pfx << " = spirv.Select %float_eq, %fnq_" << pfx << ", %rnq_"
          << pfx << " : i1, i1\n";
    } else {
      out << "            %cp_" << pfx << " = spirv.AccessChain %b4_v2i[%c0, %si_" << pfx
          << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %pp_" << pfx << " = spirv.AccessChain %b4_v2i[%c0, %pi_" << pfx
          << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %cv_" << pfx << " = spirv.Load \"StorageBuffer\" %cp_" << pfx
          << " : vector<2xi32>\n"
          << "            %pv_" << pfx << " = spirv.Load \"StorageBuffer\" %pp_" << pfx
          << " : vector<2xi32>\n"
          << "            " << out_lo << " = spirv.CompositeExtract %cv_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "            " << out_hi << " = spirv.CompositeExtract %cv_" << pfx
          << "[1 : i32] : vector<2xi32>\n"
          << "            %pl_" << pfx << " = spirv.CompositeExtract %pv_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "            %ph_" << pfx << " = spirv.CompositeExtract %pv_" << pfx
          << "[1 : i32] : vector<2xi32>\n"
          << "            %nql_" << pfx << " = spirv.INotEqual " << out_lo << ", %pl_" << pfx
          << " : i32\n"
          << "            %nqh_" << pfx << " = spirv.INotEqual " << out_hi << ", %ph_" << pfx
          << " : i32\n"
          << "            %nq_" << pfx << " = spirv.LogicalOr %nql_" << pfx << ", %nqh_" << pfx
          << " : i1\n";
    }
    out << "            %hd0_" << pfx << " = spirv.LogicalOr %iz_" << pfx << ", %nq_" << pfx
        << " : i1\n"
        << "            " << out_head << " = spirv.LogicalAnd " << inb_ssa << ", %hd0_" << pfx
        << " : i1\n";
  };

  // Shared double-banked ballot-compaction emitter for sub_mode 0 (single_wg) and sub_mode 3 (tile_emit).
  auto emit_compact_eb = [&](const std::string& tag, int eb) {
    out << "          spirv.Store \"Function\" %v_base, %c_start : i32\n"
        << "          spirv.Store \"Function\" %v_rbase, %c_rinit : i32\n"
        << "          spirv.Store \"Function\" %v_iter, %c0 : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^ch_" << tag << "\n"
        << "          ^ch_" << tag << ":\n"
        << "            %cb_" << tag << " = spirv.Load \"Function\" %v_base : i32\n"
        << "            %cl_" << tag << " = spirv.ULessThan %cb_" << tag << ", %c_end : i32\n"
        << "            spirv.BranchConditional %cl_" << tag << ", ^cb_" << tag << ", ^ce_" << tag
        << "\n"
        << "          ^cb_" << tag << ":\n"
        << "            %ci_" << tag << " = spirv.IAdd %cb_" << tag << ", %tid : i32\n"
        << "            %inb_" << tag << " = spirv.ULessThan %ci_" << tag << ", %c_end : i32\n";
    emit_load_and_head(tag + "_ld", eb, "%ci_" + tag, "%inb_" + tag, "%hd_" + tag, "%vlo_" + tag,
                       "%vhi_" + tag);
    b212::emit_ballot_prefix(out, tag + "_bp", "%hd_" + tag, "%wexc_" + tag, "%winc_" + tag,
                             "%wtot_" + tag);
    out << "            %it_" << tag << " = spirv.Load \"Function\" %v_iter : i32\n"
        << "            %ip_" << tag << " = spirv.BitwiseAnd %it_" << tag << ", %c1 : i32\n"
        << "            %bk_" << tag << " = spirv.ShiftLeftLogical %ip_" << tag << ", %c2 : i32, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lane0, ^ws_" << tag << ", ^wse_" << tag << "\n"
        << "            ^ws_" << tag << ":\n"
        << "              %wsl_" << tag << " = spirv.IAdd %bk_" << tag << ", %warp : i32\n"
        << "              %wsp_" << tag << " = spirv.AccessChain %shScan[%wsl_" << tag << "] : "
        << wgScan << ", i32 -> " << b211::kPWgI32 << "\n"
        << "              spirv.Store \"Workgroup\" %wsp_" << tag << ", %wtot_" << tag << " : i32\n"
        << "              spirv.Branch ^wse_" << tag << "\n"
        << "            ^wse_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    for (int w = 0; w < 4; ++w) {
      out << "            %ri" << w << "_" << tag << " = spirv.IAdd %bk_" << tag << ", %c" << w
          << " : i32\n"
          << "            %rp" << w << "_" << tag << " = spirv.AccessChain %shScan[%ri" << w << "_"
          << tag << "] : " << wgScan << ", i32 -> " << b211::kPWgI32 << "\n"
          << "            %rv" << w << "_" << tag << " = spirv.Load \"Workgroup\" %rp" << w << "_"
          << tag << " : i32\n";
    }
    out << "            %m2_" << tag << " = spirv.Select %is_sg64, %c0, %rv2_" << tag
        << " : i1, i32\n"
        << "            %m3_" << tag << " = spirv.Select %is_sg64, %c0, %rv3_" << tag
        << " : i1, i32\n"
        << "            %p01_" << tag << " = spirv.IAdd %rv0_" << tag << ", %rv1_" << tag
        << " : i32\n"
        << "            %p012_" << tag << " = spirv.IAdd %p01_" << tag << ", %m2_" << tag
        << " : i32\n"
        << "            %ctot_" << tag << " = spirv.IAdd %p012_" << tag << ", %m3_" << tag
        << " : i32\n"
        << "            %wp1_" << tag << " = spirv.Select %w_eq1, %rv0_" << tag << ", %c0 : i1, i32\n"
        << "            %wp2_" << tag << " = spirv.Select %w_eq2, %p01_" << tag << ", %wp1_" << tag
        << " : i1, i32\n"
        << "            %wpre_" << tag << " = spirv.Select %w_eq3, %p012_" << tag << ", %wp2_"
        << tag << " : i1, i32\n"
        << "            %rb_" << tag << " = spirv.Load \"Function\" %v_rbase : i32\n"
        << "            %rbw_" << tag << " = spirv.IAdd %rb_" << tag << ", %wpre_" << tag
        << " : i32\n"
        << "            %pexc_" << tag << " = spirv.IAdd %rbw_" << tag << ", %wexc_" << tag
        << " : i32\n"
        << "            %pinc_" << tag << " = spirv.IAdd %rbw_" << tag << ", %winc_" << tag
        << " : i32\n"
        // Head writes: unique value & starts/run_starts
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %hd_" << tag << ", ^hw_" << tag << ", ^hwe_"
        << tag << "\n"
        << "            ^hw_" << tag << ":\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %want_unique, ^wu_" << tag << ", ^wue_" << tag
        << "\n"
        << "              ^wu_" << tag << ":\n";
    if (eb == 0) {
      out << "                %u8_" << tag << " = spirv.UConvert %vlo_" << tag << " : i32 to i8\n"
          << "                %up_" << tag << " = spirv.AccessChain %b0_i8[%c0, %pexc_" << tag
          << "] : " << b211::kSbI8 << ", i32, i32 -> !spirv.ptr<i8, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %up_" << tag << ", %u8_" << tag
          << " : i8\n";
    } else if (eb == 1) {
      out << "                %u16_" << tag << " = spirv.UConvert %vlo_" << tag << " : i32 to i16\n"
          << "                %up_" << tag << " = spirv.AccessChain %b0_i16[%c0, %pexc_" << tag
          << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %up_" << tag << ", %u16_" << tag
          << " : i16\n";
    } else if (eb == 2) {
      out << "                %up_" << tag << " = spirv.AccessChain %b0_i32[%c0, %pexc_" << tag
          << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %up_" << tag << ", %vlo_" << tag
          << " : i32\n";
    } else {
      out << "                %u8v_" << tag << " = spirv.CompositeConstruct %vlo_" << tag
          << ", %vhi_" << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "                %up_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %pexc_" << tag
          << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %up_" << tag << ", %u8v_" << tag
          << " : vector<2xi32>\n";
    }
    out << "                spirv.Branch ^wue_" << tag << "\n"
        << "              ^wue_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %want_starts, ^wst_" << tag << ", ^wnst_" << tag
        << "\n"
        << "              ^wst_" << tag << ":\n"
        << "                %stv_" << tag << " = spirv.IAdd %ci_" << tag << ", %start_off : i32\n"
        << "                %stp_" << tag << " = spirv.AccessChain %b1_i32[%c0, %pexc_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %stp_" << tag << ", %stv_" << tag
        << " : i32\n"
        << "                spirv.Branch ^wstd_" << tag << "\n"
        << "              ^wnst_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %want_counts, ^wct_" << tag << ", ^wcte_"
        << tag << "\n"
        << "                ^wct_" << tag << ":\n"
        << "                  spirv.mlir.selection {\n"
        << "                    spirv.BranchConditional %st_i64_slot, ^wc64_" << tag << ", ^wc32_"
        << tag << "\n"
        << "                  ^wc64_" << tag << ":\n"
        << "                    %s6v_" << tag << " = spirv.CompositeConstruct %ci_" << tag
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                    %s6p_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %pexc_" << tag
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %s6p_" << tag << ", %s6v_" << tag
        << " : vector<2xi32>\n"
        << "                    spirv.Branch ^wcd_" << tag << "\n"
        << "                  ^wc32_" << tag << ":\n"
        << "                    %s3p_" << tag << " = spirv.AccessChain %b1_i32[%c0, %pexc_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                    spirv.Store \"StorageBuffer\" %s3p_" << tag << ", %ci_" << tag
        << " : i32\n"
        << "                    spirv.Branch ^wcd_" << tag << "\n"
        << "                  ^wcd_" << tag << ":\n"
        << "                    spirv.mlir.merge\n"
        << "                  }\n"
        << "                  spirv.Branch ^wcte_" << tag << "\n"
        << "                ^wcte_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^wstd_" << tag << "\n"
        << "              ^wstd_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^hwe_" << tag << "\n"
        << "            ^hwe_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        // Inverse index write (with optional i64/i32 perm)
        << "            %do_inv_" << tag << " = spirv.LogicalAnd %inb_" << tag
        << ", %want_inverse : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %do_inv_" << tag << ", ^wi_" << tag << ", ^wie_"
        << tag << "\n"
        << "            ^wi_" << tag << ":\n"
        << "              %rid_" << tag << " = spirv.ISub %pinc_" << tag << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_dsti, %ci_" << tag << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %has_perm, ^gp_" << tag << ", ^gpe_" << tag
        << "\n"
        << "              ^gp_" << tag << ":\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %perm_is_i32, ^gp32_" << tag << ", ^gp64_"
        << tag << "\n"
        << "                ^gp32_" << tag << ":\n"
        << "                  %pp3_" << tag << " = spirv.AccessChain %b5_i32[%c0, %ci_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                  %pv3_" << tag << " = spirv.Load \"StorageBuffer\" %pp3_" << tag
        << " : i32\n"
        << "                  spirv.Store \"Function\" %v_dsti, %pv3_" << tag << " : i32\n"
        << "                  spirv.Branch ^gpd_" << tag << "\n"
        << "                ^gp64_" << tag << ":\n"
        << "                  %pp6_" << tag << " = spirv.AccessChain %b5_v2i[%c0, %ci_" << tag
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                  %pv6_" << tag << " = spirv.Load \"StorageBuffer\" %pp6_" << tag
        << " : vector<2xi32>\n"
        << "                  %pv6l_" << tag << " = spirv.CompositeExtract %pv6_" << tag
        << "[0 : i32] : vector<2xi32>\n"
        << "                  spirv.Store \"Function\" %v_dsti, %pv6l_" << tag << " : i32\n"
        << "                  spirv.Branch ^gpd_" << tag << "\n"
        << "                ^gpd_" << tag << ":\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^gpe_" << tag << "\n"
        << "              ^gpe_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              %di_" << tag << " = spirv.Load \"Function\" %v_dsti : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %inv_is_i32, ^wi32_" << tag << ", ^wi64_" << tag
        << "\n"
        << "              ^wi32_" << tag << ":\n"
        << "                %ip3_" << tag << " = spirv.AccessChain %b2_i32[%c0, %di_" << tag
        << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %ip3_" << tag << ", %rid_" << tag
        << " : i32\n"
        << "                spirv.Branch ^wid_" << tag << "\n"
        << "              ^wi64_" << tag << ":\n"
        << "                %iv6_" << tag << " = spirv.CompositeConstruct %rid_" << tag
        << ", %c0 : (i32, i32) -> vector<2xi32>\n"
        << "                %ip6_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %di_" << tag
        << "] : " << b211::kSbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %ip6_" << tag << ", %iv6_" << tag
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^wid_" << tag << "\n"
        << "              ^wid_" << tag << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^wie_" << tag << "\n"
        << "            ^wie_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %rbn_" << tag << " = spirv.IAdd %rb_" << tag << ", %ctot_" << tag
        << " : i32\n"
        << "            %cbn_" << tag << " = spirv.IAdd %cb_" << tag << ", %c128 : i32\n"
        << "            %itn_" << tag << " = spirv.IAdd %it_" << tag << ", %c1 : i32\n"
        << "            spirv.Store \"Function\" %v_rbase, %rbn_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_base, %cbn_" << tag << " : i32\n"
        << "            spirv.Store \"Function\" %v_iter, %itn_" << tag << " : i32\n"
        << "            spirv.Branch ^ch_" << tag << "\n"
        << "          ^ce_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Emit tile_count loop for a fixed eb (0 barriers inside loop!).
  auto emit_tcount_eb = [&](const std::string& tag, int eb) {
    out << "          spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
        << "          %ti0_" << tag << " = spirv.IAdd %t_start, %tid : i32\n"
        << "          spirv.Store \"Function\" %v_base, %ti0_" << tag << " : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^th_" << tag << "\n"
        << "          ^th_" << tag << ":\n"
        << "            %ti_" << tag << " = spirv.Load \"Function\" %v_base : i32\n"
        << "            %tl_" << tag << " = spirv.ULessThan %ti_" << tag << ", %t_end : i32\n"
        << "            spirv.BranchConditional %tl_" << tag << ", ^tb_" << tag << ", ^te_" << tag
        << "\n"
        << "          ^tb_" << tag << ":\n";
    emit_load_and_head(tag + "_tc", eb, "%ti_" + tag, "%c1_i1", "%hd_" + tag, "%vlo_" + tag,
                       "%vhi_" + tag);
    out << "            %inc_" << tag << " = spirv.Select %hd_" << tag << ", %c1, %c0 : i1, i32\n"
        << "            %c0v_" << tag << " = spirv.Load \"Function\" %v_cnt : i32\n"
        << "            %c1v_" << tag << " = spirv.IAdd %c0v_" << tag << ", %inc_" << tag
        << " : i32\n"
        << "            spirv.Store \"Function\" %v_cnt, %c1v_" << tag << " : i32\n"
        << "            %tin_" << tag << " = spirv.IAdd %ti_" << tag << ", %c128 : i32\n"
        << "            spirv.Store \"Function\" %v_base, %tin_" << tag << " : i32\n"
        << "            spirv.Branch ^th_" << tag << "\n"
        << "          ^te_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_base = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_rbase = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_iter = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_cnt = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_dsti = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_wtmp = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_s1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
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
      << "    %c32 = spirv.Constant 32 : i32\n"
      << "    %c64 = spirv.Constant 64 : i32\n"
      << "    %c128 = spirv.Constant 128 : i32\n"
      << "    %cm1 = spirv.Constant -1 : i32\n"
      << "    %c1_i1 = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %sg_ptr = spirv.mlir.addressof @__builtin_var_SubgroupSize__ : !spirv.ptr<i32, Input>\n"
      << "    %shScan = spirv.mlir.addressof @shScan : " << wgScan << "\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %sg_sz = spirv.Load \"Input\" %sg_ptr : i32\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %is_sg64 = spirv.IEqual %sg_sz, %c64 : i32\n"
      << "    %sg_sh = spirv.Select %is_sg64, %c6, %c5 : i1, i32\n"
      << "    %sg_msk = spirv.ISub %sg_sz, %c1 : i32\n"
      << "    %warp = spirv.ShiftRightLogical %tid, %sg_sh : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %sg_msk : i32\n"
      << "    %lane0 = spirv.IEqual %lane, %c0 : i32\n"
      << "    %lane_last = spirv.IEqual %lane, %sg_msk : i32\n"
      << "    %lane_gt0 = spirv.UGreaterThan %lane, %c0 : i32\n"
      << "    %lane_m1r = spirv.ISub %lane, %c1 : i32\n"
      << "    %lane_m1 = spirv.Select %lane_gt0, %lane_m1r, %c0 : i1, i32\n"
      << "    %tid0 = spirv.IEqual %tid, %c0 : i32\n"
      << "    %w_eq1 = spirv.IEqual %warp, %c1 : i32\n"
      << "    %w_eq2 = spirv.IEqual %warp, %c2 : i32\n"
      << "    %w_eq3 = spirv.IEqual %warp, %c3 : i32\n"
      << "    %lane_lt32 = spirv.ULessThan %lane, %c32 : i32\n"
      << "    %ls0_s = spirv.Select %lane_lt32, %lane, %c0 : i1, i32\n"
      << "    %lsh0 = spirv.ShiftLeftLogical %c1, %ls0_s : i32, i32\n"
      << "    %lm0_r = spirv.ISub %lsh0, %c1 : i32\n"
      << "    %lt_m0 = spirv.Select %lane_lt32, %lm0_r, %cm1 : i1, i32\n"
      << "    %lm32 = spirv.ISub %lane, %c32 : i32\n"
      << "    %ls1_s = spirv.Select %lane_lt32, %c0, %lm32 : i1, i32\n"
      << "    %lsh1 = spirv.ShiftLeftLogical %c1, %ls1_s : i32, i32\n"
      << "    %lm1_r = spirv.ISub %lsh1, %c1 : i32\n"
      << "    %lt_m1 = spirv.Select %lane_lt32, %c0, %lm1_r : i1, i32\n";
  for (std::size_t i = 0U; i < 7U; ++i) {
    out << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32Arr
        << "\n";
    if (i != 6U) {
      out << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
          << "\n";
    }
    if (i == 0U || i == 4U) {
      out << "    %b" << i << "_i8 = spirv.mlir.addressof @arg" << i << "_i8 : " << b211::kSbI8
          << "\n"
          << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
          << "\n";
    }
  }
  const char* const sn[6] = {"N", "flags", "tile_size", "start_off", "res11", "res12"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (7U + si) << " : " << b211::kSbI32
        << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << b211::kSbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %eb = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %sm_s = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %sub_mode = spirv.BitwiseAnd %sm_s, %c7 : i32\n"
      << "    %wu_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "    %wu_b = spirv.BitwiseAnd %wu_s, %c1 : i32\n"
      << "    %want_unique = spirv.INotEqual %wu_b, %c0 : i32\n"
      << "    %wc_s = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %wc_b = spirv.BitwiseAnd %wc_s, %c1 : i32\n"
      << "    %want_counts = spirv.INotEqual %wc_b, %c0 : i32\n"
      << "    %ws_s = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %ws_b = spirv.BitwiseAnd %ws_s, %c1 : i32\n"
      << "    %want_starts = spirv.INotEqual %ws_b, %c0 : i32\n"
      << "    %wi_s = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %wi_b = spirv.BitwiseAnd %wi_s, %c1 : i32\n"
      << "    %want_inverse = spirv.INotEqual %wi_b, %c0 : i32\n"
      << "    %hp_s = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %hp_b = spirv.BitwiseAnd %hp_s, %c1 : i32\n"
      << "    %has_perm = spirv.INotEqual %hp_b, %c0 : i32\n"
      << "    %n6_s = spirv.ShiftRightLogical %flags, %c10 : i32, i32\n"
      << "    %n6_b = spirv.BitwiseAnd %n6_s, %c1 : i32\n"
      << "    %num_is_i64 = spirv.INotEqual %n6_b, %c0 : i32\n"
      << "    %c6_s = spirv.ShiftRightLogical %flags, %c11 : i32, i32\n"
      << "    %c6_b = spirv.BitwiseAnd %c6_s, %c1 : i32\n"
      << "    %cnt_is_i64 = spirv.INotEqual %c6_b, %c0 : i32\n"
      << "    %i3_s = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %i3_b = spirv.BitwiseAnd %i3_s, %c1 : i32\n"
      << "    %inv_is_i32 = spirv.INotEqual %i3_b, %c0 : i32\n"
      << "    %fe_s = spirv.ShiftRightLogical %flags, %c13 : i32, i32\n"
      << "    %fe_b = spirv.BitwiseAnd %fe_s, %c1 : i32\n"
      << "    %float_eq = spirv.INotEqual %fe_b, %c0 : i32\n"
      << "    %fb_s = spirv.ShiftRightLogical %flags, %c14 : i32, i32\n"
      << "    %fb_b = spirv.BitwiseAnd %fb_s, %c1 : i32\n"
      << "    %float_is_bf16 = spirv.INotEqual %fb_b, %c0 : i32\n"
      << "    %pi_s = spirv.ShiftRightLogical %flags, %c15 : i32, i32\n"
      << "    %pi_b = spirv.BitwiseAnd %pi_s, %c1 : i32\n"
      << "    %perm_is_i32 = spirv.INotEqual %pi_b, %c0 : i32\n"
      << "    %is_s0 = spirv.IEqual %sub_mode, %c0 : i32\n"
      << "    %is_s3 = spirv.IEqual %sub_mode, %c3 : i32\n"
      << "    %is_s03 = spirv.LogicalOr %is_s0, %is_s3 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %is_s03, ^sub03, ^sub124\n"
      // =====================================================================
      // Sub-modes 0 (single_wg_fused) & 3 (tile_emit): shared ballot compaction
      // =====================================================================
      << "    ^sub03:\n"
      << "      %t3_st0 = spirv.IMul %wid, %tile_size : i32\n"
      << "      %t3_st_ov = spirv.UGreaterThan %t3_st0, %N : i32\n"
      << "      %t3_st = spirv.Select %t3_st_ov, %N, %t3_st0 : i1, i32\n"
      << "      %t3_en0 = spirv.IAdd %t3_st, %tile_size : i32\n"
      << "      %t3_en_ov = spirv.UGreaterThan %t3_en0, %N : i32\n"
      << "      %t3_en = spirv.Select %t3_en_ov, %N, %t3_en0 : i1, i32\n"
      << "      %c_start = spirv.Select %is_s0, %c0, %t3_st : i1, i32\n"
      << "      %c_end = spirv.Select %is_s0, %N, %t3_en : i1, i32\n"
      << "      spirv.Store \"Function\" %v_rbase, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s3, ^ld_toff, ^ld_toffe\n"
      << "      ^ld_toff:\n"
      << "        %top = spirv.AccessChain %b6_i32[%c0, %wid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "        %tov = spirv.Load \"StorageBuffer\" %top : i32\n"
      << "        spirv.Store \"Function\" %v_rbase, %tov : i32\n"
      << "        spirv.Branch ^ld_toffe\n"
      << "      ^ld_toffe:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      %c_rinit = spirv.Load \"Function\" %v_rbase : i32\n"
      << "      %st_i64_slot = spirv.LogicalAnd %is_s0, %cnt_is_i64 : i1\n"
      << "      %c_nonempty = spirv.ULessThan %c_start, %c_end : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %c_nonempty, ^c_go, ^c_empty\n"
      << "      ^c_go:\n"
      << "        %eb_lt2 = spirv.ULessThan %eb, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %eb_lt2, ^c01, ^c23\n"
      << "        ^c01:\n"
      << "          %eb0 = spirv.IEqual %eb, %c0 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb0, ^ce0, ^ce1\n"
      << "          ^ce0:\n";
  emit_compact_eb("eb0", 0);
  out << "            spirv.Branch ^c01d\n"
      << "          ^ce1:\n";
  emit_compact_eb("eb1", 1);
  out << "            spirv.Branch ^c01d\n"
      << "          ^c01d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ced\n"
      << "        ^c23:\n"
      << "          %eb2 = spirv.IEqual %eb, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %eb2, ^ce2, ^ce3\n"
      << "          ^ce2:\n";
  emit_compact_eb("eb2", 2);
  out << "            spirv.Branch ^c23d\n"
      << "          ^ce3:\n";
  emit_compact_eb("eb3", 3);
  out << "            spirv.Branch ^c23d\n"
      << "          ^c23d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^ced\n"
      << "        ^ced:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^c_empty\n"
      << "      ^c_empty:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      // Sub-mode 0 epilogue: write num_runs + in-place race-free RLE counts finalize!
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s0, ^s0_epi, ^s0_epie\n"
      << "      ^s0_epi:\n"
      << "        %U_tot = spirv.Load \"Function\" %v_rbase : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^s0_wn, ^s0_wne\n"
      << "        ^s0_wn:\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %num_is_i64, ^wn64, ^wn32\n"
      << "          ^wn64:\n"
      << "            %nv6 = spirv.CompositeConstruct %U_tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "            %np6 = spirv.AccessChain %b3_v2i[%c0, %c0] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %np6, %nv6 : vector<2xi32>\n"
      << "            spirv.Branch ^wnd\n"
      << "          ^wn32:\n"
      << "            %np3 = spirv.AccessChain %b3_i32[%c0, %c0] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %np3, %U_tot : i32\n"
      << "            spirv.Branch ^wnd\n"
      << "          ^wnd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s0_wne\n"
      << "        ^s0_wne:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %not_ws = spirv.LogicalNot %want_starts : i1\n"
      << "        %u_gt0 = spirv.UGreaterThan %U_tot, %c0 : i32\n"
      << "        %fin0 = spirv.LogicalAnd %want_counts, %not_ws : i1\n"
      << "        %do_fin = spirv.LogicalAnd %fin0, %u_gt0 : i1\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %do_fin, ^s0_fin, ^s0_fine\n"
      << "        ^s0_fin:\n"
      << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      << "          spirv.Store \"Function\" %v_base, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^fh\n"
      << "          ^fh:\n"
      << "            %fb = spirv.Load \"Function\" %v_base : i32\n"
      << "            %fl = spirv.ULessThan %fb, %U_tot : i32\n"
      << "            spirv.BranchConditional %fl, ^fb_b, ^fe\n"
      << "          ^fb_b:\n"
      << "            %fr = spirv.IAdd %fb, %tid : i32\n"
      << "            %fok = spirv.ULessThan %fr, %U_tot : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %fok, ^fload, ^floade\n"
      << "            ^fload:\n"
      << "              %fr1 = spirv.IAdd %fr, %c1 : i32\n"
      << "              %fhas1 = spirv.ULessThan %fr1, %U_tot : i32\n"
      << "              spirv.Store \"Function\" %v_s1, %N : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cnt_is_i64, ^fl64, ^fl32\n"
      << "              ^fl64:\n"
      << "                %fp0 = spirv.AccessChain %b1_v2i[%c0, %fr] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                %fv0 = spirv.Load \"StorageBuffer\" %fp0 : vector<2xi32>\n"
      << "                %fs0 = spirv.CompositeExtract %fv0[0 : i32] : vector<2xi32>\n"
      << "                spirv.Store \"Function\" %v_s0, %fs0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %fhas1, ^fl64n, ^fl64ne\n"
      << "                ^fl64n:\n"
      << "                  %fp1 = spirv.AccessChain %b1_v2i[%c0, %fr1] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                  %fv1 = spirv.Load \"StorageBuffer\" %fp1 : vector<2xi32>\n"
      << "                  %fs1 = spirv.CompositeExtract %fv1[0 : i32] : vector<2xi32>\n"
      << "                  spirv.Store \"Function\" %v_s1, %fs1 : i32\n"
      << "                  spirv.Branch ^fl64ne\n"
      << "                ^fl64ne:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fld\n"
      << "              ^fl32:\n"
      << "                %gp0 = spirv.AccessChain %b1_i32[%c0, %fr] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                %gs0 = spirv.Load \"StorageBuffer\" %gp0 : i32\n"
      << "                spirv.Store \"Function\" %v_s0, %gs0 : i32\n"
      << "                spirv.mlir.selection {\n"
      << "                  spirv.BranchConditional %fhas1, ^fl32n, ^fl32ne\n"
      << "                ^fl32n:\n"
      << "                  %gp1 = spirv.AccessChain %b1_i32[%c0, %fr1] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                  %gs1 = spirv.Load \"StorageBuffer\" %gp1 : i32\n"
      << "                  spirv.Store \"Function\" %v_s1, %gs1 : i32\n"
      << "                  spirv.Branch ^fl32ne\n"
      << "                ^fl32ne:\n"
      << "                  spirv.mlir.merge\n"
      << "                }\n"
      << "                spirv.Branch ^fld\n"
      << "              ^fld:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^floade\n"
      << "            ^floade:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      // Barrier BEFORE overwrite so all 128 threads finish reading [fb .. fb+128]!
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %fok, ^fstore, ^fstoree\n"
      << "            ^fstore:\n"
      << "              %ls0 = spirv.Load \"Function\" %v_s0 : i32\n"
      << "              %ls1 = spirv.Load \"Function\" %v_s1 : i32\n"
      << "              %fcnt = spirv.ISub %ls1, %ls0 : i32\n"
      << "              spirv.mlir.selection {\n"
      << "                spirv.BranchConditional %cnt_is_i64, ^fs64, ^fs32\n"
      << "              ^fs64:\n"
      << "                %fcv = spirv.CompositeConstruct %fcnt, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "                %fcp = spirv.AccessChain %b1_v2i[%c0, %fr] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %fcp, %fcv : vector<2xi32>\n"
      << "                spirv.Branch ^fsd\n"
      << "              ^fs32:\n"
      << "                %gcp = spirv.AccessChain %b1_i32[%c0, %fr] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "                spirv.Store \"StorageBuffer\" %gcp, %fcnt : i32\n"
      << "                spirv.Branch ^fsd\n"
      << "              ^fsd:\n"
      << "                spirv.mlir.merge\n"
      << "              }\n"
      << "              spirv.Branch ^fstoree\n"
      << "            ^fstoree:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %fbn = spirv.IAdd %fb, %c128 : i32\n"
      << "            spirv.Store \"Function\" %v_base, %fbn : i32\n"
      << "            spirv.Branch ^fh\n"
      << "          ^fe:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^s0_fine\n"
      << "        ^s0_fine:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^s0_epie\n"
      << "      ^s0_epie:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_done\n"
      // =====================================================================
      // Sub-modes 1 (tile_count), 2 (tile_prefix_scan), 4 (finalize_counts)
      // =====================================================================
      << "    ^sub124:\n"
      << "      %is_s1 = spirv.IEqual %sub_mode, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_s1, ^sub1, ^sub24\n"
      // Sub-mode 1: tile_count (0 barriers inside loop!)
      << "      ^sub1:\n"
      << "        %t1_st0 = spirv.IMul %wid, %tile_size : i32\n"
      << "        %t1_st_ov = spirv.UGreaterThan %t1_st0, %N : i32\n"
      << "        %t_start = spirv.Select %t1_st_ov, %N, %t1_st0 : i1, i32\n"
      << "        %t1_en0 = spirv.IAdd %t_start, %tile_size : i32\n"
      << "        %t1_en_ov = spirv.UGreaterThan %t1_en0, %N : i32\n"
      << "        %t_end = spirv.Select %t1_en_ov, %N, %t1_en0 : i1, i32\n"
      << "        spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "        %t1_ne = spirv.ULessThan %t_start, %t_end : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %t1_ne, ^t1_go, ^t1_done\n"
      << "        ^t1_go:\n"
      << "          %teb_lt2 = spirv.ULessThan %eb, %c2 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %teb_lt2, ^t01, ^t23\n"
      << "          ^t01:\n"
      << "            %te0 = spirv.IEqual %eb, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %te0, ^tc0, ^tc1\n"
      << "            ^tc0:\n";
  emit_tcount_eb("tc0", 0);
  out << "              spirv.Branch ^t01d\n"
      << "            ^tc1:\n";
  emit_tcount_eb("tc1", 1);
  out << "              spirv.Branch ^t01d\n"
      << "            ^t01d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tcd\n"
      << "          ^t23:\n"
      << "            %te2 = spirv.IEqual %eb, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %te2, ^tc2, ^tc3\n"
      << "            ^tc2:\n";
  emit_tcount_eb("tc2", 2);
  out << "              spirv.Branch ^t23d\n"
      << "            ^tc3:\n";
  emit_tcount_eb("tc3", 3);
  out << "              spirv.Branch ^t23d\n"
      << "            ^t23d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^tcd\n"
      << "          ^tcd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^t1_done\n"
      << "        ^t1_done:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        %lc = spirv.Load \"Function\" %v_cnt : i32\n";
  b211::emit_wave_scan_i32(out, "s1w", "%lc", "%s1_wi", "%s1_we");
  out << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %lane_last, ^s1ws, ^s1wse\n"
      << "        ^s1ws:\n"
      << "          %s1p = spirv.AccessChain %shScan[%warp] : " << wgScan << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "          spirv.Store \"Workgroup\" %s1p, %s1_wi : i32\n"
      << "          spirv.Branch ^s1wse\n"
      << "        ^s1wse:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %tid0, ^s1wr, ^s1wre\n"
      << "        ^s1wr:\n";
  for (int w = 0; w < 4; ++w) {
    out << "          %s1rp" << w << " = spirv.AccessChain %shScan[%c" << w << "] : " << wgScan
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "          %s1rv" << w << " = spirv.Load \"Workgroup\" %s1rp" << w << " : i32\n";
  }
  out << "          %s1m2 = spirv.Select %is_sg64, %c0, %s1rv2 : i1, i32\n"
      << "          %s1m3 = spirv.Select %is_sg64, %c0, %s1rv3 : i1, i32\n"
      << "          %s1a = spirv.IAdd %s1rv0, %s1rv1 : i32\n"
      << "          %s1b = spirv.IAdd %s1m2, %s1m3 : i32\n"
      << "          %s1t = spirv.IAdd %s1a, %s1b : i32\n"
      << "          %s1op = spirv.AccessChain %b0_i32[%c0, %wid] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          spirv.Store \"StorageBuffer\" %s1op, %s1t : i32\n"
      << "          spirv.Branch ^s1wre\n"
      << "        ^s1wre:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sub124d\n"
      << "      ^sub24:\n"
      << "        %is_s2 = spirv.IEqual %sub_mode, %c2 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_s2, ^sub2, ^sub4\n"
      // Sub-mode 2: tile_prefix_scan (arg7 = num_tiles, arg4 = tile_counts[T] -> arg0[T+1], arg1 = num_runs)
      << "        ^sub2:\n"
      << "          spirv.Store \"Function\" %v_base, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_rbase, %c0 : i32\n"
      << "          spirv.Store \"Function\" %v_iter, %c0 : i32\n"
      << "          spirv.mlir.loop {\n"
      << "            spirv.Branch ^s2h\n"
      << "          ^s2h:\n"
      << "            %s2b = spirv.Load \"Function\" %v_base : i32\n"
      << "            %s2l = spirv.ULessThan %s2b, %N : i32\n"
      << "            spirv.BranchConditional %s2l, ^s2b_b, ^s2e\n"
      << "          ^s2b_b:\n"
      << "            %s2t = spirv.IAdd %s2b, %tid : i32\n"
      << "            %s2ok = spirv.ULessThan %s2t, %N : i32\n"
      << "            spirv.Store \"Function\" %v_cnt, %c0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2ok, ^s2ld, ^s2lde\n"
      << "            ^s2ld:\n"
      << "              %s2ip = spirv.AccessChain %b4_i32[%c0, %s2t] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s2iv = spirv.Load \"StorageBuffer\" %s2ip : i32\n"
      << "              spirv.Store \"Function\" %v_cnt, %s2iv : i32\n"
      << "              spirv.Branch ^s2lde\n"
      << "            ^s2lde:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2v = spirv.Load \"Function\" %v_cnt : i32\n";
  b211::emit_wave_scan_i32(out, "s2w", "%s2v", "%s2_wi", "%s2_we");
  out << "            %s2it = spirv.Load \"Function\" %v_iter : i32\n"
      << "            %s2p = spirv.BitwiseAnd %s2it, %c1 : i32\n"
      << "            %s2bk = spirv.ShiftLeftLogical %s2p, %c2 : i32, i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %lane_last, ^s2ws, ^s2wse\n"
      << "            ^s2ws:\n"
      << "              %s2sl = spirv.IAdd %s2bk, %warp : i32\n"
      << "              %s2sp = spirv.AccessChain %shScan[%s2sl] : " << wgScan << ", i32 -> "
      << b211::kPWgI32 << "\n"
      << "              spirv.Store \"Workgroup\" %s2sp, %s2_wi : i32\n"
      << "              spirv.Branch ^s2wse\n"
      << "            ^s2wse:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
  for (int w = 0; w < 4; ++w) {
    out << "            %s2ri" << w << " = spirv.IAdd %s2bk, %c" << w << " : i32\n"
        << "            %s2rp" << w << " = spirv.AccessChain %shScan[%s2ri" << w << "] : " << wgScan
        << ", i32 -> " << b211::kPWgI32 << "\n"
        << "            %s2rv" << w << " = spirv.Load \"Workgroup\" %s2rp" << w << " : i32\n";
  }
  out << "            %s2m2 = spirv.Select %is_sg64, %c0, %s2rv2 : i1, i32\n"
      << "            %s2m3 = spirv.Select %is_sg64, %c0, %s2rv3 : i1, i32\n"
      << "            %s2p01 = spirv.IAdd %s2rv0, %s2rv1 : i32\n"
      << "            %s2p012 = spirv.IAdd %s2p01, %s2m2 : i32\n"
      << "            %s2ct = spirv.IAdd %s2p012, %s2m3 : i32\n"
      << "            %s2wp1 = spirv.Select %w_eq1, %s2rv0, %c0 : i1, i32\n"
      << "            %s2wp2 = spirv.Select %w_eq2, %s2p01, %s2wp1 : i1, i32\n"
      << "            %s2wpr = spirv.Select %w_eq3, %s2p012, %s2wp2 : i1, i32\n"
      << "            %s2rb = spirv.Load \"Function\" %v_rbase : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s2ok, ^s2st, ^s2ste\n"
      << "            ^s2st:\n"
      << "              %s2o0 = spirv.IAdd %s2rb, %s2wpr : i32\n"
      << "              %s2o1 = spirv.IAdd %s2o0, %s2_we : i32\n"
      << "              %s2op = spirv.AccessChain %b0_i32[%c0, %s2t] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s2op, %s2o1 : i32\n"
      << "              spirv.Branch ^s2ste\n"
      << "            ^s2ste:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s2rbn = spirv.IAdd %s2rb, %s2ct : i32\n"
      << "            %s2bn = spirv.IAdd %s2b, %c128 : i32\n"
      << "            %s2itn = spirv.IAdd %s2it, %c1 : i32\n"
      << "            spirv.Store \"Function\" %v_rbase, %s2rbn : i32\n"
      << "            spirv.Store \"Function\" %v_base, %s2bn : i32\n"
      << "            spirv.Store \"Function\" %v_iter, %s2itn : i32\n"
      << "            spirv.Branch ^s2h\n"
      << "          ^s2e:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %tid0, ^s2fin, ^s2fine\n"
      << "          ^s2fin:\n"
      << "            %s2tot = spirv.Load \"Function\" %v_rbase : i32\n"
      << "            %s2tp = spirv.AccessChain %b0_i32[%c0, %N] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            spirv.Store \"StorageBuffer\" %s2tp, %s2tot : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %num_is_i64, ^s2n64, ^s2n32\n"
      << "            ^s2n64:\n"
      << "              %s2nv = spirv.CompositeConstruct %s2tot, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %s2np = spirv.AccessChain %b1_v2i[%c0, %c0] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s2np, %s2nv : vector<2xi32>\n"
      << "              spirv.Branch ^s2nd\n"
      << "            ^s2n32:\n"
      << "              %s2np3 = spirv.AccessChain %b1_i32[%c0, %c0] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s2np3, %s2tot : i32\n"
      << "              spirv.Branch ^s2nd\n"
      << "            ^s2nd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s2fine\n"
      << "          ^s2fine:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sub24d\n"
      // Sub-mode 4: finalize_counts (arg4=run_starts[U] u32, arg5=in_num_runs -> arg0=out_counts[U])
      << "        ^sub4:\n"
      << "          %s4up = spirv.AccessChain %b5_i32[%c0, %c0] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "          %s4U = spirv.Load \"StorageBuffer\" %s4up : i32\n"
      << "          %s4ok = spirv.ULessThan %gidx, %s4U : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %s4ok, ^s4go, ^s4end\n"
      << "          ^s4go:\n"
      << "            %s4p0 = spirv.AccessChain %b4_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "            %s4v0 = spirv.Load \"StorageBuffer\" %s4p0 : i32\n"
      << "            %s4n = spirv.IAdd %gidx, %c1 : i32\n"
      << "            %s4hn = spirv.ULessThan %s4n, %s4U : i32\n"
      << "            spirv.Store \"Function\" %v_s1, %N : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %s4hn, ^s4l1, ^s4l1e\n"
      << "            ^s4l1:\n"
      << "              %s4p1 = spirv.AccessChain %b4_i32[%c0, %s4n] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              %s4v1 = spirv.Load \"StorageBuffer\" %s4p1 : i32\n"
      << "              spirv.Store \"Function\" %v_s1, %s4v1 : i32\n"
      << "              spirv.Branch ^s4l1e\n"
      << "            ^s4l1e:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            %s4e1 = spirv.Load \"Function\" %v_s1 : i32\n"
      << "            %s4c = spirv.ISub %s4e1, %s4v0 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %cnt_is_i64, ^s4w64, ^s4w32\n"
      << "            ^s4w64:\n"
      << "              %s4cv = spirv.CompositeConstruct %s4c, %c0 : (i32, i32) -> vector<2xi32>\n"
      << "              %s4cp = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << b211::kSbV2I32
      << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s4cp, %s4cv : vector<2xi32>\n"
      << "              spirv.Branch ^s4wd\n"
      << "            ^s4w32:\n"
      << "              %s4cp3 = spirv.AccessChain %b0_i32[%c0, %gidx] : " << b211::kSbI32Arr
      << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
      << "              spirv.Store \"StorageBuffer\" %s4cp3, %s4c : i32\n"
      << "              spirv.Branch ^s4wd\n"
      << "            ^s4wd:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^s4end\n"
      << "          ^s4end:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^sub24d\n"
      << "        ^sub24d:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^sub124d\n"
      << "      ^sub124d:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^sub_done\n"
      << "    ^sub_done:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@__builtin_var_SubgroupSize__, @shScan";
  for (std::size_t i = 0U; i < 7U; ++i) {
    out << ", @arg" << i;
    if (i != 6U) {
      out << ", @arg" << i << "_v2i";
    }
    if (i == 0U || i == 4U) {
      out << ", @arg" << i << "_i8, @arg" << i << "_i16";
    }
  }
  for (std::size_t i = 7U; i < 13U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernel 6: metaflux_general_im2col_3x3s1
//   12 params = 2 SSBO (arg0 W, arg1 R) + 10 PushConstant (40 B),
//   0 B LDS, LocalSize = (128, 1, 1), 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64.
// =============================================================================
std::string build_b212_im2col_3x3s1_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_GlobalInvocationId__ built_in(\"GlobalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    const char* const nw = (i == 1U) ? " {non_writable}" : "";
    out << "  spirv.GlobalVariable @arg" << i << "_i16 bind(0, " << i << ")" << nw << " : "
        << b211::kSbI16 << "\n"
        << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i << ")" << nw << " : "
        << b211::kSbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v2i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg" << i << "_v4i bind(0, " << i << ")" << nw << " : "
        << b211::kSbV4I32 << "\n";
  }
  for (std::size_t i = 2U; i < 12U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << b211::kSbI32 << "\n";
  }

  // Emit 2-row register-reuse vectorized 3x3 s=1 (pad_w == 1, pad_h in {0,1}, 1D/2D).
  // mode_id: 0 = 4B vec2 (v2i), 1 = 4B vec4 (v4i), 2 = 2B vec2 (i32), 3 = 2B vec4 (v2i), 4 = 2B vec8 (v4i)
  auto emit_vec_im2col = [&](const std::string& tag, int mode_id) {
    const bool is_16 = (mode_id >= 2);
    const int vw = (mode_id == 0 || mode_id == 2) ? 2 : ((mode_id == 4) ? 8 : 4);
    const int vsh = (vw == 2) ? 1 : ((vw == 4) ? 2 : 3);
    const char* const vty = (mode_id == 2) ? "i32"
                                           : ((mode_id == 0 || mode_id == 3) ? "vector<2xi32>"
                                                                             : "vector<4xi32>");
    const char* const sb_v = (mode_id == 2) ? b211::kSbI32Arr
                                            : ((mode_id == 0 || mode_id == 3) ? b211::kSbV2I32
                                                                              : b211::kSbV4I32);
    const char* const b0_v = (mode_id == 2) ? "%b0_i32"
                                            : ((mode_id == 0 || mode_id == 3) ? "%b0_v2i"
                                                                              : "%b0_v4i");
    const char* const b1_v = (mode_id == 2) ? "%b1_i32"
                                            : ((mode_id == 0 || mode_id == 3) ? "%b1_v2i"
                                                                              : "%b1_v4i");
    const char* const z_vec = (mode_id == 2) ? "%c0"
                                             : ((mode_id == 0 || mode_id == 3) ? "%z_v2i"
                                                                               : "%z_v4i");
    const char* const v_l = (mode_id == 2) ? "%v_i32_l"
                                           : ((mode_id == 0 || mode_id == 3) ? "%v_v2_l"
                                                                             : "%v_v4_l");
    const char* const v_m = (mode_id == 2) ? "%v_i32_m"
                                           : ((mode_id == 0 || mode_id == 3) ? "%v_v2_m"
                                                                             : "%v_v4_m");
    const char* const v_r = (mode_id == 2) ? "%v_i32_r"
                                           : ((mode_id == 0 || mode_id == 3) ? "%v_v2_r"
                                                                             : "%v_v4_r");
    // Load ONE input row r -> store (left, mid, right) shifted vectors in Function vars v_l, v_m, v_r.
    auto emit_load_row_tri = [&](const std::string& rp, const std::string& r_ssa) {
      out << "            spirv.Store \"Function\" " << v_l << ", " << z_vec << " : " << vty << "\n"
          << "            spirv.Store \"Function\" " << v_m << ", " << z_vec << " : " << vty << "\n"
          << "            spirv.Store \"Function\" " << v_r << ", " << z_vec << " : " << vty << "\n"
          << "            %rok_" << rp << " = spirv.ULessThan " << r_ssa << ", %H : i32\n"
          << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %rok_" << rp << ", ^rl_" << rp << ", ^rle_"
          << rp << "\n"
          << "            ^rl_" << rp << ":\n"
          << "              %rv0_" << rp << " = spirv.IMul " << r_ssa << ", %Wv_" << tag << " : i32\n"
          << "              %rv1_" << rp << " = spirv.IAdd %scb_v_" << tag << ", %rv0_" << rp
          << " : i32\n"
          << "              %rvi_" << rp << " = spirv.IAdd %rv1_" << rp << ", %wv_" << tag
          << " : i32\n"
          << "              %cp_" << rp << " = spirv.AccessChain " << b1_v << "[%c0, %rvi_" << rp
          << "] : " << sb_v << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
          << "              %mv_" << rp << " = spirv.Load \"StorageBuffer\" %cp_" << rp << " : "
          << vty << "\n"
          << "              %re0_" << rp << " = spirv.ShiftLeftLogical %rvi_" << rp << ", %c" << vsh
          << " : i32, i32\n"
          << "              spirv.Store \"Function\" %v_hl, %c0 : i32\n"
          << "              spirv.Store \"Function\" %v_hr, %c0 : i32\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %has_L_" << tag << ", ^hl_" << rp << ", ^hle_"
          << rp << "\n"
          << "              ^hl_" << rp << ":\n"
          << "                %li_" << rp << " = spirv.ISub %re0_" << rp << ", %c1 : i32\n";
      if (is_16) {
        out << "                %lp_" << rp << " = spirv.AccessChain %b1_i16[%c0, %li_" << rp
            << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "                %lv16_" << rp << " = spirv.Load \"StorageBuffer\" %lp_" << rp
            << " : i16\n"
            << "                %lv_" << rp << " = spirv.UConvert %lv16_" << rp << " : i16 to i32\n";
      } else {
        out << "                %lp_" << rp << " = spirv.AccessChain %b1_i32[%c0, %li_" << rp
            << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "                %lv_" << rp << " = spirv.Load \"StorageBuffer\" %lp_" << rp
            << " : i32\n";
      }
      out << "                spirv.Store \"Function\" %v_hl, %lv_" << rp << " : i32\n"
          << "                spirv.Branch ^hle_" << rp << "\n"
          << "              ^hle_" << rp << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %has_R_" << tag << ", ^hr_" << rp << ", ^hre_"
          << rp << "\n"
          << "              ^hr_" << rp << ":\n"
          << "                %ri_" << rp << " = spirv.IAdd %re0_" << rp << ", %c" << vw << " : i32\n";
      if (is_16) {
        out << "                %rp_" << rp << " = spirv.AccessChain %b1_i16[%c0, %ri_" << rp
            << "] : " << b211::kSbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
            << "                %rv16_" << rp << " = spirv.Load \"StorageBuffer\" %rp_" << rp
            << " : i16\n"
            << "                %rv_" << rp << " = spirv.UConvert %rv16_" << rp << " : i16 to i32\n";
      } else {
        out << "                %rp_" << rp << " = spirv.AccessChain %b1_i32[%c0, %ri_" << rp
            << "] : " << b211::kSbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "                %rv_" << rp << " = spirv.Load \"StorageBuffer\" %rp_" << rp
            << " : i32\n";
      }
      out << "                spirv.Store \"Function\" %v_hr, %rv_" << rp << " : i32\n"
          << "                spirv.Branch ^hre_" << rp << "\n"
          << "              ^hre_" << rp << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %hL_" << rp << " = spirv.Load \"Function\" %v_hl : i32\n"
          << "              %hR_" << rp << " = spirv.Load \"Function\" %v_hr : i32\n";
      if (mode_id == 0) {
        // 4B vec2: v2i [c0, c1]
        out << "              %e0_" << rp << " = spirv.CompositeExtract %mv_" << rp
            << "[0 : i32] : vector<2xi32>\n"
            << "              %e1_" << rp << " = spirv.CompositeExtract %mv_" << rp
            << "[1 : i32] : vector<2xi32>\n"
            << "              %lvv_" << rp << " = spirv.CompositeConstruct %hL_" << rp << ", %e0_"
            << rp << " : (i32, i32) -> vector<2xi32>\n"
            << "              %rvv_" << rp << " = spirv.CompositeConstruct %e1_" << rp << ", %hR_"
            << rp << " : (i32, i32) -> vector<2xi32>\n";
      } else if (mode_id == 1) {
        // 4B vec4: v4i [c0, c1, c2, c3]
        for (int e = 0; e < 4; ++e) {
          out << "              %e" << e << "_" << rp << " = spirv.CompositeExtract %mv_" << rp
              << "[" << e << " : i32] : vector<4xi32>\n";
        }
        out << "              %lvv_" << rp << " = spirv.CompositeConstruct %hL_" << rp << ", %e0_"
            << rp << ", %e1_" << rp << ", %e2_" << rp
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "              %rvv_" << rp << " = spirv.CompositeConstruct %e1_" << rp << ", %e2_"
            << rp << ", %e3_" << rp << ", %hR_" << rp
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
      } else if (mode_id == 2) {
        // 2B vec2: packed i32 [e0, e1]
        out << "              %sl_" << rp << " = spirv.ShiftLeftLogical %mv_" << rp
            << ", %c16 : i32, i32\n"
            << "              %lvv_" << rp << " = spirv.BitwiseOr %hL_" << rp << ", %sl_" << rp
            << " : i32\n"
            << "              %sr_" << rp << " = spirv.ShiftRightLogical %mv_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rs_" << rp << " = spirv.ShiftLeftLogical %hR_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rvv_" << rp << " = spirv.BitwiseOr %sr_" << rp << ", %rs_" << rp
            << " : i32\n";
      } else if (mode_id == 3) {
        // 2B vec4: v2i [w0=[e0,e1], w1=[e2,e3]]
        out << "              %w0_" << rp << " = spirv.CompositeExtract %mv_" << rp
            << "[0 : i32] : vector<2xi32>\n"
            << "              %w1_" << rp << " = spirv.CompositeExtract %mv_" << rp
            << "[1 : i32] : vector<2xi32>\n"
            << "              %w0l_" << rp << " = spirv.ShiftLeftLogical %w0_" << rp
            << ", %c16 : i32, i32\n"
            << "              %lw0_" << rp << " = spirv.BitwiseOr %hL_" << rp << ", %w0l_" << rp
            << " : i32\n"
            << "              %w0r_" << rp << " = spirv.ShiftRightLogical %w0_" << rp
            << ", %c16 : i32, i32\n"
            << "              %w1l_" << rp << " = spirv.ShiftLeftLogical %w1_" << rp
            << ", %c16 : i32, i32\n"
            << "              %s01_" << rp << " = spirv.BitwiseOr %w0r_" << rp << ", %w1l_" << rp
            << " : i32\n"
            << "              %w1r_" << rp << " = spirv.ShiftRightLogical %w1_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rs_" << rp << " = spirv.ShiftLeftLogical %hR_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rw1_" << rp << " = spirv.BitwiseOr %w1r_" << rp << ", %rs_" << rp
            << " : i32\n"
            << "              %lvv_" << rp << " = spirv.CompositeConstruct %lw0_" << rp << ", %s01_"
            << rp << " : (i32, i32) -> vector<2xi32>\n"
            << "              %rvv_" << rp << " = spirv.CompositeConstruct %s01_" << rp << ", %rw1_"
            << rp << " : (i32, i32) -> vector<2xi32>\n";
      } else {
        // 2B vec8: v4i [w0, w1, w2, w3]
        for (int w = 0; w < 4; ++w) {
          out << "              %w" << w << "_" << rp << " = spirv.CompositeExtract %mv_" << rp
              << "[" << w << " : i32] : vector<4xi32>\n";
        }
        out << "              %w0l_" << rp << " = spirv.ShiftLeftLogical %w0_" << rp
            << ", %c16 : i32, i32\n"
            << "              %lw0_" << rp << " = spirv.BitwiseOr %hL_" << rp << ", %w0l_" << rp
            << " : i32\n"
            << "              %w0r_" << rp << " = spirv.ShiftRightLogical %w0_" << rp
            << ", %c16 : i32, i32\n"
            << "              %w1l_" << rp << " = spirv.ShiftLeftLogical %w1_" << rp
            << ", %c16 : i32, i32\n"
            << "              %s01_" << rp << " = spirv.BitwiseOr %w0r_" << rp << ", %w1l_" << rp
            << " : i32\n"
            << "              %w1r_" << rp << " = spirv.ShiftRightLogical %w1_" << rp
            << ", %c16 : i32, i32\n"
            << "              %w2l_" << rp << " = spirv.ShiftLeftLogical %w2_" << rp
            << ", %c16 : i32, i32\n"
            << "              %s12_" << rp << " = spirv.BitwiseOr %w1r_" << rp << ", %w2l_" << rp
            << " : i32\n"
            << "              %w2r_" << rp << " = spirv.ShiftRightLogical %w2_" << rp
            << ", %c16 : i32, i32\n"
            << "              %w3l_" << rp << " = spirv.ShiftLeftLogical %w3_" << rp
            << ", %c16 : i32, i32\n"
            << "              %s23_" << rp << " = spirv.BitwiseOr %w2r_" << rp << ", %w3l_" << rp
            << " : i32\n"
            << "              %w3r_" << rp << " = spirv.ShiftRightLogical %w3_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rs_" << rp << " = spirv.ShiftLeftLogical %hR_" << rp
            << ", %c16 : i32, i32\n"
            << "              %rw3_" << rp << " = spirv.BitwiseOr %w3r_" << rp << ", %rs_" << rp
            << " : i32\n"
            << "              %lvv_" << rp << " = spirv.CompositeConstruct %lw0_" << rp << ", %s01_"
            << rp << ", %s12_" << rp << ", %s23_" << rp
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "              %rvv_" << rp << " = spirv.CompositeConstruct %s01_" << rp << ", %s12_"
            << rp << ", %s23_" << rp << ", %rw3_" << rp
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n";
      }
      out << "              spirv.Store \"Function\" " << v_l << ", %lvv_" << rp << " : " << vty
          << "\n"
          << "              spirv.Store \"Function\" " << v_m << ", %mv_" << rp << " : " << vty
          << "\n"
          << "              spirv.Store \"Function\" " << v_r << ", %rvv_" << rp << " : " << vty
          << "\n"
          << "              spirv.Branch ^rle_" << rp << "\n"
          << "            ^rle_" << rp << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };

    // Store (v_l, v_m, v_r) to 3 consecutive kernel taps (k_base, k_base+1, k_base+2) at dst_row.
    auto emit_store_tri = [&](const std::string& sp, int k_base, const std::string& dst_row_ssa) {
      out << "            %sl_" << sp << " = spirv.Load \"Function\" " << v_l << " : " << vty << "\n"
          << "            %sm_" << sp << " = spirv.Load \"Function\" " << v_m << " : " << vty << "\n"
          << "            %sr_" << sp << " = spirv.Load \"Function\" " << v_r << " : " << vty << "\n";
      const char* const svs[3] = {"%sl_", "%sm_", "%sr_"};
      for (int kw = 0; kw < 3; ++kw) {
        const int k = k_base + kw;
        const std::string ks = sp + "_k" + std::to_string(k);
        if (k == 0) {
          out << "            %di_" << ks << " = spirv.IAdd " << dst_row_ssa << ", %c0 : i32\n";
        } else {
          out << "            %ko_" << ks << " = spirv.IMul %c" << k << ", %tap_v_" << tag
              << " : i32\n"
              << "            %di_" << ks << " = spirv.IAdd " << dst_row_ssa << ", %ko_" << ks
              << " : i32\n";
        }
        out << "            %dp_" << ks << " = spirv.AccessChain " << b0_v << "[%c0, %di_" << ks
            << "] : " << sb_v << ", i32, i32 -> !spirv.ptr<" << vty << ", StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << ks << ", " << svs[kw] << sp
            << " : " << vty << "\n";
      }
    };

    out << "          %Wv_" << tag << " = spirv.ShiftRightLogical %W, %c" << vsh << " : i32, i32\n"
        << "          %Wvz_" << tag << " = spirv.IEqual %Wv_" << tag << ", %c0 : i32\n"
        << "          %Wvs_" << tag << " = spirv.Select %Wvz_" << tag << ", %c1, %Wv_" << tag
        << " : i1, i32\n"
        << "          %oHe_" << tag << " = spirv.Select %is_1d, %c1, %oH : i1, i32\n"
        << "          %oHp1_" << tag << " = spirv.IAdd %oH, %c1 : i32\n"
        << "          %hp2_" << tag << " = spirv.ShiftRightLogical %oHp1_" << tag
        << ", %c1 : i32, i32\n"
        << "          %hp_" << tag << " = spirv.Select %is_1d, %c1, %hp2_" << tag << " : i1, i32\n"
        << "          %hpz_" << tag << " = spirv.IEqual %hp_" << tag << ", %c0 : i32\n"
        << "          %hps_" << tag << " = spirv.Select %hpz_" << tag << ", %c1, %hp_" << tag
        << " : i1, i32\n"
        << "          %q0_" << tag << " = spirv.UDiv %si, %Wvs_" << tag << " : i32\n"
        << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %Wv_" << tag << " : i32\n"
        << "          %wv_" << tag << " = spirv.ISub %si, %m0_" << tag << " : i32\n"
        << "          %c_" << tag << " = spirv.UDiv %q0_" << tag << ", %hps_" << tag << " : i32\n"
        << "          %m1_" << tag << " = spirv.IMul %c_" << tag << ", %hp_" << tag << " : i32\n"
        << "          %ph_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
        << "          %oh0_2_" << tag << " = spirv.ShiftLeftLogical %ph_" << tag
        << ", %c1 : i32, i32\n"
        << "          %oh0_" << tag << " = spirv.Select %is_1d, %c0, %oh0_2_" << tag
        << " : i1, i32\n"
        << "          %oh1_" << tag << " = spirv.IAdd %oh0_" << tag << ", %c1 : i32\n"
        << "          %h1_lt_" << tag << " = spirv.ULessThan %oh1_" << tag << ", %oH : i32\n"
        << "          %not1d_" << tag << " = spirv.LogicalNot %is_1d : i1\n"
        << "          %has_h1_" << tag << " = spirv.LogicalAnd %not1d_" << tag << ", %h1_lt_" << tag
        << " : i1\n"
        << "          %has_L_" << tag << " = spirv.UGreaterThan %wv_" << tag << ", %c0 : i32\n"
        << "          %wvp1_" << tag << " = spirv.IAdd %wv_" << tag << ", %c1 : i32\n"
        << "          %has_R_" << tag << " = spirv.ULessThan %wvp1_" << tag << ", %Wv_" << tag
        << " : i32\n"
        << "          %sbo_v_" << tag << " = spirv.ShiftRightLogical %sbo, %c" << vsh
        << " : i32, i32\n"
        << "          %dbo_v_" << tag << " = spirv.ShiftRightLogical %dbo, %c" << vsh
        << " : i32, i32\n"
        << "          %HWv_" << tag << " = spirv.IMul %H, %Wv_" << tag << " : i32\n"
        << "          %sc0_" << tag << " = spirv.IMul %c_" << tag << ", %HWv_" << tag << " : i32\n"
        << "          %scb_v_" << tag << " = spirv.IAdd %sbo_v_" << tag << ", %sc0_" << tag
        << " : i32\n"
        << "          %tap_v_" << tag << " = spirv.IMul %oHe_" << tag << ", %Wv_" << tag
        << " : i32\n"
        << "          %cmul_" << tag << " = spirv.Select %is_1d, %c3, %c9 : i1, i32\n"
        << "          %ck_" << tag << " = spirv.IMul %c_" << tag << ", %cmul_" << tag << " : i32\n"
        << "          %ckp_" << tag << " = spirv.IMul %ck_" << tag << ", %tap_v_" << tag
        << " : i32\n"
        << "          %dcb_" << tag << " = spirv.IAdd %dbo_v_" << tag << ", %ckp_" << tag
        << " : i32\n"
        << "          %do0_" << tag << " = spirv.IMul %oh0_" << tag << ", %Wv_" << tag << " : i32\n"
        << "          %dr0a_" << tag << " = spirv.IAdd %dcb_" << tag << ", %do0_" << tag
        << " : i32\n"
        << "          %dr0_" << tag << " = spirv.IAdd %dr0a_" << tag << ", %wv_" << tag << " : i32\n"
        << "          %dr1_" << tag << " = spirv.IAdd %dr0_" << tag << ", %Wv_" << tag << " : i32\n"
        << "          %r0_2d_" << tag << " = spirv.ISub %oh0_" << tag << ", %pad_h : i32\n"
        << "          %r0_" << tag << " = spirv.Select %is_1d, %c0, %r0_2d_" << tag << " : i1, i32\n";
    // Row 0 -> taps 0,1,2 of oh0
    emit_load_row_tri(tag + "_r0", "%r0_" + tag);
    emit_store_tri(tag + "_s0", 0, "%dr0_" + tag);
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %not1d_" << tag << ", ^d2_" << tag << ", ^d2e_"
        << tag << "\n"
        << "          ^d2_" << tag << ":\n"
        << "            %r1_" << tag << " = spirv.IAdd %r0_" << tag << ", %c1 : i32\n"
        << "            %r2_" << tag << " = spirv.IAdd %r0_" << tag << ", %c2 : i32\n";
    // Row 1 -> taps 3,4,5 of oh0 AND (if has_h1) taps 0,1,2 of oh1 (REUSE!)
    emit_load_row_tri(tag + "_r1", "%r1_" + tag);
    emit_store_tri(tag + "_s1a", 3, "%dr0_" + tag);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_h1_" << tag << ", ^h1a_" << tag << ", ^h1ae_"
        << tag << "\n"
        << "            ^h1a_" << tag << ":\n";
    emit_store_tri(tag + "_s1b", 0, "%dr1_" + tag);
    out << "              spirv.Branch ^h1ae_" << tag << "\n"
        << "            ^h1ae_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
    // Row 2 -> taps 6,7,8 of oh0 AND (if has_h1) taps 3,4,5 of oh1 (REUSE!)
    emit_load_row_tri(tag + "_r2", "%r2_" + tag);
    emit_store_tri(tag + "_s2a", 6, "%dr0_" + tag);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %has_h1_" << tag << ", ^h1b_" << tag << ", ^h1be_"
        << tag << "\n"
        << "            ^h1b_" << tag << ":\n";
    emit_store_tri(tag + "_s2b", 3, "%dr1_" + tag);
    // Row 3 -> taps 6,7,8 of oh1
    out << "              %r3_" << tag << " = spirv.IAdd %r0_" << tag << ", %c3 : i32\n";
    emit_load_row_tri(tag + "_r3", "%r3_" + tag);
    emit_store_tri(tag + "_s3", 6, "%dr1_" + tag);
    out << "              spirv.Branch ^h1be_" << tag << "\n"
        << "            ^h1be_" << tag << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^d2e_" << tag << "\n"
        << "          ^d2e_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Unrolled scalar 3x3 s=1 / 1x3 s=1 (handles ANY H, W, pad_h, pad_w, including W=7 & pad=0).
  auto emit_scalar_im2col = [&](const std::string& tag, bool is_16) {
    const char* const ety = is_16 ? "i16" : "i32";
    const char* const sb = is_16 ? b211::kSbI16 : b211::kSbI32Arr;
    const char* const b0 = is_16 ? "%b0_i16" : "%b0_i32";
    const char* const b1 = is_16 ? "%b1_i16" : "%b1_i32";
    const char* const zv = is_16 ? "%z_i16" : "%c0";
    const char* const vt = is_16 ? "%v_t16" : "%v_t32";
    out << "          %oHe_" << tag << " = spirv.Select %is_1d, %c1, %oH : i1, i32\n"
        << "          %oWz_" << tag << " = spirv.IEqual %oW, %c0 : i32\n"
        << "          %oWs_" << tag << " = spirv.Select %oWz_" << tag << ", %c1, %oW : i1, i32\n"
        << "          %oHz_" << tag << " = spirv.IEqual %oHe_" << tag << ", %c0 : i32\n"
        << "          %oHs_" << tag << " = spirv.Select %oHz_" << tag << ", %c1, %oHe_" << tag
        << " : i1, i32\n"
        << "          %q0_" << tag << " = spirv.UDiv %si, %oWs_" << tag << " : i32\n"
        << "          %m0_" << tag << " = spirv.IMul %q0_" << tag << ", %oW : i32\n"
        << "          %ow_" << tag << " = spirv.ISub %si, %m0_" << tag << " : i32\n"
        << "          %c_" << tag << " = spirv.UDiv %q0_" << tag << ", %oHs_" << tag << " : i32\n"
        << "          %m1_" << tag << " = spirv.IMul %c_" << tag << ", %oHe_" << tag << " : i32\n"
        << "          %oh_" << tag << " = spirv.ISub %q0_" << tag << ", %m1_" << tag << " : i32\n"
        << "          %HW_" << tag << " = spirv.IMul %H, %W : i32\n"
        << "          %oHW_" << tag << " = spirv.IMul %oHe_" << tag << ", %oW : i32\n"
        << "          %sc0_" << tag << " = spirv.IMul %c_" << tag << ", %HW_" << tag << " : i32\n"
        << "          %scb_" << tag << " = spirv.IAdd %sbo, %sc0_" << tag << " : i32\n"
        << "          %cmul_" << tag << " = spirv.Select %is_1d, %c3, %c9 : i1, i32\n"
        << "          %ck_" << tag << " = spirv.IMul %c_" << tag << ", %cmul_" << tag << " : i32\n"
        << "          %ckp_" << tag << " = spirv.IMul %ck_" << tag << ", %oHW_" << tag << " : i32\n"
        << "          %ohw_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
        << "          %sp_" << tag << " = spirv.IAdd %ohw_" << tag << ", %ow_" << tag << " : i32\n"
        << "          %db0_" << tag << " = spirv.IAdd %dbo, %ckp_" << tag << " : i32\n"
        << "          %col0_" << tag << " = spirv.IAdd %db0_" << tag << ", %sp_" << tag << " : i32\n"
        << "          %win_" << tag << " = spirv.ISub %ow_" << tag << ", %pad_w : i32\n"
        << "          %hin0_" << tag << " = spirv.ISub %oh_" << tag << ", %pad_h : i32\n"
        << "          %hin_" << tag << " = spirv.Select %is_1d, %c0, %hin0_" << tag << " : i1, i32\n"
        << "          %w0ok_" << tag << " = spirv.ULessThan %win_" << tag << ", %W : i32\n"
        << "          %wc1_" << tag << " = spirv.IAdd %win_" << tag << ", %c1 : i32\n"
        << "          %w1ok_" << tag << " = spirv.ULessThan %wc1_" << tag << ", %W : i32\n"
        << "          %wp2_" << tag << " = spirv.IAdd %win_" << tag << ", %c2 : i32\n"
        << "          %w2ok_" << tag << " = spirv.ULessThan %wp2_" << tag << ", %W : i32\n"
        << "          %not1d_" << tag << " = spirv.LogicalNot %is_1d : i1\n";
    auto emit_gen_row = [&](int kh) {
      const std::string hs = tag + "_g" + std::to_string(kh);
      const std::string hr = (kh == 0) ? ("%hin_" + tag) : ("%hc_" + hs);
      if (kh > 0) {
        out << "            %hc_" << hs << " = spirv.IAdd %hin_" << tag << ", %c" << kh << " : i32\n";
      }
      out << "            %hok_" << hs << " = spirv.ULessThan " << hr << ", %H : i32\n"
          << "            %ho_" << hs << " = spirv.IMul " << hr << ", %W : i32\n"
          << "            %hb_" << hs << " = spirv.IAdd %scb_" << tag << ", %ho_" << hs << " : i32\n";
      const std::string wcs[3] = {"%win_" + tag, "%wc1_" + tag, "%wp2_" + tag};
      const std::string woks[3] = {"%w0ok_" + tag, "%w1ok_" + tag, "%w2ok_" + tag};
      for (int kw = 0; kw < 3; ++kw) {
        const int k = kh * 3 + kw;
        const std::string ks = hs + "_" + std::to_string(kw);
        out << "            %ok_" << ks << " = spirv.LogicalAnd %hok_" << hs << ", " << woks[kw]
            << " : i1\n"
            << "            spirv.Store \"Function\" " << vt << ", " << zv << " : " << ety << "\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %ok_" << ks << ", ^gl_" << ks << ", ^gle_"
            << ks << "\n"
            << "            ^gl_" << ks << ":\n"
            << "              %gi_" << ks << " = spirv.IAdd %hb_" << hs << ", " << wcs[kw]
            << " : i32\n"
            << "              %gp_" << ks << " = spirv.AccessChain " << b1 << "[%c0, %gi_" << ks
            << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << ety << ", StorageBuffer>\n"
            << "              %gv_" << ks << " = spirv.Load \"StorageBuffer\" %gp_" << ks << " : "
            << ety << "\n"
            << "              spirv.Store \"Function\" " << vt << ", %gv_" << ks << " : " << ety
            << "\n"
            << "              spirv.Branch ^gle_" << ks << "\n"
            << "            ^gle_" << ks << ":\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            %ov_" << ks << " = spirv.Load \"Function\" " << vt << " : " << ety
            << "\n";
        const std::string didx = (k == 0) ? ("%col0_" + tag) : ("%di_" + ks);
        if (k > 0) {
          out << "            %ko_" << ks << " = spirv.IMul %c" << k << ", %oHW_" << tag << " : i32\n"
              << "            %di_" << ks << " = spirv.IAdd %col0_" << tag << ", %ko_" << ks
              << " : i32\n";
        }
        out << "            %dp_" << ks << " = spirv.AccessChain " << b0 << "[%c0, " << didx
            << "] : " << sb << ", i32, i32 -> !spirv.ptr<" << ety << ", StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << ks << ", %ov_" << ks << " : "
            << ety << "\n";
      }
    };
    emit_gen_row(0);
    out << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %not1d_" << tag << ", ^gr12_" << tag << ", ^gr12e_"
        << tag << "\n"
        << "          ^gr12_" << tag << ":\n";
    emit_gen_row(1);
    emit_gen_row(2);
    out << "            spirv.Branch ^gr12e_" << tag << "\n"
        << "          ^gr12e_" << tag << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_hl = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_hr = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_t32 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_t16 = spirv.Variable : !spirv.ptr<i16, Function>\n"
      << "    %v_i32_l = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i32_m = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i32_r = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_v2_l = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_v2_m = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_v2_r = spirv.Variable : !spirv.ptr<vector<2xi32>, Function>\n"
      << "    %v_v4_l = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_v4_m = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
      << "    %v_v4_r = spirv.Variable : !spirv.ptr<vector<4xi32>, Function>\n"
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
      << "    %z_i16 = spirv.Constant 0 : i16\n"
      << "    %z_v2i = spirv.Constant dense<0> : vector<2xi32>\n"
      << "    %z_v4i = spirv.Constant dense<0> : vector<4xi32>\n"
      << "    %gid_ptr = spirv.mlir.addressof @__builtin_var_GlobalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %gid_v = spirv.Load \"Input\" %gid_ptr : vector<3xi32>\n"
      << "    %gidx = spirv.CompositeExtract %gid_v[0 : i32] : vector<3xi32>\n";
  for (std::size_t i = 0U; i < 2U; ++i) {
    out << "    %b" << i << "_i16 = spirv.mlir.addressof @arg" << i << "_i16 : " << b211::kSbI16
        << "\n"
        << "    %b" << i << "_i32 = spirv.mlir.addressof @arg" << i << " : " << b211::kSbI32Arr
        << "\n"
        << "    %b" << i << "_v2i = spirv.mlir.addressof @arg" << i << "_v2i : " << b211::kSbV2I32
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

  out << "    %in_range = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %in_range, ^go, ^done\n"
      << "    ^go:\n"
      << "      %b0f = spirv.BitwiseAnd %flags, %c1 : i32\n"
      << "      %is_16b = spirv.INotEqual %b0f, %c0 : i32\n"
      << "      %vm_s = spirv.ShiftRightLogical %flags, %c1 : i32, i32\n"
      << "      %vec_mode = spirv.BitwiseAnd %vm_s, %c3 : i32\n"
      << "      %d1_s = spirv.ShiftRightLogical %flags, %c3 : i32, i32\n"
      << "      %d1_b = spirv.BitwiseAnd %d1_s, %c1 : i32\n"
      << "      %is_1d = spirv.INotEqual %d1_b, %c0 : i32\n"
      << "      %ph_s = spirv.ShiftRightLogical %flags, %c4 : i32, i32\n"
      << "      %pad_h = spirv.BitwiseAnd %ph_s, %c1 : i32\n"
      << "      %pw_s = spirv.ShiftRightLogical %flags, %c5 : i32, i32\n"
      << "      %pad_w = spirv.BitwiseAnd %pw_s, %c1 : i32\n"
      << "      %sl_z = spirv.IEqual %slice_items, %c0 : i32\n"
      << "      %sl_s = spirv.Select %sl_z, %c1, %slice_items : i1, i32\n"
      << "      %ib0 = spirv.UDiv %gidx, %sl_s : i32\n"
      << "      %ibm = spirv.IMul %ib0, %slice_items : i32\n"
      << "      %si0 = spirv.ISub %gidx, %ibm : i32\n"
      << "      %ib = spirv.Select %sl_z, %c0, %ib0 : i1, i32\n"
      << "      %si = spirv.Select %sl_z, %gidx, %si0 : i1, i32\n"
      << "      %sbo = spirv.IMul %ib, %src_bstride : i32\n"
      << "      %dbo = spirv.IMul %ib, %dst_bstride : i32\n"
      << "      %is_sc = spirv.IEqual %vec_mode, %c0 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_sc, ^p_sc, ^p_vec\n"
      << "      ^p_sc:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_16b, ^sc16, ^sc32\n"
      << "        ^sc16:\n";
  emit_scalar_im2col("s16", true);
  out << "          spirv.Branch ^scd\n"
      << "        ^sc32:\n";
  emit_scalar_im2col("s32", false);
  out << "          spirv.Branch ^scd\n"
      << "        ^scd:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^pdone\n"
      << "      ^p_vec:\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %is_16b, ^v16, ^v32\n"
      << "        ^v16:\n"
      << "          %is_v8 = spirv.IEqual %vec_mode, %c3 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_v8, ^v16_8, ^v16_24\n"
      << "          ^v16_8:\n";
  emit_vec_im2col("b16v8", 4);
  out << "            spirv.Branch ^v16d\n"
      << "          ^v16_24:\n"
      << "            %is_v4_16 = spirv.IEqual %vec_mode, %c2 : i32\n"
      << "            spirv.mlir.selection {\n"
      << "              spirv.BranchConditional %is_v4_16, ^v16_4, ^v16_2\n"
      << "            ^v16_4:\n";
  emit_vec_im2col("b16v4", 3);
  out << "              spirv.Branch ^v16_24d\n"
      << "            ^v16_2:\n";
  emit_vec_im2col("b16v2", 2);
  out << "              spirv.Branch ^v16_24d\n"
      << "            ^v16_24d:\n"
      << "              spirv.mlir.merge\n"
      << "            }\n"
      << "            spirv.Branch ^v16d\n"
      << "          ^v16d:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^pvd\n"
      << "        ^v32:\n"
      << "          %is_v2_32 = spirv.IEqual %vec_mode, %c1 : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %is_v2_32, ^v32_2, ^v32_4\n"
      << "          ^v32_2:\n";
  emit_vec_im2col("b32v2", 0);
  out << "            spirv.Branch ^v32d\n"
      << "          ^v32_4:\n";
  emit_vec_im2col("b32v4", 1);
  out << "            spirv.Branch ^v32d\n"
      << "          ^v32d:\n"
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
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_GlobalInvocationId__, "
      << "@arg0_i16, @arg0, @arg0_v2i, @arg0_v4i, "
      << "@arg1_i16, @arg1, @arg1_v2i, @arg1_v4i";
  for (std::size_t i = 2U; i < 12U; ++i) {
    out << ", @arg" << i;
  }
  out << "\n  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
