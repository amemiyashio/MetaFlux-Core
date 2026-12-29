// Batch 206 specialized SPIR-V 1.6 emitters (included inside lowering.cpp):
//   1. build_b206_sort_kv_lds_spirv_mlir: Dedicated Single-Dispatch Key-Value Sort
//      (`metaflux_general_sort_kv_lds`, 10 params = 4 SSBO + 6 PushConstant = 24 B,
//       exact 8,192 B LDS -> 16 SG/SIMD, 0 spills, 0 atomics, 0 Float64):
//        - Supports BOTH in-place (`key_out == key_in`, `val_out == val_in`) AND out-of-place
//          `torch.sort` / `torch.argsort` / `radixSortKVInPlace` / `bitonicSortKVInPlace`
//          in 1 single dispatch (zero scratch buffers, zero extra copies!).
//        - Key dtypes: `f32 (0)`, `bf16 (1)`, `f16 (2)`, `i32 (3)` for `1 <= N <= 1024`,
//          and signed `i64` (`bit12 = 0x1000`) for `1 <= N <= 512`.
//        - Values: `i64` (`v2i` 8B loads/stores); reads & permutes `val_in` OR generates
//          identity `0..N-1` (`bit6 = 0x40`), with optional `val_disjoint` (`bit7 = 0x80`),
//          `skip_key_write` (`bit8 = 0x100`), `skip_val_write` (`bit9 = 0x200`).
//        - Exact PyTorch `torch.sort` semantics: stable tie-breaking (smaller original position
//          wins), `-0.0`/`+0.0` bit preservation, `±Inf`, NaNs sort to END in ascending and
//          START in descending.
//        - `N <= 64`: 4 rows/WG (`grid_x = ceil(total_rows/4)`), 0 LDS touches, pure Wave32
//          register bitonic sort + Subgroup uniform barrier for safe in-place writeback.
//        - `64 < N <= max_n`: 1 row/WG (`grid_x = total_rows`), 128-thread cooperative LDS
//          bitonic sort with fused 64-element Phase 1 & fused `st=32..1` Wave32 merges!
//   2. build_b206_adap_maxpool2d_spirv_mlir: Split Compact `AdaptiveMaxPool2d` fwd/bwd
//      (`metaflux_general_adap_maxpool2d_{fwd,bwd}`, 7 params = 3 SSBO + 4 PC = 16 B,
//       0 B LDS, 0 atomics, 0 Float64, 0 spills, 16 SG/SIMD):
//        - Exact PyTorch `i64` flattened indices (`ih * W + iw`), NaN-first-wins & smallest-idx
//          tie-breaking, arbitrary `1 <= H, W, oH, oW <= 65535`, `f32`/`bf16`/`f16`.
//        - Fast Path 1 (`bit7 = 0x80`): Global MaxPool (`oH == 1 && oW == 1`, 8 lanes/ch,
//          16 ch/WG, `grid_x = ceil(N*C/16)`, Wave32+Wave64 safe xor 4/2/1 total-order reduce).
//        - Fast Path 2 (`bit8 = 0x100`): Exact `2x2` (`H == 2*oH && W == 2*oW`, `W % 2 == 0`,
//          0 loops, 0 UDivs, 2-elem horizontal `v2f`/`i32` loads & stores).
//        - General Path (`bit7=0, bit8=0`): Hoisted-dtype arbitrary adaptive window & 0-atomic bwd.
//   3. build_b206_upsample_trilinear3d_spirv_mlir: Split Compact `UpsampleTrilinear3d` fwd/bwd
//      (`metaflux_general_upsample_trilinear3d_{fwd,bwd}`, 11 params = 2 SSBO + 9 PC = 36 B,
//       0 B LDS, 0 atomics, 0 Float64, 0 spills, 16 SG/SIMD):
//        - Exact PyTorch 3D trilinear fwd & 0-atomic gather bwd, `align_corners in {0, 1}`,
//          optional `scale_d/h/w`, `f32`/`bf16`/`f16`, arbitrary `1 <= D,H,oD,oH <= 65535` & `W,oW >= 1`.
//        - Fast Path 1 (`bit7 = 0x80`): Separable exact 2x `ac=0` (`oD=2D,oH=2H,oW=2W,W%4==0`),
//          0 FDiv / 0 Floor, 16B coalesced vector loads & stores (`10x-25x` vs monolithic!).
//        - Fast Path 2 (`bit8 = 0x100`, fwd): `oW % 4 == 0` hoisting `d`/`h` coords once per 4 outputs.

namespace b206 {

inline void emit_pack2_16(std::ostringstream& out, const std::string& tag, int dt_mode,
                          const std::string& v0, const std::string& v1,
                          const std::string& dst_ssa) {
  if (dt_mode == 1) {
    const std::string vs[2] = {v0, v1};
    for (int j = 0; j < 2; ++j) {
      out << "            %fb_" << tag << "_" << j << " = spirv.Bitcast " << vs[j]
          << " : f32 to i32\n"
          << "            %fs_" << tag << "_" << j << " = spirv.ShiftRightLogical %fb_" << tag
          << "_" << j << ", %c16 : i32, i32\n"
          << "            %fl_" << tag << "_" << j << " = spirv.BitwiseAnd %fs_" << tag << "_"
          << j << ", %c1 : i32\n"
          << "            %fa_" << tag << "_" << j << " = spirv.IAdd %fl_" << tag << "_" << j
          << ", %c_7fff : i32\n"
          << "            %fm_" << tag << "_" << j << " = spirv.IAdd %fb_" << tag << "_" << j
          << ", %fa_" << tag << "_" << j << " : i32\n"
          << "            %fr_" << tag << "_" << j << " = spirv.ShiftRightLogical %fm_" << tag
          << "_" << j << ", %c16 : i32, i32\n";
    }
    out << "            %fh_" << tag << " = spirv.ShiftLeftLogical %fr_" << tag
        << "_1, %c16 : i32, i32\n"
        << "            " << dst_ssa << " = spirv.BitwiseOr %fr_" << tag << "_0, %fh_" << tag
        << " : i32\n";
  } else {
    out << "            %pf2_" << tag << " = spirv.CompositeConstruct " << v0 << ", " << v1
        << " : (f32, f32) -> vector<2xf32>\n"
        << "            %ph2_" << tag << " = spirv.FConvert %pf2_" << tag
        << " : vector<2xf32> to vector<2xf16>\n"
        << "            " << dst_ssa << " = spirv.Bitcast %ph2_" << tag
        << " : vector<2xf16> to i32\n";
  }
}

inline void emit_unpack_word_16(std::ostringstream& out, const std::string& tag, int dt_mode,
                                const std::string& w_ssa, const std::string& out0,
                                const std::string& out1) {
  if (dt_mode == 1) {
    out << "            %ub0_" << tag << " = spirv.ShiftLeftLogical " << w_ssa
        << ", %c16 : i32, i32\n"
        << "            %ub1_" << tag << " = spirv.BitwiseAnd " << w_ssa << ", %c_hi16 : i32\n"
        << "            " << out0 << " = spirv.Bitcast %ub0_" << tag << " : i32 to f32\n"
        << "            " << out1 << " = spirv.Bitcast %ub1_" << tag << " : i32 to f32\n";
  } else {
    out << "            %uh2_" << tag << " = spirv.Bitcast " << w_ssa
        << " : i32 to vector<2xf16>\n"
        << "            %uf2_" << tag << " = spirv.FConvert %uh2_" << tag
        << " : vector<2xf16> to vector<2xf32>\n"
        << "            " << out0 << " = spirv.CompositeExtract %uf2_" << tag
        << "[0 : i32] : vector<2xf32>\n"
        << "            " << out1 << " = spirv.CompositeExtract %uf2_" << tag
        << "[1 : i32] : vector<2xf32>\n";
  }
}

inline void emit_exact_fdiv(std::ostringstream& out, const char* pfx, const char* a_ssa,
                            const char* b_ssa, const char* out_ssa) {
  out << "        %fdq0_" << pfx << " = spirv.FDiv " << a_ssa << ", " << b_ssa << " : f32\n"
      << "        %fdnq_" << pfx << " = spirv.FNegate %fdq0_" << pfx << " : f32\n"
      << "        %fdr_" << pfx << " = spirv.GL.Fma %fdnq_" << pfx << ", " << b_ssa << ", "
      << a_ssa << " : f32\n"
      << "        %fdrc_" << pfx << " = spirv.FDiv %one_f, " << b_ssa << " : f32\n"
      << "        " << out_ssa << " = spirv.GL.Fma %fdr_" << pfx << ", %fdrc_" << pfx
      << ", %fdq0_" << pfx << " : f32\n";
}

inline void emit_clamp_0_hi(std::ostringstream& out, const std::string& pfx,
                            const std::string& v_ssa, const std::string& hi_ssa,
                            const std::string& out_ssa) {
  out << "            %cl0_" << pfx << " = spirv.SLessThan " << v_ssa << ", %c0 : i32\n"
      << "            %cl1_" << pfx << " = spirv.Select %cl0_" << pfx << ", %c0, " << v_ssa
      << " : i1, i32\n"
      << "            %cl2_" << pfx << " = spirv.SGreaterThan %cl1_" << pfx << ", " << hi_ssa
      << " : i32\n"
      << "            " << out_ssa << " = spirv.Select %cl2_" << pfx << ", " << hi_ssa
      << ", %cl1_" << pfx << " : i1, i32\n";
}

inline void emit_bl_coord(std::ostringstream& out, const std::string& pfx,
                          const std::string& o_ssa, const std::string& sc_ssa,
                          const std::string& max_i_ssa, const std::string& max_f_ssa,
                          const std::string& out_i0, const std::string& out_i1,
                          const std::string& out_l0, const std::string& out_l1) {
  out << "            %blf_" << pfx << " = spirv.ConvertUToF " << o_ssa << " : i32 to f32\n"
      << "            %blac_" << pfx << " = spirv.FMul %blf_" << pfx << ", " << sc_ssa << " : f32\n"
      << "            %blop5_" << pfx << " = spirv.FAdd %blf_" << pfx << ", %half_f : f32\n"
      << "            %bln0_" << pfx << " = spirv.FMul %blop5_" << pfx << ", " << sc_ssa
      << " : f32\n"
      << "            %bln1_" << pfx << " = spirv.FSub %bln0_" << pfx << ", %half_f : f32\n"
      << "            %blneg_" << pfx << " = spirv.FOrdLessThan %bln1_" << pfx << ", %z_f : f32\n"
      << "            %blnac_" << pfx << " = spirv.Select %blneg_" << pfx << ", %z_f, %bln1_"
      << pfx << " : i1, f32\n"
      << "            %blraw_" << pfx << " = spirv.Select %align_corners, %blac_" << pfx
      << ", %blnac_" << pfx << " : i1, f32\n"
      << "            %bll0_" << pfx << " = spirv.FOrdLessThan %blraw_" << pfx << ", %z_f : f32\n"
      << "            %blc0_" << pfx << " = spirv.Select %bll0_" << pfx << ", %z_f, %blraw_"
      << pfx << " : i1, f32\n"
      << "            %blgm_" << pfx << " = spirv.FOrdGreaterThan %blc0_" << pfx << ", "
      << max_f_ssa << " : f32\n"
      << "            %blin_" << pfx << " = spirv.Select %blgm_" << pfx << ", " << max_f_ssa
      << ", %blc0_" << pfx << " : i1, f32\n"
      << "            %blfl_" << pfx << " = spirv.GL.Floor %blin_" << pfx << " : f32\n"
      << "            %bli0r_" << pfx << " = spirv.ConvertFToS %blfl_" << pfx << " : f32 to i32\n"
      << "            %blilt0_" << pfx << " = spirv.SLessThan %bli0r_" << pfx << ", %c0 : i32\n"
      << "            %bli0a_" << pfx << " = spirv.Select %blilt0_" << pfx << ", %c0, %bli0r_"
      << pfx << " : i1, i32\n"
      << "            %bligtm_" << pfx << " = spirv.SGreaterThan %bli0a_" << pfx << ", "
      << max_i_ssa << " : i32\n"
      << "            " << out_i0 << " = spirv.Select %bligtm_" << pfx << ", " << max_i_ssa
      << ", %bli0a_" << pfx << " : i1, i32\n"
      << "            %bli0p1_" << pfx << " = spirv.IAdd " << out_i0 << ", %c1 : i32\n"
      << "            %bli1g_" << pfx << " = spirv.SGreaterThan %bli0p1_" << pfx << ", "
      << max_i_ssa << " : i32\n"
      << "            " << out_i1 << " = spirv.Select %bli1g_" << pfx << ", " << max_i_ssa
      << ", %bli0p1_" << pfx << " : i1, i32\n"
      << "            %bli0f_" << pfx << " = spirv.ConvertSToF " << out_i0 << " : i32 to f32\n"
      << "            " << out_l1 << " = spirv.FSub %blin_" << pfx << ", %bli0f_" << pfx
      << " : f32\n"
      << "            " << out_l0 << " = spirv.FSub %one_f, " << out_l1 << " : f32\n";
}

}  // namespace b206

// =============================================================================
// Kernel 1: metaflux_general_sort_kv_lds (Single-Dispatch In-Place & Out-of-Place KV Sort)
// =============================================================================
std::string build_b206_sort_kv_lds_spirv_mlir(const compiler::Kernel& kernel) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";
  const char* const wg1024 = "!spirv.ptr<!spirv.array<1024 x i32>, Workgroup>";
  const char* const pWgI32 = "!spirv.ptr<i32, Workgroup>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "GroupNonUniform, GroupNonUniformShuffle, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @shKey : " << wg1024 << "\n"
      << "  spirv.GlobalVariable @shIdx : " << wg1024 << "\n"
      << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) : " << sbI32Arr << "\n"
      << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) : " << sbV2I32 << "\n"
      << "  spirv.GlobalVariable @arg3_v2i bind(0, 3) : " << sbV2I32 << "\n";
  for (std::size_t i = 4U; i < 10U; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_k0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kl0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_k1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_kl1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lk = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_lm = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vlo0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vhi0 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vlo1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_vhi1 = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_b = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_sz = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_st = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n";
  for (int k = 0; k < 8; ++k) {
    out << "    %v_svhi_" << k << " = spirv.Variable : !spirv.ptr<i32, Function>\n";
  }
  out << "    %c_m1 = spirv.Constant -1 : i32\n"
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
      << "    %c12 = spirv.Constant 12 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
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
      << "    %c_sign = spirv.Constant -2147483648 : i32\n"
      << "    %c_abs = spirv.Constant 2147483647 : i32\n"
      << "    %c_inf = spirv.Constant 2139095040 : i32\n"
      << "    %c_qnan = spirv.Constant 2143289344 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_8000 = spirv.Constant 32768 : i32\n"
      << "    %c_7c00 = spirv.Constant 31744 : i32\n"
      << "    %c_7e00 = spirv.Constant 32256 : i32\n"
      << "    %c_7f80 = spirv.Constant 32640 : i32\n"
      << "    %c_7fc0 = spirv.Constant 32704 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %false_b = spirv.Constant false\n"
      << "    %true_b = spirv.Constant true\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %sg_raw = spirv.ShiftRightLogical %tid, %c5 : i32, i32\n"
      << "    %sg_id = spirv.GroupNonUniformShuffle <Subgroup> %sg_raw, %c0 : i32, i32\n"
      << "    %lane = spirv.BitwiseAnd %tid, %c31 : i32\n"
      << "    %sh_key = spirv.mlir.addressof @shKey : " << wg1024 << "\n"
      << "    %sh_idx = spirv.mlir.addressof @shIdx : " << wg1024 << "\n"
      << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
      << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
      << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
      << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
      << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n"
      << "    %b3_v2i = spirv.mlir.addressof @arg3_v2i : " << sbV2I32 << "\n";
  const char* const sn[6] = {
      "total_rows", "flags", "N", "inner", "src_outer_stride", "dst_outer_stride"};
  for (std::size_t si = 0U; si < 6U; ++si) {
    out << "    %ps" << si << " = spirv.mlir.addressof @arg" << (4U + si) << " : " << sbI32 << "\n"
        << "    %ps" << si << "_0 = spirv.AccessChain %ps" << si << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[si] << " = spirv.Load \"StorageBuffer\" %ps" << si << "_0 : i32\n";
  }

  out << "    %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "    %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "    %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "    %dt_i32 = spirv.IEqual %dt, %c3 : i32\n"
      << "    %desc_sh = spirv.ShiftRightLogical %flags, %c2 : i32, i32\n"
      << "    %desc_b = spirv.BitwiseAnd %desc_sh, %c1 : i32\n"
      << "    %descending = spirv.INotEqual %desc_b, %c0 : i32\n"
      << "    %idv_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "    %idv_b = spirv.BitwiseAnd %idv_sh, %c1 : i32\n"
      << "    %identity_val = spirv.INotEqual %idv_b, %c0 : i32\n"
      << "    %vdis_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "    %vdis_b = spirv.BitwiseAnd %vdis_sh, %c1 : i32\n"
      << "    %val_disjoint = spirv.INotEqual %vdis_b, %c0 : i32\n"
      << "    %skw_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "    %skw_b = spirv.BitwiseAnd %skw_sh, %c1 : i32\n"
      << "    %write_key = spirv.IEqual %skw_b, %c0 : i32\n"
      << "    %svw_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "    %svw_b = spirv.BitwiseAnd %svw_sh, %c1 : i32\n"
      << "    %write_val = spirv.IEqual %svw_b, %c0 : i32\n"
      << "    %d64_sh = spirv.ShiftRightLogical %flags, %c12 : i32, i32\n"
      << "    %d64_b = spirv.BitwiseAnd %d64_sh, %c1 : i32\n"
      << "    %dt_i64 = spirv.INotEqual %d64_b, %c0 : i32\n"
      << "    %not_idv = spirv.LogicalNot %identity_val : i1\n"
      << "    %not_vdis = spirv.LogicalNot %val_disjoint : i1\n"
      << "    %read_val = spirv.LogicalAnd %write_val, %not_idv : i1\n"
      << "    %need_val_stage = spirv.LogicalAnd %read_val, %not_vdis : i1\n"
      << "    %desc_mask = spirv.Select %descending, %c_m1, %c0 : i1, i32\n"
      << "    %desc_mask16 = spirv.Select %descending, %c_ffff, %c0 : i1, i32\n"
      << "    %int_xor = spirv.BitwiseXor %c_sign, %desc_mask : i32\n"
      << "    %inf16 = spirv.Select %dt_bf, %c_7f80, %c_7c00 : i1, i32\n"
      << "    %qnan16 = spirv.Select %dt_bf, %c_7fc0, %c_7e00 : i1, i32\n"
      << "    %k_sent = spirv.Constant -1 : i32\n"
      << "    %in_z = spirv.IEqual %inner, %c0 : i32\n"
      << "    %inner_safe = spirv.Select %in_z, %c1, %inner : i1, i32\n"
      << "    %os_def = spirv.IMul %N, %inner_safe : i32\n"
      << "    %sos_nz = spirv.INotEqual %src_outer_stride, %c0 : i32\n"
      << "    %src_os = spirv.Select %sos_nz, %src_outer_stride, %os_def : i1, i32\n"
      << "    %dos_nz = spirv.INotEqual %dst_outer_stride, %c0 : i32\n"
      << "    %dst_os = spirv.Select %dos_nz, %dst_outer_stride, %os_def : i1, i32\n"
      << "    %max_n = spirv.Select %dt_i64, %c512, %c1024 : i1, i32\n"
      << "    %n_gt0 = spirv.UGreaterThan %N, %c0 : i32\n"
      << "    %n_le_max = spirv.ULessThanEqual %N, %max_n : i32\n"
      << "    %tr_gt0 = spirv.UGreaterThan %total_rows, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %n_gt0, %n_le_max : i1\n"
      << "    %ok_all = spirv.LogicalAnd %ok0, %tr_gt0 : i1\n";

  // Load key at `off_ssa` and encode into (ord_k, ord_kl, meta16) where
  //   packed_idx = (orig_pos << 16) | meta16.
  //   - i64: ord_k = hi ^ sign, ord_kl = lo, meta16 = 0
  //   - i32: ord_k = raw ^ sign, meta16 = 0
  //   - f32: ord_k = ordered float key (NaN=0xFFC00000), meta16 = (was_neg0 ? 1 : 0) | (was_neg_nan ? 2 : 0)
  //   - bf16/f16: ord_k = ordered float key (NaN=0xFFC00000), meta16 = exact raw u16 bits!
  auto emit_load_encode = [&](const std::string& pfx, bool is_i64, const std::string& off_ssa,
                              const std::string& pos_ssa, const std::string& out_k,
                              const std::string& out_kl, const std::string& out_pi) {
    if (is_i64) {
      out << "            %lp64_" << pfx << " = spirv.AccessChain %b2_v2i[%c0, " << off_ssa
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "            %lv64_" << pfx << " = spirv.Load \"StorageBuffer\" %lp64_" << pfx
          << " : vector<2xi32>\n"
          << "            %ll64_" << pfx << " = spirv.CompositeExtract %lv64_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "            %lh64_" << pfx << " = spirv.CompositeExtract %lv64_" << pfx
          << "[1 : i32] : vector<2xi32>\n"
          << "            " << out_kl << " = spirv.BitwiseXor %ll64_" << pfx << ", %desc_mask : i32\n"
          << "            " << out_k << " = spirv.BitwiseXor %lh64_" << pfx << ", %int_xor : i32\n"
          << "            " << out_pi << " = spirv.ShiftLeftLogical " << pos_ssa
          << ", %c16 : i32, i32\n";
    } else {
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %dt_i32, ^li32_" << pfx << ", ^lflt_" << pfx
          << "\n"
          << "            ^li32_" << pfx << ":\n"
          << "              %lpi_" << pfx << " = spirv.AccessChain %b2_i32[%c0, " << off_ssa
          << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "              %lvi_" << pfx << " = spirv.Load \"StorageBuffer\" %lpi_" << pfx
          << " : i32\n"
          << "              %lki_" << pfx << " = spirv.BitwiseXor %lvi_" << pfx
          << ", %int_xor : i32\n"
          << "              spirv.Store \"Function\" %v_lk, %lki_" << pfx << " : i32\n"
          << "              spirv.Store \"Function\" %v_lm, %c0 : i32\n"
          << "              spirv.Branch ^ld_" << pfx << "\n"
          << "            ^lflt_" << pfx << ":\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dt_f32, ^lf32_" << pfx << ", ^lf16_" << pfx
          << "\n"
          << "              ^lf32_" << pfx << ":\n"
          << "                %lpf_" << pfx << " = spirv.AccessChain %b2_i32[%c0, " << off_ssa
          << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                %lvf_" << pfx << " = spirv.Load \"StorageBuffer\" %lpf_" << pfx
          << " : i32\n"
          << "                %ln0_" << pfx << " = spirv.IEqual %lvf_" << pfx << ", %c_sign : i32\n"
          << "                %lu1_" << pfx << " = spirv.Select %ln0_" << pfx << ", %c0, %lvf_"
          << pfx << " : i1, i32\n"
          << "                %lab_" << pfx << " = spirv.BitwiseAnd %lu1_" << pfx
          << ", %c_abs : i32\n"
          << "                %lna_" << pfx << " = spirv.UGreaterThan %lab_" << pfx
          << ", %c_inf : i32\n"
          << "                %lsg_" << pfx << " = spirv.SLessThan %lvf_" << pfx << ", %c0 : i32\n"
          << "                %lnn_" << pfx << " = spirv.LogicalAnd %lna_" << pfx << ", %lsg_"
          << pfx << " : i1\n"
          << "                %lu2_" << pfx << " = spirv.Select %lna_" << pfx << ", %c_qnan, %lu1_"
          << pfx << " : i1, i32\n"
          << "                %lng_" << pfx << " = spirv.SLessThan %lu2_" << pfx << ", %c0 : i32\n"
          << "                %lxn_" << pfx << " = spirv.BitwiseXor %lu2_" << pfx
          << ", %c_m1 : i32\n"
          << "                %lxp_" << pfx << " = spirv.BitwiseXor %lu2_" << pfx
          << ", %c_sign : i32\n"
          << "                %lk0_" << pfx << " = spirv.Select %lng_" << pfx << ", %lxn_" << pfx
          << ", %lxp_" << pfx << " : i1, i32\n"
          << "                %lkf_" << pfx << " = spirv.BitwiseXor %lk0_" << pfx
          << ", %desc_mask : i32\n"
          << "                %lm0_" << pfx << " = spirv.Select %ln0_" << pfx
          << ", %c1, %c0 : i1, i32\n"
          << "                %lm1_" << pfx << " = spirv.Select %lnn_" << pfx
          << ", %c2, %c0 : i1, i32\n"
          << "                %lmf_" << pfx << " = spirv.BitwiseOr %lm0_" << pfx << ", %lm1_"
          << pfx << " : i32\n"
          << "                spirv.Store \"Function\" %v_lk, %lkf_" << pfx << " : i32\n"
          << "                spirv.Store \"Function\" %v_lm, %lmf_" << pfx << " : i32\n"
          << "                spirv.Branch ^lfd_" << pfx << "\n"
          << "              ^lf16_" << pfx << ":\n"
          << "                %lph_" << pfx << " = spirv.AccessChain %b2_i16[%c0, " << off_ssa
          << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                %lrh_" << pfx << " = spirv.Load \"StorageBuffer\" %lph_" << pfx
          << " : i16\n"
          << "                %luh_" << pfx << " = spirv.UConvert %lrh_" << pfx << " : i16 to i32\n"
          << "                %hn0_" << pfx << " = spirv.IEqual %luh_" << pfx << ", %c_8000 : i32\n"
          << "                %hu1_" << pfx << " = spirv.Select %hn0_" << pfx << ", %c0, %luh_"
          << pfx << " : i1, i32\n"
          << "                %hab_" << pfx << " = spirv.BitwiseAnd %hu1_" << pfx
          << ", %c_7fff : i32\n"
          << "                %hna_" << pfx << " = spirv.UGreaterThan %hab_" << pfx
          << ", %inf16 : i32\n"
          << "                %hu2_" << pfx << " = spirv.Select %hna_" << pfx << ", %qnan16, %hu1_"
          << pfx << " : i1, i32\n"
          << "                %hsg_" << pfx << " = spirv.BitwiseAnd %hu2_" << pfx
          << ", %c_8000 : i32\n"
          << "                %hng_" << pfx << " = spirv.INotEqual %hsg_" << pfx << ", %c0 : i32\n"
          << "                %hxn_" << pfx << " = spirv.BitwiseXor %hu2_" << pfx
          << ", %c_ffff : i32\n"
          << "                %hxp_" << pfx << " = spirv.BitwiseXor %hu2_" << pfx
          << ", %c_8000 : i32\n"
          << "                %hk0_" << pfx << " = spirv.Select %hng_" << pfx << ", %hxn_" << pfx
          << ", %hxp_" << pfx << " : i1, i32\n"
          << "                %hkf_" << pfx << " = spirv.BitwiseXor %hk0_" << pfx
          << ", %desc_mask16 : i32\n"
          << "                spirv.Store \"Function\" %v_lk, %hkf_" << pfx << " : i32\n"
          << "                spirv.Store \"Function\" %v_lm, %luh_" << pfx << " : i32\n"
          << "                spirv.Branch ^lfd_" << pfx << "\n"
          << "              ^lfd_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^ld_" << pfx << "\n"
          << "            ^ld_" << pfx << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            " << out_k << " = spirv.Load \"Function\" %v_lk : i32\n"
          << "            %lmv_" << pfx << " = spirv.Load \"Function\" %v_lm : i32\n"
          << "            %lps_" << pfx << " = spirv.ShiftLeftLogical " << pos_ssa
          << ", %c16 : i32, i32\n"
          << "            " << out_pi << " = spirv.BitwiseOr %lps_" << pfx << ", %lmv_" << pfx
          << " : i32\n";
    }
  };

  // Decode & write sorted key directly from (ord_k, ord_kl, packed_idx) — ZERO key_in re-read!
  auto emit_store_key = [&](const std::string& pfx, bool is_i64, const std::string& dst_off,
                            const std::string& ord_k, const std::string& ord_kl,
                            const std::string& packed_i) {
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %write_key, ^wk_" << pfx << ", ^wke_" << pfx
        << "\n"
        << "            ^wk_" << pfx << ":\n";
    if (is_i64) {
      out << "              %dkl_" << pfx << " = spirv.BitwiseXor " << ord_kl << ", %desc_mask : i32\n"
          << "              %dkh_" << pfx << " = spirv.BitwiseXor " << ord_k << ", %int_xor : i32\n"
          << "              %dkv_" << pfx << " = spirv.CompositeConstruct %dkl_" << pfx << ", %dkh_"
          << pfx << " : (i32, i32) -> vector<2xi32>\n"
          << "              %dkp_" << pfx << " = spirv.AccessChain %b0_v2i[%c0, " << dst_off
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %dkp_" << pfx << ", %dkv_" << pfx
          << " : vector<2xi32>\n";
    } else {
      out << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dt_i32, ^wki_" << pfx << ", ^wkf_" << pfx
          << "\n"
          << "              ^wki_" << pfx << ":\n"
          << "                %dri_" << pfx << " = spirv.BitwiseXor " << ord_k << ", %int_xor : i32\n"
          << "                %dpi_" << pfx << " = spirv.AccessChain %b0_i32[%c0, " << dst_off
          << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                spirv.Store \"StorageBuffer\" %dpi_" << pfx << ", %dri_" << pfx
          << " : i32\n"
          << "                spirv.Branch ^wkd_" << pfx << "\n"
          << "              ^wkf_" << pfx << ":\n"
          << "                spirv.mlir.selection {\n"
          << "                  spirv.BranchConditional %dt_f32, ^wk32_" << pfx << ", ^wk16_" << pfx
          << "\n"
          << "                ^wk32_" << pfx << ":\n"
          << "                  %dok_" << pfx << " = spirv.BitwiseXor " << ord_k
          << ", %desc_mask : i32\n"
          << "                  %dpos_" << pfx << " = spirv.SLessThan %dok_" << pfx << ", %c0 : i32\n"
          << "                  %dup_" << pfx << " = spirv.BitwiseXor %dok_" << pfx
          << ", %c_sign : i32\n"
          << "                  %dun_" << pfx << " = spirv.BitwiseXor %dok_" << pfx << ", %c_m1 : i32\n"
          << "                  %du0_" << pfx << " = spirv.Select %dpos_" << pfx << ", %dup_" << pfx
          << ", %dun_" << pfx << " : i1, i32\n"
          << "                  %dm0b_" << pfx << " = spirv.BitwiseAnd " << packed_i
          << ", %c1 : i32\n"
          << "                  %dmn0_" << pfx << " = spirv.INotEqual %dm0b_" << pfx
          << ", %c0 : i32\n"
          << "                  %du1_" << pfx << " = spirv.Select %dmn0_" << pfx
          << ", %c_sign, %du0_" << pfx << " : i1, i32\n"
          << "                  %dm1b_" << pfx << " = spirv.BitwiseAnd " << packed_i
          << ", %c2 : i32\n"
          << "                  %dmnn_" << pfx << " = spirv.INotEqual %dm1b_" << pfx
          << ", %c0 : i32\n"
          << "                  %du1s_" << pfx << " = spirv.BitwiseOr %du1_" << pfx
          << ", %c_sign : i32\n"
          << "                  %duf_" << pfx << " = spirv.Select %dmnn_" << pfx << ", %du1s_" << pfx
          << ", %du1_" << pfx << " : i1, i32\n"
          << "                  %dp32_" << pfx << " = spirv.AccessChain %b0_i32[%c0, " << dst_off
          << "] : " << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %dp32_" << pfx << ", %duf_" << pfx
          << " : i32\n"
          << "                  spirv.Branch ^wkfd_" << pfx << "\n"
          << "                ^wk16_" << pfx << ":\n"
          << "                  %d16u_" << pfx << " = spirv.BitwiseAnd " << packed_i
          << ", %c_ffff : i32\n"
          << "                  %d16v_" << pfx << " = spirv.UConvert %d16u_" << pfx
          << " : i32 to i16\n"
          << "                  %dp16_" << pfx << " = spirv.AccessChain %b0_i16[%c0, " << dst_off
          << "] : " << sbI16 << ", i32, i32 -> !spirv.ptr<i16, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %dp16_" << pfx << ", %d16v_" << pfx
          << " : i16\n"
          << "                  spirv.Branch ^wkfd_" << pfx << "\n"
          << "                ^wkfd_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^wkd_" << pfx << "\n"
          << "              ^wkd_" << pfx << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n";
    }
    out << "              spirv.Branch ^wke_" << pfx << "\n"
        << "            ^wke_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n";
  };

  auto emit_better = [&](const std::string& pfx, bool is_i64, const std::string& kAh,
                         const std::string& kAl, const std::string& iA, const std::string& kBh,
                         const std::string& kBl, const std::string& iB, const std::string& out_b) {
    if (is_i64) {
      out << "          %bhlt_" << pfx << " = spirv.ULessThan " << kAh << ", " << kBh << " : i32\n"
          << "          %bheq_" << pfx << " = spirv.IEqual " << kAh << ", " << kBh << " : i32\n"
          << "          %bllt_" << pfx << " = spirv.ULessThan " << kAl << ", " << kBl << " : i32\n"
          << "          %bleq_" << pfx << " = spirv.IEqual " << kAl << ", " << kBl << " : i32\n"
          << "          %blt0_" << pfx << " = spirv.LogicalAnd %bheq_" << pfx << ", %bllt_" << pfx << " : i1\n"
          << "          %blt_" << pfx << " = spirv.LogicalOr %bhlt_" << pfx << ", %blt0_" << pfx << " : i1\n"
          << "          %beq_" << pfx << " = spirv.LogicalAnd %bheq_" << pfx << ", %bleq_" << pfx << " : i1\n"
          << "          %bil_" << pfx << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
          << "          %btb_" << pfx << " = spirv.LogicalAnd %beq_" << pfx << ", %bil_" << pfx << " : i1\n"
          << "          " << out_b << " = spirv.LogicalOr %blt_" << pfx << ", %btb_" << pfx << " : i1\n";
    } else {
      out << "          %b3lt_" << pfx << " = spirv.ULessThan " << kAh << ", " << kBh << " : i32\n"
          << "          %b3eq_" << pfx << " = spirv.IEqual " << kAh << ", " << kBh << " : i32\n"
          << "          %b3il_" << pfx << " = spirv.ULessThan " << iA << ", " << iB << " : i32\n"
          << "          %b3tb_" << pfx << " = spirv.LogicalAnd %b3eq_" << pfx << ", %b3il_" << pfx << " : i1\n"
          << "          " << out_b << " = spirv.LogicalOr %b3lt_" << pfx << ", %b3tb_" << pfx << " : i1\n";
    }
  };

  auto emit_w32_merge = [&](const std::string& pfx, bool is_i64, const std::string& dfwd_ssa,
                            const std::string& in_k, const std::string& in_kl,
                            const std::string& in_i, std::string& out_k, std::string& out_kl,
                            std::string& out_i) {
    const char* const stc[5] = {"%c16", "%c8", "%c4", "%c2", "%c1"};
    std::string ck = in_k, ckl = in_kl, ci = in_i;
    for (int s = 0; s < 5; ++s) {
      const std::string sp = pfx + "_m" + std::to_string(s);
      out << "          %pk_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ck
          << ", " << stc[s] << " : i32, i32\n";
      if (is_i64) {
        out << "          %pkl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ckl
            << ", " << stc[s] << " : i32, i32\n";
      }
      out << "          %pi_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ci
          << ", " << stc[s] << " : i32, i32\n"
          << "          %as_" << sp << " = spirv.BitwiseAnd %lane, " << stc[s] << " : i32\n"
          << "          %up_" << sp << " = spirv.INotEqual %as_" << sp << ", %c0 : i32\n"
          << "          %wb_" << sp << " = spirv.LogicalNotEqual " << dfwd_ssa << ", %up_" << sp
          << " : i1\n";
      emit_better(sp, is_i64, ck, ckl, ci, "%pk_" + sp, "%pkl_" + sp, "%pi_" + sp, "%mb_" + sp);
      out << "          %km_" << sp << " = spirv.LogicalEqual %wb_" << sp << ", %mb_" << sp
          << " : i1\n"
          << "          %nk_" << sp << " = spirv.Select %km_" << sp << ", " << ck << ", %pk_" << sp
          << " : i1, i32\n";
      if (is_i64) {
        out << "          %nkl_" << sp << " = spirv.Select %km_" << sp << ", " << ckl << ", %pkl_"
            << sp << " : i1, i32\n";
        ckl = "%nkl_" + sp;
      }
      out << "          %ni_" << sp << " = spirv.Select %km_" << sp << ", " << ci << ", %pi_" << sp
          << " : i1, i32\n";
      ck = "%nk_" + sp;
      ci = "%ni_" + sp;
    }
    out_k = ck;
    out_kl = ckl;
    out_i = ci;
  };

  auto emit_w32_sort = [&](const std::string& pfx, bool is_i64, const std::string& dfwd32_ssa,
                           const std::string& in_k, const std::string& in_kl,
                           const std::string& in_i, std::string& out_k, std::string& out_kl,
                           std::string& out_i) {
    std::string ck = in_k, ckl = in_kl, ci = in_i;
    int step = 0;
    for (int sz = 2; sz <= 32; sz <<= 1) {
      std::string dfwd = dfwd32_ssa;
      if (sz < 32) {
        const char* szc = (sz == 2) ? "%c2" : (sz == 4) ? "%c4" : (sz == 8) ? "%c8" : "%c16";
        dfwd = "%df_" + pfx + "_" + std::to_string(sz);
        out << "          %asz_" << pfx << "_" << sz << " = spirv.BitwiseAnd %lane, " << szc
            << " : i32\n"
            << "          " << dfwd << " = spirv.IEqual %asz_" << pfx << "_" << sz
            << ", %c0 : i32\n";
      }
      for (int st = sz >> 1; st >= 1; st >>= 1) {
        const char* stc = (st == 1) ? "%c1" : (st == 2) ? "%c2" : (st == 4) ? "%c4"
                        : (st == 8) ? "%c8" : "%c16";
        const std::string sp = pfx + "_s" + std::to_string(step++);
        out << "          %pk_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ck
            << ", " << stc << " : i32, i32\n";
        if (is_i64) {
          out << "          %pkl_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ckl
              << ", " << stc << " : i32, i32\n";
        }
        out << "          %pi_" << sp << " = spirv.GroupNonUniformShuffleXor <Subgroup> " << ci
            << ", " << stc << " : i32, i32\n"
            << "          %as_" << sp << " = spirv.BitwiseAnd %lane, " << stc << " : i32\n"
            << "          %up_" << sp << " = spirv.INotEqual %as_" << sp << ", %c0 : i32\n"
            << "          %wb_" << sp << " = spirv.LogicalNotEqual " << dfwd << ", %up_" << sp
            << " : i1\n";
        emit_better(sp, is_i64, ck, ckl, ci, "%pk_" + sp, "%pkl_" + sp, "%pi_" + sp, "%mb_" + sp);
        out << "          %km_" << sp << " = spirv.LogicalEqual %wb_" << sp << ", %mb_" << sp
            << " : i1\n"
            << "          %nk_" << sp << " = spirv.Select %km_" << sp << ", " << ck << ", %pk_"
            << sp << " : i1, i32\n";
        if (is_i64) {
          out << "          %nkl_" << sp << " = spirv.Select %km_" << sp << ", " << ckl << ", %pkl_"
              << sp << " : i1, i32\n";
          ckl = "%nkl_" + sp;
        }
        out << "          %ni_" << sp << " = spirv.Select %km_" << sp << ", " << ci << ", %pi_"
            << sp << " : i1, i32\n";
        ck = "%nk_" + sp;
        ci = "%ni_" + sp;
      }
    }
    out_k = ck;
    out_kl = ckl;
    out_i = ci;
  };

  // Emit register-only Wave32 path for N <= 64 (4 rows/WG, 0 LDS touches, in-place safe!)
  auto emit_wave_le64 = [&](const std::string& pfx, bool is_i64) {
    out << "          %n_le32_" << pfx << " = spirv.ULessThanEqual %N, %c32 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %n_le32_" << pfx << ", ^f32_" << pfx << ", ^f64_"
        << pfx << "\n"
        // N <= 32 (1 elem/lane)
        << "          ^f32_" << pfx << ":\n"
        << "            spirv.Store \"Function\" %v_k0, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_kl0, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_i0, %c_m1 : i32\n"
        << "            %lt32_" << pfx << " = spirv.ULessThan %lane, %N : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt32_" << pfx << ", ^f32l_" << pfx << ", ^f32le_"
        << pfx << "\n"
        << "            ^f32l_" << pfx << ":\n"
        << "              %li32_" << pfx << " = spirv.IMul %lane, %inner_safe : i32\n"
        << "              %so32_" << pfx << " = spirv.IAdd %w_sbase, %li32_" << pfx << " : i32\n";
    emit_load_encode("f32_" + pfx, is_i64, "%so32_" + pfx, "%lane", "%k32_" + pfx, "%kl32_" + pfx,
                     "%i32_" + pfx);
    out << "              spirv.Store \"Function\" %v_k0, %k32_" << pfx << " : i32\n";
    if (is_i64) out << "              spirv.Store \"Function\" %v_kl0, %kl32_" << pfx << " : i32\n";
    out << "              spirv.Store \"Function\" %v_i0, %i32_" << pfx << " : i32\n"
        << "              spirv.Branch ^f32le_" << pfx << "\n"
        << "            ^f32le_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %sk32_" << pfx << " = spirv.Load \"Function\" %v_k0 : i32\n"
        << "            %skl32_" << pfx << " = spirv.Load \"Function\" %v_kl0 : i32\n"
        << "            %si32_" << pfx << " = spirv.Load \"Function\" %v_i0 : i32\n";
    std::string o32_k, o32_kl, o32_i;
    emit_w32_sort("f32_" + pfx, is_i64, "%true_b", "%sk32_" + pfx, "%skl32_" + pfx, "%si32_" + pfx,
                  o32_k, o32_kl, o32_i);
    out << "            %op32_" << pfx << " = spirv.ShiftRightLogical " << o32_i << ", %c16 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_vlo0, %op32_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_vhi0, %c0 : i32\n"
        << "            %rv32_" << pfx << " = spirv.LogicalAnd %read_val, %lt32_" << pfx << " : i1\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %rv32_" << pfx << ", ^rv32l_" << pfx << ", ^rv32e_"
        << pfx << "\n"
        << "            ^rv32l_" << pfx << ":\n"
        << "              %vsi32_" << pfx << " = spirv.IMul %op32_" << pfx << ", %inner_safe : i32\n"
        << "              %vso32_" << pfx << " = spirv.IAdd %w_sbase, %vsi32_" << pfx << " : i32\n"
        << "              %vp32_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, %vso32_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %vv32_" << pfx << " = spirv.Load \"StorageBuffer\" %vp32_" << pfx
        << " : vector<2xi32>\n"
        << "              %vl32_" << pfx << " = spirv.CompositeExtract %vv32_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "              %vh32_" << pfx << " = spirv.CompositeExtract %vv32_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "              spirv.Store \"Function\" %v_vlo0, %vl32_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_vhi0, %vh32_" << pfx << " : i32\n"
        << "              spirv.Branch ^rv32e_" << pfx << "\n"
        << "            ^rv32e_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|UniformMemory>\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt32_" << pfx << ", ^w32s_" << pfx << ", ^w32se_"
        << pfx << "\n"
        << "            ^w32s_" << pfx << ":\n"
        << "              %di32_" << pfx << " = spirv.IMul %lane, %inner_safe : i32\n"
        << "              %do32_" << pfx << " = spirv.IAdd %w_dbase, %di32_" << pfx << " : i32\n";
    emit_store_key("f32_" + pfx, is_i64, "%do32_" + pfx, o32_k, o32_kl, o32_i);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %write_val, ^wv32_" << pfx << ", ^wv32e_" << pfx
        << "\n"
        << "              ^wv32_" << pfx << ":\n"
        << "                %wvl32_" << pfx << " = spirv.Load \"Function\" %v_vlo0 : i32\n"
        << "                %wvh32_" << pfx << " = spirv.Load \"Function\" %v_vhi0 : i32\n"
        << "                %wvv32_" << pfx << " = spirv.CompositeConstruct %wvl32_" << pfx
        << ", %wvh32_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "                %wvp32_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %do32_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %wvp32_" << pfx << ", %wvv32_" << pfx
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^wv32e_" << pfx << "\n"
        << "              ^wv32e_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^w32se_" << pfx << "\n"
        << "            ^w32se_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^f3264d_" << pfx << "\n"
        // 32 < N <= 64 (2 elems/lane)
        << "          ^f64_" << pfx << ":\n"
        << "            %li64a_" << pfx << " = spirv.IMul %lane, %inner_safe : i32\n"
        << "            %so64a_" << pfx << " = spirv.IAdd %w_sbase, %li64a_" << pfx << " : i32\n";
    emit_load_encode("f64a_" + pfx, is_i64, "%so64a_" + pfx, "%lane", "%k64a_" + pfx, "%kl64a_" + pfx,
                     "%i64a_" + pfx);
    out << "            spirv.Store \"Function\" %v_k1, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_kl1, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_i1, %c_m1 : i32\n"
        << "            %p1_64_" << pfx << " = spirv.IAdd %lane, %c32 : i32\n"
        << "            %lt64_" << pfx << " = spirv.ULessThan %p1_64_" << pfx << ", %N : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt64_" << pfx << ", ^f64l_" << pfx << ", ^f64le_"
        << pfx << "\n"
        << "            ^f64l_" << pfx << ":\n"
        << "              %li64b_" << pfx << " = spirv.IMul %p1_64_" << pfx << ", %inner_safe : i32\n"
        << "              %so64b_" << pfx << " = spirv.IAdd %w_sbase, %li64b_" << pfx << " : i32\n";
    emit_load_encode("f64b_" + pfx, is_i64, "%so64b_" + pfx, "%p1_64_" + pfx, "%k64b_" + pfx,
                     "%kl64b_" + pfx, "%i64b_" + pfx);
    out << "              spirv.Store \"Function\" %v_k1, %k64b_" << pfx << " : i32\n";
    if (is_i64) out << "              spirv.Store \"Function\" %v_kl1, %kl64b_" << pfx << " : i32\n";
    out << "              spirv.Store \"Function\" %v_i1, %i64b_" << pfx << " : i32\n"
        << "              spirv.Branch ^f64le_" << pfx << "\n"
        << "            ^f64le_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %sk64b_" << pfx << " = spirv.Load \"Function\" %v_k1 : i32\n"
        << "            %skl64b_" << pfx << " = spirv.Load \"Function\" %v_kl1 : i32\n"
        << "            %si64b_" << pfx << " = spirv.Load \"Function\" %v_i1 : i32\n";
    std::string s0k, s0kl, s0i, s1k, s1kl, s1i;
    emit_w32_sort("f64s0_" + pfx, is_i64, "%true_b", "%k64a_" + pfx,
                  is_i64 ? ("%kl64a_" + pfx) : "%c0", "%i64a_" + pfx, s0k, s0kl, s0i);
    emit_w32_sort("f64s1_" + pfx, is_i64, "%false_b", "%sk64b_" + pfx, "%skl64b_" + pfx,
                  "%si64b_" + pfx, s1k, s1kl, s1i);
    emit_better("f64x_" + pfx, is_i64, s0k, s0kl, s0i, s1k, s1kl, s1i, "%b64x_" + pfx);
    out << "            %c0k_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s0k << ", " << s1k
        << " : i1, i32\n"
        << "            %c1k_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s1k << ", " << s0k
        << " : i1, i32\n"
        << "            %c0i_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s0i << ", " << s1i
        << " : i1, i32\n"
        << "            %c1i_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s1i << ", " << s0i
        << " : i1, i32\n";
    if (is_i64) {
      out << "            %c0kl_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s0kl << ", "
          << s1kl << " : i1, i32\n"
          << "            %c1kl_" << pfx << " = spirv.Select %b64x_" << pfx << ", " << s1kl << ", "
          << s0kl << " : i1, i32\n";
    }
    std::string m0k, m0kl, m0i, m1k, m1kl, m1i;
    emit_w32_merge("f64m0_" + pfx, is_i64, "%true_b", "%c0k_" + pfx,
                   is_i64 ? ("%c0kl_" + pfx) : "%c0", "%c0i_" + pfx, m0k, m0kl, m0i);
    emit_w32_merge("f64m1_" + pfx, is_i64, "%true_b", "%c1k_" + pfx,
                   is_i64 ? ("%c1kl_" + pfx) : "%c0", "%c1i_" + pfx, m1k, m1kl, m1i);
    out << "            %op64a_" << pfx << " = spirv.ShiftRightLogical " << m0i << ", %c16 : i32, i32\n"
        << "            %op64b_" << pfx << " = spirv.ShiftRightLogical " << m1i << ", %c16 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_vlo0, %op64a_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_vhi0, %c0 : i32\n"
        << "            spirv.Store \"Function\" %v_vlo1, %op64b_" << pfx << " : i32\n"
        << "            spirv.Store \"Function\" %v_vhi1, %c0 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %read_val, ^rv64_" << pfx << ", ^rv64e_" << pfx
        << "\n"
        << "            ^rv64_" << pfx << ":\n"
        << "              %vsi64a_" << pfx << " = spirv.IMul %op64a_" << pfx << ", %inner_safe : i32\n"
        << "              %vso64a_" << pfx << " = spirv.IAdd %w_sbase, %vsi64a_" << pfx << " : i32\n"
        << "              %vp64a_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, %vso64a_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              %vv64a_" << pfx << " = spirv.Load \"StorageBuffer\" %vp64a_" << pfx
        << " : vector<2xi32>\n"
        << "              %vl64a_" << pfx << " = spirv.CompositeExtract %vv64a_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "              %vh64a_" << pfx << " = spirv.CompositeExtract %vv64a_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "              spirv.Store \"Function\" %v_vlo0, %vl64a_" << pfx << " : i32\n"
        << "              spirv.Store \"Function\" %v_vhi0, %vh64a_" << pfx << " : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %lt64_" << pfx << ", ^rv64b_" << pfx << ", ^rv64be_"
        << pfx << "\n"
        << "              ^rv64b_" << pfx << ":\n"
        << "                %vsi64b_" << pfx << " = spirv.IMul %op64b_" << pfx << ", %inner_safe : i32\n"
        << "                %vso64b_" << pfx << " = spirv.IAdd %w_sbase, %vsi64b_" << pfx << " : i32\n"
        << "                %vp64b_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, %vso64b_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                %vv64b_" << pfx << " = spirv.Load \"StorageBuffer\" %vp64b_" << pfx
        << " : vector<2xi32>\n"
        << "                %vl64b_" << pfx << " = spirv.CompositeExtract %vv64b_" << pfx
        << "[0 : i32] : vector<2xi32>\n"
        << "                %vh64b_" << pfx << " = spirv.CompositeExtract %vv64b_" << pfx
        << "[1 : i32] : vector<2xi32>\n"
        << "                spirv.Store \"Function\" %v_vlo1, %vl64b_" << pfx << " : i32\n"
        << "                spirv.Store \"Function\" %v_vhi1, %vh64b_" << pfx << " : i32\n"
        << "                spirv.Branch ^rv64be_" << pfx << "\n"
        << "              ^rv64be_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^rv64e_" << pfx << "\n"
        << "            ^rv64e_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.ControlBarrier <Subgroup>, <Workgroup>, <AcquireRelease|UniformMemory>\n"
        << "            %di64a_" << pfx << " = spirv.IMul %lane, %inner_safe : i32\n"
        << "            %do64a_" << pfx << " = spirv.IAdd %w_dbase, %di64a_" << pfx << " : i32\n";
    emit_store_key("f64a_" + pfx, is_i64, "%do64a_" + pfx, m0k, m0kl, m0i);
    out << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %write_val, ^wv64a_" << pfx << ", ^wv64ae_" << pfx
        << "\n"
        << "            ^wv64a_" << pfx << ":\n"
        << "              %wvl64a_" << pfx << " = spirv.Load \"Function\" %v_vlo0 : i32\n"
        << "              %wvh64a_" << pfx << " = spirv.Load \"Function\" %v_vhi0 : i32\n"
        << "              %wvv64a_" << pfx << " = spirv.CompositeConstruct %wvl64a_" << pfx
        << ", %wvh64a_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "              %wvp64a_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %do64a_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "              spirv.Store \"StorageBuffer\" %wvp64a_" << pfx << ", %wvv64a_" << pfx
        << " : vector<2xi32>\n"
        << "              spirv.Branch ^wv64ae_" << pfx << "\n"
        << "            ^wv64ae_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %lt64_" << pfx << ", ^w64b_" << pfx << ", ^w64be_"
        << pfx << "\n"
        << "            ^w64b_" << pfx << ":\n"
        << "              %di64b_" << pfx << " = spirv.IMul %p1_64_" << pfx << ", %inner_safe : i32\n"
        << "              %do64b_" << pfx << " = spirv.IAdd %w_dbase, %di64b_" << pfx << " : i32\n";
    emit_store_key("f64b_" + pfx, is_i64, "%do64b_" + pfx, m1k, m1kl, m1i);
    out << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %write_val, ^wv64b_" << pfx << ", ^wv64be_"
        << pfx << "\n"
        << "              ^wv64b_" << pfx << ":\n"
        << "                %wvl64b_" << pfx << " = spirv.Load \"Function\" %v_vlo1 : i32\n"
        << "                %wvh64b_" << pfx << " = spirv.Load \"Function\" %v_vhi1 : i32\n"
        << "                %wvv64b_" << pfx << " = spirv.CompositeConstruct %wvl64b_" << pfx
        << ", %wvh64b_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
        << "                %wvp64b_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %do64b_" << pfx
        << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "                spirv.Store \"StorageBuffer\" %wvp64b_" << pfx << ", %wvv64b_" << pfx
        << " : vector<2xi32>\n"
        << "                spirv.Branch ^wv64be_" << pfx << "\n"
        << "              ^wv64be_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^w64be_" << pfx << "\n"
        << "            ^w64be_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^f3264d_" << pfx << "\n"
        << "          ^f3264d_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  // Emit 1-WG-per-row cooperative 128-thread LDS bitonic sort (64 < N <= 1024 / 512)
  // with fused 64-element Phase 1 & fused st=32..1 Wave32 merges!
  auto emit_coop_gt64 = [&](const std::string& pfx, bool is_i64) {
    auto emit_fin_elem = [&](const std::string& epfx, const std::string& r_ssa,
                             const std::string& ok, const std::string& okl,
                             const std::string& oi) {
      out << "                    %in_" << epfx << " = spirv.ULessThan " << r_ssa << ", %N : i32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %in_" << epfx << ", ^fi_" << epfx
          << ", ^fie_" << epfx << "\n"
          << "                    ^fi_" << epfx << ":\n"
          << "                      %op_" << epfx << " = spirv.ShiftRightLogical " << oi
          << ", %c16 : i32, i32\n"
          << "                      %di_" << epfx << " = spirv.IMul " << r_ssa
          << ", %inner_safe : i32\n"
          << "                      %do_" << epfx << " = spirv.IAdd %c_dbase, %di_" << epfx
          << " : i32\n";
      emit_store_key("fin_" + epfx, is_i64, "%do_" + epfx, ok, okl, oi);
      out << "                      spirv.mlir.selection {\n"
          << "                        spirv.BranchConditional %write_val, ^fv_" << epfx << ", ^fve_"
          << epfx << "\n"
          << "                      ^fv_" << epfx << ":\n"
          << "                        spirv.mlir.selection {\n"
          << "                          spirv.BranchConditional %need_val_stage, ^fvs_" << epfx
          << ", ^fvd_" << epfx << "\n"
          << "                        ^fvs_" << epfx << ":\n"
          << "                          %spi_" << epfx << " = spirv.AccessChain %sh_idx[" << r_ssa
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                          spirv.Store \"Workgroup\" %spi_" << epfx << ", %op_" << epfx
          << " : i32\n"
          << "                          spirv.Branch ^fvdm_" << epfx << "\n"
          << "                        ^fvd_" << epfx << ":\n"
          << "                          spirv.mlir.selection {\n"
          << "                            spirv.BranchConditional %identity_val, ^fvi_" << epfx
          << ", ^fvp_" << epfx << "\n"
          << "                          ^fvi_" << epfx << ":\n"
          << "                            %idv_" << epfx << " = spirv.CompositeConstruct %op_"
          << epfx << ", %c0 : (i32, i32) -> vector<2xi32>\n"
          << "                            %idp_" << epfx << " = spirv.AccessChain %b1_v2i[%c0, %do_"
          << epfx << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                            spirv.Store \"StorageBuffer\" %idp_" << epfx << ", %idv_"
          << epfx << " : vector<2xi32>\n"
          << "                            spirv.Branch ^fvip_" << epfx << "\n"
          << "                          ^fvp_" << epfx << ":\n"
          << "                            %si_" << epfx << " = spirv.IMul %op_" << epfx
          << ", %inner_safe : i32\n"
          << "                            %so_" << epfx << " = spirv.IAdd %c_sbase, %si_" << epfx
          << " : i32\n"
          << "                            %vp_" << epfx << " = spirv.AccessChain %b3_v2i[%c0, %so_"
          << epfx << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                            %vv_" << epfx << " = spirv.Load \"StorageBuffer\" %vp_"
          << epfx << " : vector<2xi32>\n"
          << "                            %dp_" << epfx << " = spirv.AccessChain %b1_v2i[%c0, %do_"
          << epfx << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                            spirv.Store \"StorageBuffer\" %dp_" << epfx << ", %vv_"
          << epfx << " : vector<2xi32>\n"
          << "                            spirv.Branch ^fvip_" << epfx << "\n"
          << "                          ^fvip_" << epfx << ":\n"
          << "                            spirv.mlir.merge\n"
          << "                          }\n"
          << "                          spirv.Branch ^fvdm_" << epfx << "\n"
          << "                        ^fvdm_" << epfx << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n"
          << "                        spirv.Branch ^fve_" << epfx << "\n"
          << "                      ^fve_" << epfx << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^fie_" << epfx << "\n"
          << "                    ^fie_" << epfx << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
    };

    // Phase 1: Fused 64-element Wave32 register sort -> store directly into LDS
    out << "          spirv.Store \"Function\" %v_b, %sg_id : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^p1h_" << pfx << "\n"
        << "          ^p1h_" << pfx << ":\n"
        << "            %p1b_" << pfx << " = spirv.Load \"Function\" %v_b : i32\n"
        << "            %p1ok_" << pfx << " = spirv.ULessThan %p1b_" << pfx << ", %n_blk64 : i32\n"
        << "            spirv.BranchConditional %p1ok_" << pfx << ", ^p1body_" << pfx << ", ^p1end_"
        << pfx << "\n"
        << "          ^p1body_" << pfx << ":\n"
        << "            %p1base_" << pfx << " = spirv.ShiftLeftLogical %p1b_" << pfx
        << ", %c6 : i32, i32\n"
        << "            %p1i0_" << pfx << " = spirv.IAdd %p1base_" << pfx << ", %lane : i32\n"
        << "            %p1i1_" << pfx << " = spirv.IAdd %p1i0_" << pfx << ", %c32 : i32\n"
        << "            %p1in0_" << pfx << " = spirv.ULessThan %p1i0_" << pfx << ", %N : i32\n"
        << "            %p1in1_" << pfx << " = spirv.ULessThan %p1i1_" << pfx << ", %N : i32\n"
        << "            spirv.Store \"Function\" %v_k0, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_kl0, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_i0, %c_m1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %p1in0_" << pfx << ", ^p1l0_" << pfx << ", ^p1l0e_"
        << pfx << "\n"
        << "            ^p1l0_" << pfx << ":\n"
        << "              %p1si0_" << pfx << " = spirv.IMul %p1i0_" << pfx << ", %inner_safe : i32\n"
        << "              %p1so0_" << pfx << " = spirv.IAdd %c_sbase, %p1si0_" << pfx << " : i32\n";
    emit_load_encode("p1a_" + pfx, is_i64, "%p1so0_" + pfx, "%p1i0_" + pfx, "%p1ka_" + pfx,
                     "%p1kla_" + pfx, "%p1ia_" + pfx);
    out << "              spirv.Store \"Function\" %v_k0, %p1ka_" << pfx << " : i32\n";
    if (is_i64) out << "              spirv.Store \"Function\" %v_kl0, %p1kla_" << pfx << " : i32\n";
    out << "              spirv.Store \"Function\" %v_i0, %p1ia_" << pfx << " : i32\n"
        << "              spirv.Branch ^p1l0e_" << pfx << "\n"
        << "            ^p1l0e_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Store \"Function\" %v_k1, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_kl1, %k_sent : i32\n"
        << "            spirv.Store \"Function\" %v_i1, %c_m1 : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %p1in1_" << pfx << ", ^p1l1_" << pfx << ", ^p1l1e_"
        << pfx << "\n"
        << "            ^p1l1_" << pfx << ":\n"
        << "              %p1si1_" << pfx << " = spirv.IMul %p1i1_" << pfx << ", %inner_safe : i32\n"
        << "              %p1so1_" << pfx << " = spirv.IAdd %c_sbase, %p1si1_" << pfx << " : i32\n";
    emit_load_encode("p1b_" + pfx, is_i64, "%p1so1_" + pfx, "%p1i1_" + pfx, "%p1kb_" + pfx,
                     "%p1klb_" + pfx, "%p1ib_" + pfx);
    out << "              spirv.Store \"Function\" %v_k1, %p1kb_" << pfx << " : i32\n";
    if (is_i64) out << "              spirv.Store \"Function\" %v_kl1, %p1klb_" << pfx << " : i32\n";
    out << "              spirv.Store \"Function\" %v_i1, %p1ib_" << pfx << " : i32\n"
        << "              spirv.Branch ^p1l1e_" << pfx << "\n"
        << "            ^p1l1e_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            %p1rk0_" << pfx << " = spirv.Load \"Function\" %v_k0 : i32\n"
        << "            %p1rkl0_" << pfx << " = spirv.Load \"Function\" %v_kl0 : i32\n"
        << "            %p1ri0_" << pfx << " = spirv.Load \"Function\" %v_i0 : i32\n"
        << "            %p1rk1_" << pfx << " = spirv.Load \"Function\" %v_k1 : i32\n"
        << "            %p1rkl1_" << pfx << " = spirv.Load \"Function\" %v_kl1 : i32\n"
        << "            %p1ri1_" << pfx << " = spirv.Load \"Function\" %v_i1 : i32\n";
    std::string p1s0k, p1s0kl, p1s0i, p1s1k, p1s1kl, p1s1i;
    emit_w32_sort("p1s0_" + pfx, is_i64, "%true_b", "%p1rk0_" + pfx, "%p1rkl0_" + pfx,
                  "%p1ri0_" + pfx, p1s0k, p1s0kl, p1s0i);
    emit_w32_sort("p1s1_" + pfx, is_i64, "%false_b", "%p1rk1_" + pfx, "%p1rkl1_" + pfx,
                  "%p1ri1_" + pfx, p1s1k, p1s1kl, p1s1i);
    out << "            %p1b1_" << pfx << " = spirv.BitwiseAnd %p1b_" << pfx << ", %c1 : i32\n"
        << "            %p1df_" << pfx << " = spirv.IEqual %p1b1_" << pfx << ", %c0 : i32\n";
    emit_better("p1x_" + pfx, is_i64, p1s0k, p1s0kl, p1s0i, p1s1k, p1s1kl, p1s1i, "%p1xb_" + pfx);
    out << "            %p1kp_" << pfx << " = spirv.LogicalEqual %p1df_" << pfx << ", %p1xb_" << pfx
        << " : i1\n"
        << "            %p1c0k_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s0k << ", "
        << p1s1k << " : i1, i32\n"
        << "            %p1c1k_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s1k << ", "
        << p1s0k << " : i1, i32\n"
        << "            %p1c0i_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s0i << ", "
        << p1s1i << " : i1, i32\n"
        << "            %p1c1i_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s1i << ", "
        << p1s0i << " : i1, i32\n";
    if (is_i64) {
      out << "            %p1c0kl_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s0kl
          << ", " << p1s1kl << " : i1, i32\n"
          << "            %p1c1kl_" << pfx << " = spirv.Select %p1kp_" << pfx << ", " << p1s1kl
          << ", " << p1s0kl << " : i1, i32\n";
    }
    std::string p1m0k, p1m0kl, p1m0i, p1m1k, p1m1kl, p1m1i;
    emit_w32_merge("p1m0_" + pfx, is_i64, "%p1df_" + pfx, "%p1c0k_" + pfx,
                   is_i64 ? ("%p1c0kl_" + pfx) : "%c0", "%p1c0i_" + pfx, p1m0k, p1m0kl, p1m0i);
    emit_w32_merge("p1m1_" + pfx, is_i64, "%p1df_" + pfx, "%p1c1k_" + pfx,
                   is_i64 ? ("%p1c1kl_" + pfx) : "%c0", "%p1c1i_" + pfx, p1m1k, p1m1kl, p1m1i);
    out << "            %p1pk0_" << pfx << " = spirv.AccessChain %sh_key[%p1i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "            %p1pi0_" << pfx << " = spirv.AccessChain %sh_idx[%p1i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "            %p1pk1_" << pfx << " = spirv.AccessChain %sh_key[%p1i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "            %p1pi1_" << pfx << " = spirv.AccessChain %sh_idx[%p1i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "            spirv.Store \"Workgroup\" %p1pk0_" << pfx << ", " << p1m0k << " : i32\n"
        << "            spirv.Store \"Workgroup\" %p1pi0_" << pfx << ", " << p1m0i << " : i32\n"
        << "            spirv.Store \"Workgroup\" %p1pk1_" << pfx << ", " << p1m1k << " : i32\n"
        << "            spirv.Store \"Workgroup\" %p1pi1_" << pfx << ", " << p1m1i << " : i32\n";
    if (is_i64) {
      out << "            %p1il0_" << pfx << " = spirv.IAdd %p1i0_" << pfx << ", %c512 : i32\n"
          << "            %p1il1_" << pfx << " = spirv.IAdd %p1i1_" << pfx << ", %c512 : i32\n"
          << "            %p1pkl0_" << pfx << " = spirv.AccessChain %sh_key[%p1il0_" << pfx << "] : "
          << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "            %p1pkl1_" << pfx << " = spirv.AccessChain %sh_key[%p1il1_" << pfx << "] : "
          << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "            spirv.Store \"Workgroup\" %p1pkl0_" << pfx << ", " << p1m0kl << " : i32\n"
          << "            spirv.Store \"Workgroup\" %p1pkl1_" << pfx << ", " << p1m1kl << " : i32\n";
    }
    out << "            spirv.Branch ^p1cont_" << pfx << "\n"
        << "          ^p1cont_" << pfx << ":\n"
        << "            %p1bn_" << pfx << " = spirv.IAdd %p1b_" << pfx << ", %c4 : i32\n"
        << "            spirv.Store \"Function\" %v_b, %p1bn_" << pfx << " : i32\n"
        << "            spirv.Branch ^p1h_" << pfx << "\n"
        << "          ^p1end_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        // UniformMemory here guarantees ALL key_in loads finish before ANY key_out store!
        << "          spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
        // Phase 2: Bitonic merge stages sz = 128, 256, ..., P (st >= 64 in LDS, st = 32..1 fused in Wave32!)
        << "          spirv.Store \"Function\" %v_sz, %c128 : i32\n"
        << "          spirv.mlir.loop {\n"
        << "            spirv.Branch ^szh_" << pfx << "\n"
        << "          ^szh_" << pfx << ":\n"
        << "            %sz_" << pfx << " = spirv.Load \"Function\" %v_sz : i32\n"
        << "            %szok_" << pfx << " = spirv.ULessThanEqual %sz_" << pfx << ", %P : i32\n"
        << "            spirv.BranchConditional %szok_" << pfx << ", ^szb_" << pfx << ", ^sze_"
        << pfx << "\n"
        << "          ^szb_" << pfx << ":\n"
        << "            %st0_" << pfx << " = spirv.ShiftRightLogical %sz_" << pfx << ", %c1 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_st, %st0_" << pfx << " : i32\n"
        << "            spirv.mlir.loop {\n"
        << "              spirv.Branch ^sth_" << pfx << "\n"
        << "            ^sth_" << pfx << ":\n"
        << "              %st_" << pfx << " = spirv.Load \"Function\" %v_st : i32\n"
        << "              %stok_" << pfx << " = spirv.UGreaterThanEqual %st_" << pfx
        << ", %c64 : i32\n"
        << "              spirv.BranchConditional %stok_" << pfx << ", ^stb_" << pfx << ", ^ste_"
        << pfx << "\n"
        << "            ^stb_" << pfx << ":\n"
        << "              %stm1_" << pfx << " = spirv.ISub %st_" << pfx << ", %c1 : i32\n"
        << "              spirv.Store \"Function\" %v_j, %tid : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^ph_" << pfx << "\n"
        << "              ^ph_" << pfx << ":\n"
        << "                %pp_" << pfx << " = spirv.Load \"Function\" %v_j : i32\n"
        << "                %ppok_" << pfx << " = spirv.ULessThan %pp_" << pfx << ", %half_P : i32\n"
        << "                spirv.BranchConditional %ppok_" << pfx << ", ^pb_" << pfx << ", ^pe_"
        << pfx << "\n"
        << "              ^pb_" << pfx << ":\n"
        << "                %lo_" << pfx << " = spirv.BitwiseAnd %pp_" << pfx << ", %stm1_" << pfx
        << " : i32\n"
        << "                %hi0_" << pfx << " = spirv.ISub %pp_" << pfx << ", %lo_" << pfx
        << " : i32\n"
        << "                %hi_" << pfx << " = spirv.ShiftLeftLogical %hi0_" << pfx
        << ", %c1 : i32, i32\n"
        << "                %ia_" << pfx << " = spirv.IAdd %hi_" << pfx << ", %lo_" << pfx
        << " : i32\n"
        << "                %ib_" << pfx << " = spirv.IAdd %ia_" << pfx << ", %st_" << pfx
        << " : i32\n"
        << "                %asz_" << pfx << " = spirv.BitwiseAnd %ia_" << pfx << ", %sz_" << pfx
        << " : i32\n"
        << "                %dfwd_" << pfx << " = spirv.IEqual %asz_" << pfx << ", %c0 : i32\n"
        << "                %pka_" << pfx << " = spirv.AccessChain %sh_key[%ia_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %pkb_" << pfx << " = spirv.AccessChain %sh_key[%ib_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %pia_" << pfx << " = spirv.AccessChain %sh_idx[%ia_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %pib_" << pfx << " = spirv.AccessChain %sh_idx[%ib_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %ka_" << pfx << " = spirv.Load \"Workgroup\" %pka_" << pfx << " : i32\n"
        << "                %kb_" << pfx << " = spirv.Load \"Workgroup\" %pkb_" << pfx << " : i32\n"
        << "                %xa_" << pfx << " = spirv.Load \"Workgroup\" %pia_" << pfx << " : i32\n"
        << "                %xb_" << pfx << " = spirv.Load \"Workgroup\" %pib_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                %ial_" << pfx << " = spirv.IAdd %ia_" << pfx << ", %c512 : i32\n"
          << "                %ibl_" << pfx << " = spirv.IAdd %ib_" << pfx << ", %c512 : i32\n"
          << "                %pkla_" << pfx << " = spirv.AccessChain %sh_key[%ial_" << pfx << "] : "
          << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %pklb_" << pfx << " = spirv.AccessChain %sh_key[%ibl_" << pfx << "] : "
          << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %kla_" << pfx << " = spirv.Load \"Workgroup\" %pkla_" << pfx << " : i32\n"
          << "                %klb_" << pfx << " = spirv.Load \"Workgroup\" %pklb_" << pfx << " : i32\n";
    }
    emit_better("cx_" + pfx, is_i64, "%ka_" + pfx, is_i64 ? ("%kla_" + pfx) : "%c0", "%xa_" + pfx,
                "%kb_" + pfx, is_i64 ? ("%klb_" + pfx) : "%c0", "%xb_" + pfx, "%ab_" + pfx);
    out << "                %kpa_" << pfx << " = spirv.LogicalEqual %dfwd_" << pfx << ", %ab_" << pfx
        << " : i1\n"
        << "                %nka_" << pfx << " = spirv.Select %kpa_" << pfx << ", %ka_" << pfx
        << ", %kb_" << pfx << " : i1, i32\n"
        << "                %nkb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %kb_" << pfx
        << ", %ka_" << pfx << " : i1, i32\n"
        << "                %nxa_" << pfx << " = spirv.Select %kpa_" << pfx << ", %xa_" << pfx
        << ", %xb_" << pfx << " : i1, i32\n"
        << "                %nxb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %xb_" << pfx
        << ", %xa_" << pfx << " : i1, i32\n"
        << "                spirv.Store \"Workgroup\" %pka_" << pfx << ", %nka_" << pfx << " : i32\n"
        << "                spirv.Store \"Workgroup\" %pkb_" << pfx << ", %nkb_" << pfx << " : i32\n"
        << "                spirv.Store \"Workgroup\" %pia_" << pfx << ", %nxa_" << pfx << " : i32\n"
        << "                spirv.Store \"Workgroup\" %pib_" << pfx << ", %nxb_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                %nkla_" << pfx << " = spirv.Select %kpa_" << pfx << ", %kla_" << pfx
          << ", %klb_" << pfx << " : i1, i32\n"
          << "                %nklb_" << pfx << " = spirv.Select %kpa_" << pfx << ", %klb_" << pfx
          << ", %kla_" << pfx << " : i1, i32\n"
          << "                spirv.Store \"Workgroup\" %pkla_" << pfx << ", %nkla_" << pfx
          << " : i32\n"
          << "                spirv.Store \"Workgroup\" %pklb_" << pfx << ", %nklb_" << pfx
          << " : i32\n";
    }
    out << "                spirv.Branch ^pc_" << pfx << "\n"
        << "              ^pc_" << pfx << ":\n"
        << "                %ppn_" << pfx << " = spirv.IAdd %pp_" << pfx << ", %c128 : i32\n"
        << "                spirv.Store \"Function\" %v_j, %ppn_" << pfx << " : i32\n"
        << "                spirv.Branch ^ph_" << pfx << "\n"
        << "              ^pe_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "              spirv.Branch ^stc_" << pfx << "\n"
        << "            ^stc_" << pfx << ":\n"
        << "              %stn_" << pfx << " = spirv.ShiftRightLogical %st_" << pfx
        << ", %c1 : i32, i32\n"
        << "              spirv.Store \"Function\" %v_st, %stn_" << pfx << " : i32\n"
        << "              spirv.Branch ^sth_" << pfx << "\n"
        << "            ^ste_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        // Fused st = 32..1 Wave32 merge (mid vs final!)
        << "            %last_sz_" << pfx << " = spirv.IEqual %sz_" << pfx << ", %P : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %last_sz_" << pfx << ", ^fin_" << pfx << ", ^mid_"
        << pfx << "\n"
        << "            ^mid_" << pfx << ":\n"
        << "              spirv.Store \"Function\" %v_b, %sg_id : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^m2h_" << pfx << "\n"
        << "              ^m2h_" << pfx << ":\n"
        << "                %m2b_" << pfx << " = spirv.Load \"Function\" %v_b : i32\n"
        << "                %m2ok_" << pfx << " = spirv.ULessThan %m2b_" << pfx << ", %n_blk64 : i32\n"
        << "                spirv.BranchConditional %m2ok_" << pfx << ", ^m2body_" << pfx
        << ", ^m2end_" << pfx << "\n"
        << "              ^m2body_" << pfx << ":\n"
        << "                %m2base_" << pfx << " = spirv.ShiftLeftLogical %m2b_" << pfx
        << ", %c6 : i32, i32\n"
        << "                %m2i0_" << pfx << " = spirv.IAdd %m2base_" << pfx << ", %lane : i32\n"
        << "                %m2i1_" << pfx << " = spirv.IAdd %m2i0_" << pfx << ", %c32 : i32\n"
        << "                %m2as_" << pfx << " = spirv.BitwiseAnd %m2base_" << pfx << ", %sz_"
        << pfx << " : i32\n"
        << "                %m2df_" << pfx << " = spirv.IEqual %m2as_" << pfx << ", %c0 : i32\n"
        << "                %m2pk0_" << pfx << " = spirv.AccessChain %sh_key[%m2i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %m2pi0_" << pfx << " = spirv.AccessChain %sh_idx[%m2i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %m2pk1_" << pfx << " = spirv.AccessChain %sh_key[%m2i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %m2pi1_" << pfx << " = spirv.AccessChain %sh_idx[%m2i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %m2k0_" << pfx << " = spirv.Load \"Workgroup\" %m2pk0_" << pfx << " : i32\n"
        << "                %m2x0_" << pfx << " = spirv.Load \"Workgroup\" %m2pi0_" << pfx << " : i32\n"
        << "                %m2k1_" << pfx << " = spirv.Load \"Workgroup\" %m2pk1_" << pfx << " : i32\n"
        << "                %m2x1_" << pfx << " = spirv.Load \"Workgroup\" %m2pi1_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                %m2il0_" << pfx << " = spirv.IAdd %m2i0_" << pfx << ", %c512 : i32\n"
          << "                %m2il1_" << pfx << " = spirv.IAdd %m2i1_" << pfx << ", %c512 : i32\n"
          << "                %m2pkl0_" << pfx << " = spirv.AccessChain %sh_key[%m2il0_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %m2pkl1_" << pfx << " = spirv.AccessChain %sh_key[%m2il1_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %m2kl0_" << pfx << " = spirv.Load \"Workgroup\" %m2pkl0_" << pfx
          << " : i32\n"
          << "                %m2kl1_" << pfx << " = spirv.Load \"Workgroup\" %m2pkl1_" << pfx
          << " : i32\n";
    }
    emit_better("m2x_" + pfx, is_i64, "%m2k0_" + pfx, is_i64 ? ("%m2kl0_" + pfx) : "%c0",
                "%m2x0_" + pfx, "%m2k1_" + pfx, is_i64 ? ("%m2kl1_" + pfx) : "%c0", "%m2x1_" + pfx,
                "%m2xb_" + pfx);
    out << "                %m2kp_" << pfx << " = spirv.LogicalEqual %m2df_" << pfx << ", %m2xb_"
        << pfx << " : i1\n"
        << "                %m2c0k_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2k0_" << pfx
        << ", %m2k1_" << pfx << " : i1, i32\n"
        << "                %m2c1k_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2k1_" << pfx
        << ", %m2k0_" << pfx << " : i1, i32\n"
        << "                %m2c0x_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2x0_" << pfx
        << ", %m2x1_" << pfx << " : i1, i32\n"
        << "                %m2c1x_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2x1_" << pfx
        << ", %m2x0_" << pfx << " : i1, i32\n";
    if (is_i64) {
      out << "                %m2c0kl_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2kl0_"
          << pfx << ", %m2kl1_" << pfx << " : i1, i32\n"
          << "                %m2c1kl_" << pfx << " = spirv.Select %m2kp_" << pfx << ", %m2kl1_"
          << pfx << ", %m2kl0_" << pfx << " : i1, i32\n";
    }
    std::string m2o0k, m2o0kl, m2o0i, m2o1k, m2o1kl, m2o1i;
    emit_w32_merge("m2a_" + pfx, is_i64, "%m2df_" + pfx, "%m2c0k_" + pfx,
                   is_i64 ? ("%m2c0kl_" + pfx) : "%c0", "%m2c0x_" + pfx, m2o0k, m2o0kl, m2o0i);
    emit_w32_merge("m2b_" + pfx, is_i64, "%m2df_" + pfx, "%m2c1k_" + pfx,
                   is_i64 ? ("%m2c1kl_" + pfx) : "%c0", "%m2c1x_" + pfx, m2o1k, m2o1kl, m2o1i);
    out << "                spirv.Store \"Workgroup\" %m2pk0_" << pfx << ", " << m2o0k << " : i32\n"
        << "                spirv.Store \"Workgroup\" %m2pi0_" << pfx << ", " << m2o0i << " : i32\n"
        << "                spirv.Store \"Workgroup\" %m2pk1_" << pfx << ", " << m2o1k << " : i32\n"
        << "                spirv.Store \"Workgroup\" %m2pi1_" << pfx << ", " << m2o1i << " : i32\n";
    if (is_i64) {
      out << "                spirv.Store \"Workgroup\" %m2pkl0_" << pfx << ", " << m2o0kl << " : i32\n"
          << "                spirv.Store \"Workgroup\" %m2pkl1_" << pfx << ", " << m2o1kl << " : i32\n";
    }
    out << "                spirv.Branch ^m2c_" << pfx << "\n"
        << "              ^m2c_" << pfx << ":\n"
        << "                %m2bn_" << pfx << " = spirv.IAdd %m2b_" << pfx << ", %c4 : i32\n"
        << "                spirv.Store \"Function\" %v_b, %m2bn_" << pfx << " : i32\n"
        << "                spirv.Branch ^m2h_" << pfx << "\n"
        << "              ^m2end_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n"
        << "              spirv.Branch ^fmd_" << pfx << "\n"
        // Final stage (sz == P): fused st = 32..1 merge + direct key_out writeback!
        << "            ^fin_" << pfx << ":\n"
        << "              spirv.Store \"Function\" %v_b, %sg_id : i32\n"
        << "              spirv.mlir.loop {\n"
        << "                spirv.Branch ^f2h_" << pfx << "\n"
        << "              ^f2h_" << pfx << ":\n"
        << "                %f2b_" << pfx << " = spirv.Load \"Function\" %v_b : i32\n"
        << "                %f2ok_" << pfx << " = spirv.ULessThan %f2b_" << pfx << ", %n_blk64 : i32\n"
        << "                spirv.BranchConditional %f2ok_" << pfx << ", ^f2body_" << pfx
        << ", ^f2end_" << pfx << "\n"
        << "              ^f2body_" << pfx << ":\n"
        << "                %f2base_" << pfx << " = spirv.ShiftLeftLogical %f2b_" << pfx
        << ", %c6 : i32, i32\n"
        << "                %f2i0_" << pfx << " = spirv.IAdd %f2base_" << pfx << ", %lane : i32\n"
        << "                %f2i1_" << pfx << " = spirv.IAdd %f2i0_" << pfx << ", %c32 : i32\n"
        << "                %f2pk0_" << pfx << " = spirv.AccessChain %sh_key[%f2i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %f2pi0_" << pfx << " = spirv.AccessChain %sh_idx[%f2i0_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %f2pk1_" << pfx << " = spirv.AccessChain %sh_key[%f2i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %f2pi1_" << pfx << " = spirv.AccessChain %sh_idx[%f2i1_" << pfx << "] : "
        << wg1024 << ", i32 -> " << pWgI32 << "\n"
        << "                %f2k0_" << pfx << " = spirv.Load \"Workgroup\" %f2pk0_" << pfx << " : i32\n"
        << "                %f2x0_" << pfx << " = spirv.Load \"Workgroup\" %f2pi0_" << pfx << " : i32\n"
        << "                %f2k1_" << pfx << " = spirv.Load \"Workgroup\" %f2pk1_" << pfx << " : i32\n"
        << "                %f2x1_" << pfx << " = spirv.Load \"Workgroup\" %f2pi1_" << pfx << " : i32\n";
    if (is_i64) {
      out << "                %f2il0_" << pfx << " = spirv.IAdd %f2i0_" << pfx << ", %c512 : i32\n"
          << "                %f2il1_" << pfx << " = spirv.IAdd %f2i1_" << pfx << ", %c512 : i32\n"
          << "                %f2pkl0_" << pfx << " = spirv.AccessChain %sh_key[%f2il0_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %f2pkl1_" << pfx << " = spirv.AccessChain %sh_key[%f2il1_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                %f2kl0_" << pfx << " = spirv.Load \"Workgroup\" %f2pkl0_" << pfx
          << " : i32\n"
          << "                %f2kl1_" << pfx << " = spirv.Load \"Workgroup\" %f2pkl1_" << pfx
          << " : i32\n";
    }
    emit_better("f2x_" + pfx, is_i64, "%f2k0_" + pfx, is_i64 ? ("%f2kl0_" + pfx) : "%c0",
                "%f2x0_" + pfx, "%f2k1_" + pfx, is_i64 ? ("%f2kl1_" + pfx) : "%c0", "%f2x1_" + pfx,
                "%f2xb_" + pfx);
    out << "                %f2c0k_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2k0_" << pfx
        << ", %f2k1_" << pfx << " : i1, i32\n"
        << "                %f2c1k_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2k1_" << pfx
        << ", %f2k0_" << pfx << " : i1, i32\n"
        << "                %f2c0x_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2x0_" << pfx
        << ", %f2x1_" << pfx << " : i1, i32\n"
        << "                %f2c1x_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2x1_" << pfx
        << ", %f2x0_" << pfx << " : i1, i32\n";
    if (is_i64) {
      out << "                %f2c0kl_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2kl0_"
          << pfx << ", %f2kl1_" << pfx << " : i1, i32\n"
          << "                %f2c1kl_" << pfx << " = spirv.Select %f2xb_" << pfx << ", %f2kl1_"
          << pfx << ", %f2kl0_" << pfx << " : i1, i32\n";
    }
    std::string f2o0k, f2o0kl, f2o0i, f2o1k, f2o1kl, f2o1i;
    emit_w32_merge("f2a_" + pfx, is_i64, "%true_b", "%f2c0k_" + pfx,
                   is_i64 ? ("%f2c0kl_" + pfx) : "%c0", "%f2c0x_" + pfx, f2o0k, f2o0kl, f2o0i);
    emit_fin_elem("a_" + pfx, "%f2i0_" + pfx, f2o0k, f2o0kl, f2o0i);
    emit_w32_merge("f2b_" + pfx, is_i64, "%true_b", "%f2c1k_" + pfx,
                   is_i64 ? ("%f2c1kl_" + pfx) : "%c0", "%f2c1x_" + pfx, f2o1k, f2o1kl, f2o1i);
    emit_fin_elem("b_" + pfx, "%f2i1_" + pfx, f2o1k, f2o1kl, f2o1i);
    out << "                spirv.Branch ^f2c_" << pfx << "\n"
        << "              ^f2c_" << pfx << ":\n"
        << "                %f2bn_" << pfx << " = spirv.IAdd %f2b_" << pfx << ", %c4 : i32\n"
        << "                spirv.Store \"Function\" %v_b, %f2bn_" << pfx << " : i32\n"
        << "                spirv.Branch ^f2h_" << pfx << "\n"
        << "              ^f2end_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        // In-place safe val_in -> val_out epilogue (ONLY when !skip_val && !identity && !val_disjoint)
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %need_val_stage, ^vst_" << pfx << ", ^vste_"
        << pfx << "\n"
        << "              ^vst_" << pfx << ":\n"
        << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>\n";
    if (is_i64) {
      // N <= 512: @shKey[0..511]=lo, @shKey[512..1023]=hi (0 extra VGPRs!)
      out << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^vs1h_" << pfx << "\n"
          << "                ^vs1h_" << pfx << ":\n"
          << "                  %vs1r_" << pfx << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                  %vs1ok_" << pfx << " = spirv.ULessThan %vs1r_" << pfx << ", %N : i32\n"
          << "                  spirv.BranchConditional %vs1ok_" << pfx << ", ^vs1b_" << pfx
          << ", ^vs1e_" << pfx << "\n"
          << "                ^vs1b_" << pfx << ":\n"
          << "                  %vs1pi_" << pfx << " = spirv.AccessChain %sh_idx[%vs1r_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                  %vs1op_" << pfx << " = spirv.Load \"Workgroup\" %vs1pi_" << pfx
          << " : i32\n"
          << "                  %vs1si_" << pfx << " = spirv.IMul %vs1op_" << pfx
          << ", %inner_safe : i32\n"
          << "                  %vs1so_" << pfx << " = spirv.IAdd %c_sbase, %vs1si_" << pfx
          << " : i32\n"
          << "                  %vs1vp_" << pfx << " = spirv.AccessChain %b3_v2i[%c0, %vs1so_"
          << pfx << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %vs1vv_" << pfx << " = spirv.Load \"StorageBuffer\" %vs1vp_" << pfx
          << " : vector<2xi32>\n"
          << "                  %vs1lo_" << pfx << " = spirv.CompositeExtract %vs1vv_" << pfx
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %vs1hi_" << pfx << " = spirv.CompositeExtract %vs1vv_" << pfx
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %vs1hix_" << pfx << " = spirv.IAdd %vs1r_" << pfx << ", %c512 : i32\n"
          << "                  %vs1pl_" << pfx << " = spirv.AccessChain %sh_key[%vs1r_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                  %vs1ph_" << pfx << " = spirv.AccessChain %sh_key[%vs1hix_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                  spirv.Store \"Workgroup\" %vs1pl_" << pfx << ", %vs1lo_" << pfx
          << " : i32\n"
          << "                  spirv.Store \"Workgroup\" %vs1ph_" << pfx << ", %vs1hi_" << pfx
          << " : i32\n"
          << "                  spirv.Branch ^vs1c_" << pfx << "\n"
          << "                ^vs1c_" << pfx << ":\n"
          << "                  %vs1rn_" << pfx << " = spirv.IAdd %vs1r_" << pfx << ", %c128 : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %vs1rn_" << pfx << " : i32\n"
          << "                  spirv.Branch ^vs1h_" << pfx << "\n"
          << "                ^vs1e_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n"
          << "                spirv.Store \"Function\" %v_j, %tid : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^vs2h_" << pfx << "\n"
          << "                ^vs2h_" << pfx << ":\n"
          << "                  %vs2r_" << pfx << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                  %vs2ok_" << pfx << " = spirv.ULessThan %vs2r_" << pfx << ", %N : i32\n"
          << "                  spirv.BranchConditional %vs2ok_" << pfx << ", ^vs2b_" << pfx
          << ", ^vs2e_" << pfx << "\n"
          << "                ^vs2b_" << pfx << ":\n"
          << "                  %vs2hix_" << pfx << " = spirv.IAdd %vs2r_" << pfx << ", %c512 : i32\n"
          << "                  %vs2pl_" << pfx << " = spirv.AccessChain %sh_key[%vs2r_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                  %vs2ph_" << pfx << " = spirv.AccessChain %sh_key[%vs2hix_" << pfx
          << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
          << "                  %vs2lo_" << pfx << " = spirv.Load \"Workgroup\" %vs2pl_" << pfx
          << " : i32\n"
          << "                  %vs2hi_" << pfx << " = spirv.Load \"Workgroup\" %vs2ph_" << pfx
          << " : i32\n"
          << "                  %vs2di_" << pfx << " = spirv.IMul %vs2r_" << pfx
          << ", %inner_safe : i32\n"
          << "                  %vs2do_" << pfx << " = spirv.IAdd %c_dbase, %vs2di_" << pfx
          << " : i32\n"
          << "                  %vs2vv_" << pfx << " = spirv.CompositeConstruct %vs2lo_" << pfx
          << ", %vs2hi_" << pfx << " : (i32, i32) -> vector<2xi32>\n"
          << "                  %vs2dp_" << pfx << " = spirv.AccessChain %b1_v2i[%c0, %vs2do_"
          << pfx << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  spirv.Store \"StorageBuffer\" %vs2dp_" << pfx << ", %vs2vv_" << pfx
          << " : vector<2xi32>\n"
          << "                  spirv.Branch ^vs2c_" << pfx << "\n"
          << "                ^vs2c_" << pfx << ":\n"
          << "                  %vs2rn_" << pfx << " = spirv.IAdd %vs2r_" << pfx << ", %c128 : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %vs2rn_" << pfx << " : i32\n"
          << "                  spirv.Branch ^vs2h_" << pfx << "\n"
          << "                ^vs2e_" << pfx << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n";
    } else {
      // N <= 1024: single 8B v2i load/store per element using @shKey[r]=lo + 8-VGPR %v_svhi_0..7=hi!
      const char* const koffs[8] = {"%c0",   "%c128", "%c256", "%c384",
                                    "%c512", "%c640", "%c768", "%c896"};
      for (int k = 0; k < 8; ++k) {
        const std::string ks = pfx + "_r" + std::to_string(k);
        out << "                %vr_" << ks << " = spirv.IAdd %tid, " << koffs[k] << " : i32\n"
            << "                %vok_" << ks << " = spirv.ULessThan %vr_" << ks << ", %N : i32\n"
            << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %vok_" << ks << ", ^vrl_" << ks
            << ", ^vrle_" << ks << "\n"
            << "                ^vrl_" << ks << ":\n"
            << "                  %vpi_" << ks << " = spirv.AccessChain %sh_idx[%vr_" << ks
            << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
            << "                  %vop_" << ks << " = spirv.Load \"Workgroup\" %vpi_" << ks
            << " : i32\n"
            << "                  %vsi_" << ks << " = spirv.IMul %vop_" << ks
            << ", %inner_safe : i32\n"
            << "                  %vso_" << ks << " = spirv.IAdd %c_sbase, %vsi_" << ks << " : i32\n"
            << "                  %vvp_" << ks << " = spirv.AccessChain %b3_v2i[%c0, %vso_" << ks
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                  %vvv_" << ks << " = spirv.Load \"StorageBuffer\" %vvp_" << ks
            << " : vector<2xi32>\n"
            << "                  %vlo_" << ks << " = spirv.CompositeExtract %vvv_" << ks
            << "[0 : i32] : vector<2xi32>\n"
            << "                  %vhi_" << ks << " = spirv.CompositeExtract %vvv_" << ks
            << "[1 : i32] : vector<2xi32>\n"
            << "                  %vpl_" << ks << " = spirv.AccessChain %sh_key[%vr_" << ks
            << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
            << "                  spirv.Store \"Workgroup\" %vpl_" << ks << ", %vlo_" << ks
            << " : i32\n"
            << "                  spirv.Store \"Function\" %v_svhi_" << k << ", %vhi_" << ks
            << " : i32\n"
            << "                  spirv.Branch ^vrle_" << ks << "\n"
            << "                ^vrle_" << ks << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n";
      }
      out << "                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|UniformMemory|WorkgroupMemory>\n";
      for (int k = 0; k < 8; ++k) {
        const std::string ks = pfx + "_w" + std::to_string(k);
        const std::string rs = pfx + "_r" + std::to_string(k);
        out << "                spirv.mlir.selection {\n"
            << "                  spirv.BranchConditional %vok_" << rs << ", ^vwl_" << ks
            << ", ^vwle_" << ks << "\n"
            << "                ^vwl_" << ks << ":\n"
            << "                  %wpl_" << ks << " = spirv.AccessChain %sh_key[%vr_" << rs
            << "] : " << wg1024 << ", i32 -> " << pWgI32 << "\n"
            << "                  %wlo_" << ks << " = spirv.Load \"Workgroup\" %wpl_" << ks
            << " : i32\n"
            << "                  %whi_" << ks << " = spirv.Load \"Function\" %v_svhi_" << k
            << " : i32\n"
            << "                  %wdi_" << ks << " = spirv.IMul %vr_" << rs
            << ", %inner_safe : i32\n"
            << "                  %wdo_" << ks << " = spirv.IAdd %c_dbase, %wdi_" << ks << " : i32\n"
            << "                  %wvv_" << ks << " = spirv.CompositeConstruct %wlo_" << ks
            << ", %whi_" << ks << " : (i32, i32) -> vector<2xi32>\n"
            << "                  %wdp_" << ks << " = spirv.AccessChain %b1_v2i[%c0, %wdo_" << ks
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                  spirv.Store \"StorageBuffer\" %wdp_" << ks << ", %wvv_" << ks
            << " : vector<2xi32>\n"
            << "                  spirv.Branch ^vwle_" << ks << "\n"
            << "                ^vwle_" << ks << ":\n"
            << "                  spirv.mlir.merge\n"
            << "                }\n";
      }
    }
    out << "                spirv.Branch ^vste_" << pfx << "\n"
        << "              ^vste_" << pfx << ":\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^fmd_" << pfx << "\n"
        << "            ^fmd_" << pfx << ":\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^szc_" << pfx << "\n"
        << "          ^szc_" << pfx << ":\n"
        << "            %szn_" << pfx << " = spirv.ShiftLeftLogical %sz_" << pfx << ", %c1 : i32, i32\n"
        << "            spirv.Store \"Function\" %v_sz, %szn_" << pfx << " : i32\n"
        << "            spirv.Branch ^szh_" << pfx << "\n"
        << "          ^sze_" << pfx << ":\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  };

  out << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %ok_all, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %n_le64 = spirv.ULessThanEqual %N, %c64 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %n_le64, ^br_wave, ^br_coop\n"
      // Path A: N <= 64 (4 rows/WG, 1 Wave32/row, 0 LDS touches!)
      << "      ^br_wave:\n"
      << "        %w4 = spirv.ShiftLeftLogical %wid, %c2 : i32, i32\n"
      << "        %w_row = spirv.IAdd %w4, %sg_id : i32\n"
      << "        %w_ok = spirv.ULessThan %w_row, %total_rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %w_ok, ^w_go, ^w_end\n"
      << "        ^w_go:\n"
      << "          %w_out = spirv.UDiv %w_row, %inner_safe : i32\n"
      << "          %w_in = spirv.UMod %w_row, %inner_safe : i32\n"
      << "          %w_sb0 = spirv.IMul %w_out, %src_os : i32\n"
      << "          %w_sbase = spirv.IAdd %w_sb0, %w_in : i32\n"
      << "          %w_db0 = spirv.IMul %w_out, %dst_os : i32\n"
      << "          %w_dbase = spirv.IAdd %w_db0, %w_in : i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_i64, ^w_k64, ^w_k32\n"
      << "          ^w_k64:\n";
  emit_wave_le64("wk64", true);
  out << "            spirv.Branch ^w_kd\n"
      << "          ^w_k32:\n";
  emit_wave_le64("wk32", false);
  out << "            spirv.Branch ^w_kd\n"
      << "          ^w_kd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^w_end\n"
      << "        ^w_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^br_done\n"
      // Path B: 64 < N <= max_n (1 row/WG -> full CU utilization, exact 8 KB LDS!)
      << "      ^br_coop:\n"
      << "        %c_ok = spirv.ULessThan %wid, %total_rows : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %c_ok, ^c_go, ^c_end\n"
      << "        ^c_go:\n"
      << "          %c_out = spirv.UDiv %wid, %inner_safe : i32\n"
      << "          %c_in = spirv.UMod %wid, %inner_safe : i32\n"
      << "          %c_sb0 = spirv.IMul %c_out, %src_os : i32\n"
      << "          %c_sbase = spirv.IAdd %c_sb0, %c_in : i32\n"
      << "          %c_db0 = spirv.IMul %c_out, %dst_os : i32\n"
      << "          %c_dbase = spirv.IAdd %c_db0, %c_in : i32\n"
      << "          %le128 = spirv.ULessThanEqual %N, %c128 : i32\n"
      << "          %le256 = spirv.ULessThanEqual %N, %c256 : i32\n"
      << "          %le512 = spirv.ULessThanEqual %N, %c512 : i32\n"
      << "          %p0 = spirv.Select %le512, %c512, %c1024 : i1, i32\n"
      << "          %p1 = spirv.Select %le256, %c256, %p0 : i1, i32\n"
      << "          %P = spirv.Select %le128, %c128, %p1 : i1, i32\n"
      << "          %n_blk64 = spirv.ShiftRightLogical %P, %c6 : i32, i32\n"
      << "          %half_P = spirv.ShiftRightLogical %P, %c1 : i32, i32\n"
      << "          spirv.mlir.selection {\n"
      << "            spirv.BranchConditional %dt_i64, ^c_k64, ^c_k32\n"
      << "          ^c_k64:\n";
  emit_coop_gt64("ck64", true);
  out << "            spirv.Branch ^c_kd\n"
      << "          ^c_k32:\n";
  emit_coop_gt64("ck32", false);
  out << "            spirv.Branch ^c_kd\n"
      << "          ^c_kd:\n"
      << "            spirv.mlir.merge\n"
      << "          }\n"
      << "          spirv.Branch ^c_end\n"
      << "        ^c_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^br_done\n"
      << "      ^br_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, @shKey, @shIdx, "
      << "@arg0_i32, @arg0_i16, @arg0_v2i, @arg1_v2i, @arg2_i32, @arg2_i16, @arg2_v2i, @arg3_v2i, "
      << "@arg4, @arg5, @arg6, @arg7, @arg8, @arg9\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 2 & 3: metaflux_general_adap_maxpool2d_{fwd,bwd}
// =============================================================================
std::string build_b206_adap_maxpool2d_spirv_mlir(const compiler::Kernel& kernel, bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbI32Arr =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i32, stride=4> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV2F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xf32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << (!is_bwd ? "GroupNonUniform, GroupNonUniformShuffle, " : "")
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg1_v2i bind(0, 1) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg2_f32 bind(0, 2) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg2_i16 bind(0, 2) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_i32 bind(0, 2) {non_writable} : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg2_v2f bind(0, 2) {non_writable} : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v4f bind(0, 2) {non_writable} : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n";
  } else {
    out << "  spirv.GlobalVariable @arg0_i32 bind(0, 0) : " << sbI32Arr << "\n"
        << "  spirv.GlobalVariable @arg0_v2f bind(0, 0) : " << sbV2F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
        << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n"
        << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
        << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
        << "  spirv.GlobalVariable @arg2_v2i bind(0, 2) {non_writable} : " << sbV2I32 << "\n";
  }
  for (int i = 3; i < 7; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n"
      << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
      << "    %v_maxidx = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
      << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n";
  if (is_bwd) {
    for (int k = 0; k < 4; ++k) {
      out << "    %v_a" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  }
  out << "    %c_m1 = spirv.Constant -1 : i32\n"
      << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c9 = spirv.Constant 9 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c31 = spirv.Constant 31 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %c_ninf_bits = spirv.Constant -8388608 : i32\n"
      << "    %neginf_f = spirv.Bitcast %c_ninf_bits : i32 to f32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n";
  if (!is_bwd) {
    out << "    %b1_v2i = spirv.mlir.addressof @arg1_v2i : " << sbV2I32 << "\n"
        << "    %b2_f32 = spirv.mlir.addressof @arg2_f32 : " << sbF32 << "\n"
        << "    %b2_i16 = spirv.mlir.addressof @arg2_i16 : " << sbI16 << "\n"
        << "    %b2_i32 = spirv.mlir.addressof @arg2_i32 : " << sbI32Arr << "\n"
        << "    %b2_v2f = spirv.mlir.addressof @arg2_v2f : " << sbV2F32 << "\n"
        << "    %b2_v4f = spirv.mlir.addressof @arg2_v4f : " << sbV4F32 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n";
  } else {
    out << "    %b0_i32 = spirv.mlir.addressof @arg0_i32 : " << sbI32Arr << "\n"
        << "    %b0_v2f = spirv.mlir.addressof @arg0_v2f : " << sbV2F32 << "\n"
        << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
        << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n"
        << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
        << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
        << "    %b2_v2i = spirv.mlir.addressof @arg2_v2i : " << sbV2I32 << "\n";
  }
  const char* const sn[4] = {"total_items", "flags", "pack_hw", "pack_ohw"};
  for (int i = 0; i < 4; ++i) {
    out << "    %p" << (3 + i) << " = spirv.mlir.addressof @arg" << (3 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (3 + i) << "_0 = spirv.AccessChain %p" << (3 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (3 + i) << "_0 : i32\n";
  }

  out << "    %H = spirv.ShiftRightLogical %pack_hw, %c16 : i32, i32\n"
      << "    %W = spirv.BitwiseAnd %pack_hw, %c_ffff : i32\n"
      << "    %oH = spirv.ShiftRightLogical %pack_ohw, %c16 : i32, i32\n"
      << "    %oW = spirv.BitwiseAnd %pack_ohw, %c_ffff : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %d0_ok = spirv.LogicalAnd %h_nz, %w_nz : i1\n"
      << "    %d1_ok = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %d_ok = spirv.LogicalAnd %d0_ok, %d1_ok : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %d_ok, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %gap_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %gap_b = spirv.BitwiseAnd %gap_sh, %c1 : i32\n"
      << "      %is_gap = spirv.INotEqual %gap_b, %c0 : i32\n"
      << "      %f2x_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %f2x_b = spirv.BitwiseAnd %f2x_sh, %c1 : i32\n"
      << "      %is_2x = spirv.INotEqual %f2x_b, %c0 : i32\n"
      << "      %fw4_sh = spirv.ShiftRightLogical %flags, %c9 : i32, i32\n"
      << "      %fw4_b = spirv.BitwiseAnd %fw4_sh, %c1 : i32\n"
      << "      %is_w4 = spirv.INotEqual %fw4_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_gap, ^gap_br, ^nongap_br\n"
      // Fast Path 1: Global MaxPool (oH == 1 && oW == 1), 8 lanes/ch, 16 ch/WG!
      << "      ^gap_br:\n"
      << "        %g_lane = spirv.BitwiseAnd %tid, %c7 : i32\n"
      << "        %g_sub = spirv.ShiftRightLogical %tid, %c3 : i32, i32\n"
      << "        %g_cb = spirv.ShiftLeftLogical %wid, %c4 : i32, i32\n"
      << "        %g_ch = spirv.IAdd %g_cb, %g_sub : i32\n"
      << "        %g_ok = spirv.ULessThan %g_ch, %total_items : i32\n"
      << "        %g_hwm3 = spirv.BitwiseAnd %HW, %c3 : i32\n"
      << "        %g_hw4 = spirv.IEqual %g_hwm3, %c0 : i32\n"
      << "        %g_hwq = spirv.ShiftRightLogical %HW, %c2 : i32, i32\n";

  if (!is_bwd) {
    // Helper: sequential update (idx > cur_idx strictly)
    auto emit_seq_upd = [&](const std::string& tp, const std::string& v_ssa,
                            const std::string& i_ssa, std::string& cv, std::string& ci) {
      out << "                %fs_" << tp << " = spirv.SLessThan " << ci << ", %c0 : i32\n"
          << "                %gt_" << tp << " = spirv.FOrdGreaterThan " << v_ssa << ", " << cv
          << " : f32\n"
          << "                %vn_" << tp << " = spirv.FUnordNotEqual " << v_ssa << ", " << v_ssa
          << " : f32\n"
          << "                %mo_" << tp << " = spirv.FOrdEqual " << cv << ", " << cv << " : f32\n"
          << "                %fn_" << tp << " = spirv.LogicalAnd %vn_" << tp << ", %mo_" << tp
          << " : i1\n"
          << "                %b0_" << tp << " = spirv.LogicalOr %fs_" << tp << ", %gt_" << tp
          << " : i1\n"
          << "                %bt_" << tp << " = spirv.LogicalOr %b0_" << tp << ", %fn_" << tp
          << " : i1\n"
          << "                %nv_" << tp << " = spirv.Select %bt_" << tp << ", " << v_ssa << ", "
          << cv << " : i1, f32\n"
          << "                %ni_" << tp << " = spirv.Select %bt_" << tp << ", " << i_ssa << ", "
          << ci << " : i1, i32\n";
      cv = "%nv_" + tp;
      ci = "%ni_" + tp;
    };

    out << "        %g_ip = spirv.IMul %g_ch, %HW : i32\n"
        << "        %g_vp = spirv.IMul %g_ch, %g_hwq : i32\n"
        << "        spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
        << "        spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gf_go, ^gf_goe\n"
        << "        ^gf_go:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gf_f32, ^gf_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gf32" : (dm == 1 ? "gfbf" : "gf16");
      if (dm == 0) {
        out << "          ^gf_f32:\n";
      } else if (dm == 1) {
        out << "          ^gf_16:\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %dt_bf, ^gf_bf, ^gf_f16\n"
            << "            ^gf_bf:\n";
      } else {
        out << "            ^gf_f16:\n";
      }
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %g_hw4, ^" << tag << "_v, ^" << tag << "_s\n"
          << "            ^" << tag << "_v:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vlh:\n"
          << "                %gi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %gl_" << tag << " = spirv.ULessThan %gi_" << tag << ", %g_hwq : i32\n"
          << "                spirv.BranchConditional %gl_" << tag << ", ^" << tag << "_vlb, ^"
          << tag << "_vle\n"
          << "              ^" << tag << "_vlb:\n"
          << "                %gv_" << tag << " = spirv.IAdd %g_vp, %gi_" << tag << " : i32\n"
          << "                %gb_" << tag << " = spirv.ShiftLeftLogical %gi_" << tag
          << ", %c2 : i32, i32\n";
      std::string xv[4];
      if (dm == 0) {
        out << "                %gp_" << tag << " = spirv.AccessChain %b2_v4f[%c0, %gv_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<4xf32>\n";
        for (int k = 0; k < 4; ++k) {
          xv[k] = "%x" + std::to_string(k) + "_" + tag;
          out << "                " << xv[k] << " = spirv.CompositeExtract %vx_" << tag << "[" << k
              << " : i32] : vector<4xf32>\n";
        }
      } else {
        out << "                %gp_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %gv_" << tag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                %vx_" << tag << " = spirv.Load \"StorageBuffer\" %gp_" << tag
            << " : vector<2xi32>\n"
            << "                %w0_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[0 : i32] : vector<2xi32>\n"
            << "                %w1_" << tag << " = spirv.CompositeExtract %vx_" << tag
            << "[1 : i32] : vector<2xi32>\n";
        for (int k = 0; k < 4; ++k) xv[k] = "%x" + std::to_string(k) + "_" + tag;
        b206::emit_unpack_word_16(out, tag + "0", dm, "%w0_" + tag, xv[0], xv[1]);
        b206::emit_unpack_word_16(out, tag + "1", dm, "%w1_" + tag, xv[2], xv[3]);
      }
      out << "                %cv0_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %ci0_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      std::string cv = "%cv0_" + tag, ci = "%ci0_" + tag;
      for (int k = 0; k < 4; ++k) {
        const std::string ik = "%ix" + std::to_string(k) + "_" + tag;
        if (k == 0) {
          out << "                " << ik << " = spirv.IAdd %gb_" << tag << ", %c0 : i32\n";
        } else {
          out << "                " << ik << " = spirv.IAdd %gb_" << tag << ", %c" << k
              << " : i32\n";
        }
        emit_seq_upd(tag + "_v" + std::to_string(k), xv[k], ik, cv, ci);
      }
      out << "                spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
          << "                spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlc\n"
          << "              ^" << tag << "_vlc:\n"
          << "                %gin_" << tag << " = spirv.IAdd %gi_" << tag << ", %c8 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %gin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_s:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_slh:\n"
          << "                %sgi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %sgl_" << tag << " = spirv.ULessThan %sgi_" << tag << ", %HW : i32\n"
          << "                spirv.BranchConditional %sgl_" << tag << ", ^" << tag << "_slb, ^"
          << tag << "_sle\n"
          << "              ^" << tag << "_slb:\n"
          << "                %sge_" << tag << " = spirv.IAdd %g_ip, %sgi_" << tag << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "sc", dm, "%b2_f32", "%b2_i16", "%sge_" + tag,
                              "%sxv_" + tag);
      out << "                %scv_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                %sci_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      std::string scv = "%scv_" + tag, sci = "%sci_" + tag;
      emit_seq_upd(tag + "_s", "%sxv_" + tag, "%sgi_" + tag, scv, sci);
      out << "                spirv.Store \"Function\" %v_acc, " << scv << " : f32\n"
          << "                spirv.Store \"Function\" %v_maxidx, " << sci << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slc\n"
          << "              ^" << tag << "_slc:\n"
          << "                %sgin_" << tag << " = spirv.IAdd %sgi_" << tag << ", %c8 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %sgin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_sle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_d:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      if (dm == 0) {
        out << "            spirv.Branch ^gf_dt_d\n";
      } else if (dm == 1) {
        out << "              spirv.Branch ^gf_16_d\n";
      } else {
        out << "              spirv.Branch ^gf_16_d\n"
            << "            ^gf_16_d:\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^gf_dt_d\n";
      }
    }
    out << "          ^gf_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gf_goe\n"
        << "        ^gf_goe:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        // Exact total-order ShuffleXor reduction across 8 lanes (masks 4, 2, 1)!
        << "        %grv_0 = spirv.Load \"Function\" %v_acc : f32\n"
        << "        %gri_0 = spirv.Load \"Function\" %v_maxidx : i32\n";
    const char* const rmasks[3] = {"%c4", "%c2", "%c1"};
    for (int rs = 0; rs < 3; ++rs) {
      const std::string c = std::to_string(rs), n = std::to_string(rs + 1);
      out << "        %gpv_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %grv_" << c
          << ", " << rmasks[rs] << " : f32, i32\n"
          << "        %gpi_" << c << " = spirv.GroupNonUniformShuffleXor <Subgroup> %gri_" << c
          << ", " << rmasks[rs] << " : i32, i32\n"
          << "        %gaok_" << c << " = spirv.SGreaterThanEqual %gri_" << c << ", %c0 : i32\n"
          << "        %gbok_" << c << " = spirv.SGreaterThanEqual %gpi_" << c << ", %c0 : i32\n"
          << "        %gnbo_" << c << " = spirv.LogicalNot %gbok_" << c << " : i1\n"
          << "        %gan_" << c << " = spirv.FUnordNotEqual %grv_" << c << ", %grv_" << c
          << " : f32\n"
          << "        %gbn_" << c << " = spirv.FUnordNotEqual %gpv_" << c << ", %gpv_" << c
          << " : f32\n"
          << "        %gnbn_" << c << " = spirv.LogicalNot %gbn_" << c << " : i1\n"
          << "        %gbnan_" << c << " = spirv.LogicalAnd %gan_" << c << ", %gbn_" << c << " : i1\n"
          << "        %gaeq_" << c << " = spirv.FOrdEqual %grv_" << c << ", %gpv_" << c << " : f32\n"
          << "        %gtie_" << c << " = spirv.LogicalOr %gbnan_" << c << ", %gaeq_" << c
          << " : i1\n"
          << "        %gagt_" << c << " = spirv.FOrdGreaterThan %grv_" << c << ", %gpv_" << c
          << " : f32\n"
          << "        %gilt_" << c << " = spirv.ULessThan %gri_" << c << ", %gpi_" << c << " : i32\n"
          << "        %ga1_" << c << " = spirv.LogicalAnd %gan_" << c << ", %gnbn_" << c << " : i1\n"
          << "        %ga2_" << c << " = spirv.LogicalAnd %gnbn_" << c << ", %gagt_" << c << " : i1\n"
          << "        %ga3_" << c << " = spirv.LogicalAnd %gtie_" << c << ", %gilt_" << c << " : i1\n"
          << "        %ga12_" << c << " = spirv.LogicalOr %ga1_" << c << ", %ga2_" << c << " : i1\n"
          << "        %gabt_" << c << " = spirv.LogicalOr %ga12_" << c << ", %ga3_" << c << " : i1\n"
          << "        %gp0_" << c << " = spirv.LogicalAnd %gaok_" << c << ", %gabt_" << c << " : i1\n"
          << "        %gpka_" << c << " = spirv.LogicalOr %gnbo_" << c << ", %gp0_" << c << " : i1\n"
          << "        %grv_" << n << " = spirv.Select %gpka_" << c << ", %grv_" << c << ", %gpv_"
          << c << " : i1, f32\n"
          << "        %gri_" << n << " = spirv.Select %gpka_" << c << ", %gri_" << c << ", %gpi_"
          << c << " : i1, i32\n";
    }
    out << "        %gl0 = spirv.IEqual %g_lane, %c0 : i32\n"
        << "        %gwok = spirv.LogicalAnd %gl0, %g_ok : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %gwok, ^g_st, ^g_ste\n"
        << "        ^g_st:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gst_f32, ^gst_16\n"
        << "          ^gst_f32:\n";
    emit_compact_p2_store_sc(out, "gst32", 0, "%g_ch", "%grv_3");
    out << "            spirv.Branch ^gst_d\n"
        << "          ^gst_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^gst_bf, ^gst_f16\n"
        << "            ^gst_bf:\n";
    emit_compact_p2_store_sc(out, "gstbf", 1, "%g_ch", "%grv_3");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_f16:\n";
    emit_compact_p2_store_sc(out, "gst16", 2, "%g_ch", "%grv_3");
    out << "              spirv.Branch ^gst_16d\n"
        << "            ^gst_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^gst_d\n"
        << "          ^gst_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          %ghi = spirv.ShiftRightArithmetic %gri_3, %c31 : i32, i32\n"
        << "          %giv = spirv.CompositeConstruct %gri_3, %ghi : (i32, i32) -> vector<2xi32>\n"
        << "          %gip = spirv.AccessChain %b1_v2i[%c0, %g_ch] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          spirv.Store \"StorageBuffer\" %gip, %giv : vector<2xi32>\n"
        << "          spirv.Branch ^g_ste\n"
        << "        ^g_ste:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n"
        // Non-GAP paths (Fast Path 2: exact 2x2 vs General)
        << "      ^nongap_br:\n"
        << "        %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %in_b, ^ng_go, ^ng_end\n"
        << "        ^ng_go:\n"
        << "          %ow = spirv.UMod %gidx, %oW : i32\n"
        << "          %t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "          %oh = spirv.UMod %t0, %oH : i32\n"
        << "          %nc = spirv.UDiv %t0, %oH : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_2x, ^f2x_br, ^gen_br\n"
        // Fast Path 2: Exact 2x2 (H == 2*oH, W == 2*oW, W % 2 == 0), 0 loops, 0 UDivs!
        << "          ^f2x_br:\n"
        << "            %f2_ih0 = spirv.ShiftLeftLogical %oh, %c1 : i32, i32\n"
        << "            %f2_iw0 = spirv.ShiftLeftLogical %ow, %c1 : i32, i32\n"
        << "            %f2_hw0 = spirv.IMul %f2_ih0, %W : i32\n"
        << "            %f2_i00 = spirv.IAdd %f2_hw0, %f2_iw0 : i32\n"
        << "            %f2_i01 = spirv.IAdd %f2_i00, %c1 : i32\n"
        << "            %f2_i10 = spirv.IAdd %f2_i00, %W : i32\n"
        << "            %f2_i11 = spirv.IAdd %f2_i10, %c1 : i32\n"
        << "            %f2_p0 = spirv.IMul %nc, %H : i32\n"
        << "            %f2_p1 = spirv.IAdd %f2_p0, %f2_ih0 : i32\n"
        << "            %f2_p2 = spirv.IMul %f2_p1, %oW : i32\n"
        << "            %f2_r0 = spirv.IAdd %f2_p2, %ow : i32\n"
        << "            %f2_r1 = spirv.IAdd %f2_r0, %oW : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^f2_f32, ^f2_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "f232" : (dm == 1 ? "f2bf" : "f216");
      if (dm == 0) {
        out << "            ^f2_f32:\n";
      } else if (dm == 1) {
        out << "            ^f2_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^f2_bf, ^f2_f16\n"
            << "              ^f2_bf:\n";
      } else {
        out << "              ^f2_f16:\n";
      }
      std::string v[4];
      for (int k = 0; k < 4; ++k) v[k] = "%v" + std::to_string(k) + "_" + tag;
      if (dm == 0) {
        out << "              %p0_" << tag << " = spirv.AccessChain %b2_v2f[%c0, %f2_r0] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "              %p1_" << tag << " = spirv.AccessChain %b2_v2f[%c0, %f2_r1] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "              %q0_" << tag << " = spirv.Load \"StorageBuffer\" %p0_" << tag
            << " : vector<2xf32>\n"
            << "              %q1_" << tag << " = spirv.Load \"StorageBuffer\" %p1_" << tag
            << " : vector<2xf32>\n"
            << "              " << v[0] << " = spirv.CompositeExtract %q0_" << tag
            << "[0 : i32] : vector<2xf32>\n"
            << "              " << v[1] << " = spirv.CompositeExtract %q0_" << tag
            << "[1 : i32] : vector<2xf32>\n"
            << "              " << v[2] << " = spirv.CompositeExtract %q1_" << tag
            << "[0 : i32] : vector<2xf32>\n"
            << "              " << v[3] << " = spirv.CompositeExtract %q1_" << tag
            << "[1 : i32] : vector<2xf32>\n";
      } else {
        out << "              %p0_" << tag << " = spirv.AccessChain %b2_i32[%c0, %f2_r0] : "
            << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              %p1_" << tag << " = spirv.AccessChain %b2_i32[%c0, %f2_r1] : "
            << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              %q0_" << tag << " = spirv.Load \"StorageBuffer\" %p0_" << tag
            << " : i32\n"
            << "              %q1_" << tag << " = spirv.Load \"StorageBuffer\" %p1_" << tag
            << " : i32\n";
        b206::emit_unpack_word_16(out, tag + "a", dm, "%q0_" + tag, v[0], v[1]);
        b206::emit_unpack_word_16(out, tag + "b", dm, "%q1_" + tag, v[2], v[3]);
      }
      const char* const idxs[4] = {"%f2_i00", "%f2_i01", "%f2_i10", "%f2_i11"};
      std::string cv = v[0], ci = idxs[0];
      for (int k = 1; k < 4; ++k) {
        const std::string tp = tag + "_t" + std::to_string(k);
        out << "              %gt_" << tp << " = spirv.FOrdGreaterThan " << v[k] << ", " << cv
            << " : f32\n"
            << "              %vn_" << tp << " = spirv.FUnordNotEqual " << v[k] << ", " << v[k]
            << " : f32\n"
            << "              %mo_" << tp << " = spirv.FOrdEqual " << cv << ", " << cv << " : f32\n"
            << "              %fn_" << tp << " = spirv.LogicalAnd %vn_" << tp << ", %mo_" << tp
            << " : i1\n"
            << "              %bt_" << tp << " = spirv.LogicalOr %gt_" << tp << ", %fn_" << tp
            << " : i1\n"
            << "              %nv_" << tp << " = spirv.Select %bt_" << tp << ", " << v[k] << ", "
            << cv << " : i1, f32\n"
            << "              %ni_" << tp << " = spirv.Select %bt_" << tp << ", " << idxs[k] << ", "
            << ci << " : i1, i32\n";
        cv = "%nv_" + tp;
        ci = "%ni_" + tp;
      }
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", cv);
      out << "              %hi_" << tag << " = spirv.ShiftRightArithmetic " << ci
          << ", %c31 : i32, i32\n"
          << "              %iv_" << tag << " = spirv.CompositeConstruct " << ci << ", %hi_" << tag
          << " : (i32, i32) -> vector<2xi32>\n"
          << "              %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << sbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
          << " : vector<2xi32>\n";
      if (dm == 0) {
        out << "              spirv.Branch ^f2_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^f2_16d\n";
      } else {
        out << "                spirv.Branch ^f2_16d\n"
            << "              ^f2_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^f2_d\n";
      }
    }
    out << "            ^f2_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        // General AdaptiveMaxPool2d fwd (hoisted dtype switch outside loops!)
        << "          ^gen_br:\n"
        << "            %ip = spirv.IMul %nc, %HW : i32\n"
        << "            %hs0 = spirv.IMul %oh, %H : i32\n"
        << "            %hs = spirv.UDiv %hs0, %oH : i32\n"
        << "            %ohp1 = spirv.IAdd %oh, %c1 : i32\n"
        << "            %he0 = spirv.IMul %ohp1, %H : i32\n"
        << "            %he1 = spirv.IAdd %he0, %oH : i32\n"
        << "            %he2 = spirv.ISub %he1, %c1 : i32\n"
        << "            %he = spirv.UDiv %he2, %oH : i32\n"
        << "            %ws0 = spirv.IMul %ow, %W : i32\n"
        << "            %ws = spirv.UDiv %ws0, %oW : i32\n"
        << "            %owp1 = spirv.IAdd %ow, %c1 : i32\n"
        << "            %we0 = spirv.IMul %owp1, %W : i32\n"
        << "            %we1 = spirv.IAdd %we0, %oW : i32\n"
        << "            %we2 = spirv.ISub %we1, %c1 : i32\n"
        << "            %we = spirv.UDiv %we2, %oW : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^gn_f32, ^gn_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gn32" : (dm == 1 ? "gnbf" : "gn16");
      if (dm == 0) {
        out << "            ^gn_f32:\n";
      } else if (dm == 1) {
        out << "            ^gn_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^gn_bf, ^gn_f16\n"
            << "              ^gn_bf:\n";
      } else {
        out << "              ^gn_f16:\n";
      }
      out << "              spirv.Store \"Function\" %v_acc, %neginf_f : f32\n"
          << "              spirv.Store \"Function\" %v_maxidx, %c_m1 : i32\n"
          << "              spirv.Store \"Function\" %v_i, %hs : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ih_" << tag << ":\n"
          << "                %ih_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %ilt_" << tag << " = spirv.ULessThan %ih_" << tag << ", %he : i32\n"
          << "                spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag << ", ^ie_"
          << tag << "\n"
          << "              ^ib_" << tag << ":\n"
          << "                %hw_" << tag << " = spirv.IMul %ih_" << tag << ", %W : i32\n"
          << "                %ir_" << tag << " = spirv.IAdd %ip, %hw_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_j, %ws : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^jh_" << tag << ":\n"
          << "                  %iw_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                  %jlt_" << tag << " = spirv.ULessThan %iw_" << tag << ", %we : i32\n"
          << "                  spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag << ", ^je_"
          << tag << "\n"
          << "                ^jb_" << tag << ":\n"
          << "                  %el_" << tag << " = spirv.IAdd %ir_" << tag << ", %iw_" << tag
          << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "ld", dm, "%b2_f32", "%b2_i16", "%el_" + tag,
                              "%vl_" + tag);
      out << "                  %cm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                  %ci_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n"
          << "                  %ix_" << tag << " = spirv.IAdd %hw_" << tag << ", %iw_" << tag
          << " : i32\n";
      std::string cv = "%cm_" + tag, ci = "%ci_" + tag;
      emit_seq_upd(tag + "_u", "%vl_" + tag, "%ix_" + tag, cv, ci);
      out << "                  spirv.Store \"Function\" %v_acc, " << cv << " : f32\n"
          << "                  spirv.Store \"Function\" %v_maxidx, " << ci << " : i32\n"
          << "                  spirv.Branch ^jc_" << tag << "\n"
          << "                ^jc_" << tag << ":\n"
          << "                  %iwn_" << tag << " = spirv.IAdd %iw_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %iwn_" << tag << " : i32\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^je_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^ic_" << tag << "\n"
          << "              ^ic_" << tag << ":\n"
          << "                %ihn_" << tag << " = spirv.IAdd %ih_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %ihn_" << tag << " : i32\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ie_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %fm_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %fi_" << tag << " = spirv.Load \"Function\" %v_maxidx : i32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fm_" + tag);
      out << "              %fhi_" << tag << " = spirv.ShiftRightArithmetic %fi_" << tag
          << ", %c31 : i32, i32\n"
          << "              %iv_" << tag << " = spirv.CompositeConstruct %fi_" << tag << ", %fhi_"
          << tag << " : (i32, i32) -> vector<2xi32>\n"
          << "              %ip_" << tag << " = spirv.AccessChain %b1_v2i[%c0, %gidx] : " << sbV2I32
          << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "              spirv.Store \"StorageBuffer\" %ip_" << tag << ", %iv_" << tag
          << " : vector<2xi32>\n";
      if (dm == 0) {
        out << "              spirv.Branch ^gn_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^gn_16d\n";
      } else {
        out << "                spirv.Branch ^gn_16d\n"
            << "              ^gn_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^gn_d\n";
      }
    }
    out << "            ^gn_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        << "          ^ng_md:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ng_end\n"
        << "        ^ng_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  } else {
    // Backward: Fast Path 1 (GAP oH==1&&oW==1, 8 lanes/ch), Fast Path 2 (exact 2x2), General!
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %g_ok, ^gb_go, ^gb_end\n"
        << "        ^gb_go:\n"
        << "          %g_op = spirv.IMul %g_ch, %HW : i32\n"
        << "          %g_vp = spirv.IMul %g_ch, %g_hwq : i32\n"
        << "          %g_ip = spirv.AccessChain %b2_v2i[%c0, %g_ch] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "          %g_iv = spirv.Load \"StorageBuffer\" %g_ip : vector<2xi32>\n"
        << "          %g_wlo = spirv.CompositeExtract %g_iv[0 : i32] : vector<2xi32>\n"
        << "          %g_whi = spirv.CompositeExtract %g_iv[1 : i32] : vector<2xi32>\n"
        << "          %g_wok = spirv.IEqual %g_whi, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gb_f32, ^gb_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gb32" : (dm == 1 ? "gbbf" : "gb16");
      if (dm == 0) {
        out << "          ^gb_f32:\n";
      } else if (dm == 1) {
        out << "          ^gb_16:\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %dt_bf, ^gb_bf, ^gb_f16\n"
            << "            ^gb_bf:\n";
      } else {
        out << "            ^gb_f16:\n";
      }
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%g_ch", "%go_" + tag);
      out << "            spirv.mlir.selection {\n"
          << "              spirv.BranchConditional %g_hw4, ^" << tag << "_v, ^" << tag << "_s\n"
          << "            ^" << tag << "_v:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vlh:\n"
          << "                %gi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %gl_" << tag << " = spirv.ULessThan %gi_" << tag << ", %g_hwq : i32\n"
          << "                spirv.BranchConditional %gl_" << tag << ", ^" << tag << "_vlb, ^"
          << tag << "_vle\n"
          << "              ^" << tag << "_vlb:\n"
          << "                %ge_" << tag << " = spirv.IAdd %g_vp, %gi_" << tag << " : i32\n"
          << "                %gb_" << tag << " = spirv.ShiftLeftLogical %gi_" << tag
          << ", %c2 : i32, i32\n";
      std::string ov[4];
      for (int k = 0; k < 4; ++k) {
        const std::string ks = tag + "_" + std::to_string(k);
        ov[k] = "%ov_" + ks;
        if (k == 0) {
          out << "                %ix_" << ks << " = spirv.IAdd %gb_" << tag << ", %c0 : i32\n";
        } else {
          out << "                %ix_" << ks << " = spirv.IAdd %gb_" << tag << ", %c" << k
              << " : i32\n";
        }
        out << "                %eq_" << ks << " = spirv.IEqual %ix_" << ks << ", %g_wlo : i32\n"
            << "                %ht_" << ks << " = spirv.LogicalAnd %g_wok, %eq_" << ks << " : i1\n"
            << "                " << ov[k] << " = spirv.Select %ht_" << ks << ", %go_" << tag
            << ", %z_f : i1, f32\n";
      }
      if (dm == 0) {
        out << "                %vec_" << tag << " = spirv.CompositeConstruct " << ov[0] << ", "
            << ov[1] << ", " << ov[2] << ", " << ov[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %ge_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp_" << tag << ", %vec_" << tag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, tag + "p0", dm, ov[0], ov[1], "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "p1", dm, ov[2], ov[3], "%pk1_" + tag);
        out << "                %vec_" << tag << " = spirv.CompositeConstruct %pk0_" << tag
            << ", %pk1_" << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "                %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %ge_" << tag
            << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp_" << tag << ", %vec_" << tag
            << " : vector<2xi32>\n";
      }
      out << "                spirv.Branch ^" << tag << "_vlc\n"
          << "              ^" << tag << "_vlc:\n"
          << "                %gin_" << tag << " = spirv.IAdd %gi_" << tag << ", %c8 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %gin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_vlh\n"
          << "              ^" << tag << "_vle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_s:\n"
          << "              spirv.Store \"Function\" %v_i, %g_lane : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_slh:\n"
          << "                %sgi_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %sgl_" << tag << " = spirv.ULessThan %sgi_" << tag << ", %HW : i32\n"
          << "                spirv.BranchConditional %sgl_" << tag << ", ^" << tag << "_slb, ^"
          << tag << "_sle\n"
          << "              ^" << tag << "_slb:\n"
          << "                %sge_" << tag << " = spirv.IAdd %g_op, %sgi_" << tag << " : i32\n"
          << "                %seq_" << tag << " = spirv.IEqual %sgi_" << tag << ", %g_wlo : i32\n"
          << "                %sht_" << tag << " = spirv.LogicalAnd %g_wok, %seq_" << tag << " : i1\n"
          << "                %sov_" << tag << " = spirv.Select %sht_" << tag << ", %go_" << tag
          << ", %z_f : i1, f32\n";
      emit_compact_p2_store_sc(out, tag + "sc", dm, "%sge_" + tag, "%sov_" + tag);
      out << "                spirv.Branch ^" << tag << "_slc\n"
          << "              ^" << tag << "_slc:\n"
          << "                %sgin_" << tag << " = spirv.IAdd %sgi_" << tag << ", %c8 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %sgin_" << tag << " : i32\n"
          << "                spirv.Branch ^" << tag << "_slh\n"
          << "              ^" << tag << "_sle:\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^" << tag << "_d\n"
          << "            ^" << tag << "_d:\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      if (dm == 0) {
        out << "            spirv.Branch ^gb_dt_d\n";
      } else if (dm == 1) {
        out << "              spirv.Branch ^gb_16_d\n";
      } else {
        out << "              spirv.Branch ^gb_16_d\n"
            << "            ^gb_16_d:\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^gb_dt_d\n";
      }
    }
    out << "          ^gb_dt_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^gb_end\n"
        << "        ^gb_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n"
        // Non-GAP Backward (Fast Path 2: exact 2x2 vs General 0-atomic gather!)
        << "      ^nongap_br:\n"
        << "        %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %in_b, ^ng_go, ^ng_end\n"
        << "        ^ng_go:\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %is_2x, ^b2x_br, ^bgen_br\n"
        // Fast Path 2: Exact 2x2 bwd (1 thread writes 2x2 block via 2x v2f/i32 stores!)
        << "          ^b2x_br:\n"
        << "            %b2_ow = spirv.UMod %gidx, %oW : i32\n"
        << "            %b2_t0 = spirv.UDiv %gidx, %oW : i32\n"
        << "            %b2_oh = spirv.UMod %b2_t0, %oH : i32\n"
        << "            %b2_nc = spirv.UDiv %b2_t0, %oH : i32\n"
        << "            %b2_ih0 = spirv.ShiftLeftLogical %b2_oh, %c1 : i32, i32\n"
        << "            %b2_iw0 = spirv.ShiftLeftLogical %b2_ow, %c1 : i32, i32\n"
        << "            %b2_hw0 = spirv.IMul %b2_ih0, %W : i32\n"
        << "            %b2_i00 = spirv.IAdd %b2_hw0, %b2_iw0 : i32\n"
        << "            %b2_i01 = spirv.IAdd %b2_i00, %c1 : i32\n"
        << "            %b2_i10 = spirv.IAdd %b2_i00, %W : i32\n"
        << "            %b2_i11 = spirv.IAdd %b2_i10, %c1 : i32\n"
        << "            %b2_ip = spirv.AccessChain %b2_v2i[%c0, %gidx] : " << sbV2I32
        << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
        << "            %b2_iv = spirv.Load \"StorageBuffer\" %b2_ip : vector<2xi32>\n"
        << "            %b2_wlo = spirv.CompositeExtract %b2_iv[0 : i32] : vector<2xi32>\n"
        << "            %b2_whi = spirv.CompositeExtract %b2_iv[1 : i32] : vector<2xi32>\n"
        << "            %b2_wok = spirv.IEqual %b2_whi, %c0 : i32\n"
        << "            %b2_e00 = spirv.IEqual %b2_wlo, %b2_i00 : i32\n"
        << "            %b2_e01 = spirv.IEqual %b2_wlo, %b2_i01 : i32\n"
        << "            %b2_e10 = spirv.IEqual %b2_wlo, %b2_i10 : i32\n"
        << "            %b2_e11 = spirv.IEqual %b2_wlo, %b2_i11 : i32\n"
        << "            %b2_h00 = spirv.LogicalAnd %b2_wok, %b2_e00 : i1\n"
        << "            %b2_h01 = spirv.LogicalAnd %b2_wok, %b2_e01 : i1\n"
        << "            %b2_h10 = spirv.LogicalAnd %b2_wok, %b2_e10 : i1\n"
        << "            %b2_h11 = spirv.LogicalAnd %b2_wok, %b2_e11 : i1\n"
        << "            %b2_p0 = spirv.IMul %b2_nc, %H : i32\n"
        << "            %b2_p1 = spirv.IAdd %b2_p0, %b2_ih0 : i32\n"
        << "            %b2_p2 = spirv.IMul %b2_p1, %oW : i32\n"
        << "            %b2_r0 = spirv.IAdd %b2_p2, %b2_ow : i32\n"
        << "            %b2_r1 = spirv.IAdd %b2_r0, %oW : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^b2_f32, ^b2_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "b232" : (dm == 1 ? "b2bf" : "b216");
      if (dm == 0) {
        out << "            ^b2_f32:\n";
      } else if (dm == 1) {
        out << "            ^b2_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^b2_bf, ^b2_f16\n"
            << "              ^b2_bf:\n";
      } else {
        out << "              ^b2_f16:\n";
      }
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%gidx", "%go_" + tag);
      out << "              %o00_" << tag << " = spirv.Select %b2_h00, %go_" << tag
          << ", %z_f : i1, f32\n"
          << "              %o01_" << tag << " = spirv.Select %b2_h01, %go_" << tag
          << ", %z_f : i1, f32\n"
          << "              %o10_" << tag << " = spirv.Select %b2_h10, %go_" << tag
          << ", %z_f : i1, f32\n"
          << "              %o11_" << tag << " = spirv.Select %b2_h11, %go_" << tag
          << ", %z_f : i1, f32\n";
      if (dm == 0) {
        out << "              %v0_" << tag << " = spirv.CompositeConstruct %o00_" << tag << ", %o01_"
            << tag << " : (f32, f32) -> vector<2xf32>\n"
            << "              %v1_" << tag << " = spirv.CompositeConstruct %o10_" << tag << ", %o11_"
            << tag << " : (f32, f32) -> vector<2xf32>\n"
            << "              %d0_" << tag << " = spirv.AccessChain %b0_v2f[%c0, %b2_r0] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "              %d1_" << tag << " = spirv.AccessChain %b0_v2f[%c0, %b2_r1] : "
            << sbV2F32 << ", i32, i32 -> !spirv.ptr<vector<2xf32>, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %d0_" << tag << ", %v0_" << tag
            << " : vector<2xf32>\n"
            << "              spirv.Store \"StorageBuffer\" %d1_" << tag << ", %v1_" << tag
            << " : vector<2xf32>\n";
      } else {
        b206::emit_pack2_16(out, tag + "a", dm, "%o00_" + tag, "%o01_" + tag, "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "b", dm, "%o10_" + tag, "%o11_" + tag, "%pk1_" + tag);
        out << "              %d0_" << tag << " = spirv.AccessChain %b0_i32[%c0, %b2_r0] : "
            << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              %d1_" << tag << " = spirv.AccessChain %b0_i32[%c0, %b2_r1] : "
            << sbI32Arr << ", i32, i32 -> !spirv.ptr<i32, StorageBuffer>\n"
            << "              spirv.Store \"StorageBuffer\" %d0_" << tag << ", %pk0_" << tag
            << " : i32\n"
            << "              spirv.Store \"StorageBuffer\" %d1_" << tag << ", %pk1_" << tag
            << " : i32\n";
      }
      if (dm == 0) {
        out << "              spirv.Branch ^b2_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^b2_16d\n";
      } else {
        out << "                spirv.Branch ^b2_16d\n"
            << "              ^b2_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^b2_d\n";
      }
    }
    out << "            ^b2_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^ng_md\n"
        // Non-2x2 Backward: Fast Path 3 (bit9=0x200 W%4==0 vec4 gather+store) vs General
        << "          ^bgen_br:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %is_w4, ^bw4_br, ^b1x_br\n"
        << "            ^bw4_br:\n"
        << "              %w4_wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
        << "              %w4_ok = spirv.INotEqual %w4_wq, %c0 : i32\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %w4_ok, ^bw4_go, ^bw4_e\n"
        << "              ^bw4_go:\n"
        << "                %w4_t = spirv.UMod %gidx, %w4_wq : i32\n"
        << "                %w4_t0 = spirv.UDiv %gidx, %w4_wq : i32\n"
        << "                %w4_ih = spirv.UMod %w4_t0, %H : i32\n"
        << "                %w4_nc = spirv.UDiv %w4_t0, %H : i32\n"
        << "                %w4_iw0 = spirv.ShiftLeftLogical %w4_t, %c2 : i32, i32\n"
        << "                %w4_op = spirv.IMul %w4_nc, %oHW : i32\n"
        << "                %w4_myw = spirv.IMul %w4_ih, %W : i32\n"
        << "                %w4_my0 = spirv.IAdd %w4_myw, %w4_iw0 : i32\n"
        << "                %w4_ohs0 = spirv.IMul %w4_ih, %oH : i32\n"
        << "                %w4_ohs = spirv.UDiv %w4_ohs0, %H : i32\n"
        << "                %w4_ihp1 = spirv.IAdd %w4_ih, %c1 : i32\n"
        << "                %w4_ohe0 = spirv.IMul %w4_ihp1, %oH : i32\n"
        << "                %w4_ohe1 = spirv.IAdd %w4_ohe0, %H : i32\n"
        << "                %w4_ohe2 = spirv.ISub %w4_ohe1, %c1 : i32\n"
        << "                %w4_oher = spirv.UDiv %w4_ohe2, %H : i32\n"
        << "                %w4_ohel = spirv.ULessThan %w4_oher, %oH : i32\n"
        << "                %w4_ohe = spirv.Select %w4_ohel, %w4_oher, %oH : i1, i32\n"
        << "                %w4_ows0 = spirv.IMul %w4_iw0, %oW : i32\n"
        << "                %w4_ows = spirv.UDiv %w4_ows0, %W : i32\n"
        << "                %w4_iwp4 = spirv.IAdd %w4_iw0, %c4 : i32\n"
        << "                %w4_owe0 = spirv.IMul %w4_iwp4, %oW : i32\n"
        << "                %w4_owe1 = spirv.IAdd %w4_owe0, %W : i32\n"
        << "                %w4_owe2 = spirv.ISub %w4_owe1, %c1 : i32\n"
        << "                %w4_ower = spirv.UDiv %w4_owe2, %W : i32\n"
        << "                %w4_owel = spirv.ULessThan %w4_ower, %oW : i32\n"
        << "                %w4_owe = spirv.Select %w4_owel, %w4_ower, %oW : i1, i32\n"
        << "                spirv.mlir.selection {\n"
        << "                  spirv.BranchConditional %dt_f32, ^bw4_f32, ^bw4_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "w432" : (dm == 1 ? "w4bf" : "w416");
      if (dm == 0) {
        out << "                ^bw4_f32:\n";
      } else if (dm == 1) {
        out << "                ^bw4_16:\n"
            << "                  spirv.mlir.selection {\n"
            << "                    spirv.BranchConditional %dt_bf, ^bw4_bf, ^bw4_f16\n"
            << "                  ^bw4_bf:\n";
      } else {
        out << "                  ^bw4_f16:\n";
      }
      for (int k = 0; k < 4; ++k) {
        out << "                    spirv.Store \"Function\" %v_a" << k << ", %z_f : f32\n";
      }
      out << "                    spirv.Store \"Function\" %v_i, %w4_ohs : i32\n"
          << "                    spirv.mlir.loop {\n"
          << "                      spirv.Branch ^ih_" << tag << "\n"
          << "                    ^ih_" << tag << ":\n"
          << "                      %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                      %ilt_" << tag << " = spirv.ULessThan %oh_" << tag
          << ", %w4_ohe : i32\n"
          << "                      spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag
          << ", ^ie_" << tag << "\n"
          << "                    ^ib_" << tag << ":\n"
          << "                      %or0_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                      %or_" << tag << " = spirv.IAdd %w4_op, %or0_" << tag
          << " : i32\n"
          << "                      spirv.Store \"Function\" %v_j, %w4_ows : i32\n"
          << "                      spirv.mlir.loop {\n"
          << "                        spirv.Branch ^jh_" << tag << "\n"
          << "                      ^jh_" << tag << ":\n"
          << "                        %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                        %jlt_" << tag << " = spirv.ULessThan %ow_" << tag
          << ", %w4_owe : i32\n"
          << "                        spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag
          << ", ^je_" << tag << "\n"
          << "                      ^jb_" << tag << ":\n"
          << "                        %oi_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_"
          << tag << " : i32\n"
          << "                        %ip_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %oi_"
          << tag << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                        %iv_" << tag << " = spirv.Load \"StorageBuffer\" %ip_" << tag
          << " : vector<2xi32>\n"
          << "                        %vlo_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[0 : i32] : vector<2xi32>\n"
          << "                        %vhi_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[1 : i32] : vector<2xi32>\n"
          << "                        %d_" << tag << " = spirv.ISub %vlo_" << tag
          << ", %w4_my0 : i32\n"
          << "                        %in4_" << tag << " = spirv.ULessThan %d_" << tag
          << ", %c4 : i32\n"
          << "                        %mhi_" << tag << " = spirv.IEqual %vhi_" << tag
          << ", %c0 : i32\n"
          << "                        %any_" << tag << " = spirv.LogicalAnd %in4_" << tag
          << ", %mhi_" << tag << " : i1\n"
          << "                        spirv.mlir.selection {\n"
          << "                          spirv.BranchConditional %any_" << tag << ", ^ad_" << tag
          << ", ^sk_" << tag << "\n"
          << "                        ^ad_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%oi_" + tag,
                              "%go_" + tag);
      const char* const ck[4] = {"%c0", "%c1", "%c2", "%c3"};
      for (int k = 0; k < 4; ++k) {
        const std::string ks = tag + "_" + std::to_string(k);
        out << "                          %ek_" << ks << " = spirv.IEqual %d_" << tag << ", "
            << ck[k] << " : i32\n"
            << "                          %dk_" << ks << " = spirv.Select %ek_" << ks << ", %go_"
            << tag << ", %z_f : i1, f32\n"
            << "                          %ak_" << ks << " = spirv.Load \"Function\" %v_a" << k
            << " : f32\n"
            << "                          %an_" << ks << " = spirv.FAdd %ak_" << ks << ", %dk_"
            << ks << " : f32\n"
            << "                          spirv.Store \"Function\" %v_a" << k << ", %an_" << ks
            << " : f32\n";
      }
      out << "                          spirv.Branch ^sk_" << tag << "\n"
          << "                        ^sk_" << tag << ":\n"
          << "                          spirv.mlir.merge\n"
          << "                        }\n"
          << "                        spirv.Branch ^jc_" << tag << "\n"
          << "                      ^jc_" << tag << ":\n"
          << "                        %own_" << tag << " = spirv.IAdd %ow_" << tag
          << ", %c1 : i32\n"
          << "                        spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                        spirv.Branch ^jh_" << tag << "\n"
          << "                      ^je_" << tag << ":\n"
          << "                        spirv.mlir.merge\n"
          << "                      }\n"
          << "                      spirv.Branch ^ic_" << tag << "\n"
          << "                    ^ic_" << tag << ":\n"
          << "                      %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "                      spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                      spirv.Branch ^ih_" << tag << "\n"
          << "                    ^ie_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n";
      for (int k = 0; k < 4; ++k) {
        out << "                    %r" << k << "_" << tag << " = spirv.Load \"Function\" %v_a" << k
            << " : f32\n";
      }
      if (dm == 0) {
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %r0_" << tag
            << ", %r1_" << tag << ", %r2_" << tag << ", %r3_" << tag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : "
            << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<4xf32>\n"
            << "                    spirv.Branch ^bw4_d\n";
      } else {
        b206::emit_pack2_16(out, tag + "a", dm, "%r0_" + tag, "%r1_" + tag, "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "b", dm, "%r2_" + tag, "%r3_" + tag, "%pk1_" + tag);
        out << "                    %rv_" << tag << " = spirv.CompositeConstruct %pk0_" << tag
            << ", %pk1_" << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "                    %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : "
            << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "                    spirv.Store \"StorageBuffer\" %dp_" << tag << ", %rv_" << tag
            << " : vector<2xi32>\n"
            << "                    spirv.Branch ^bw4_16d\n";
        if (dm == 2) {
          out << "                  ^bw4_16d:\n"
              << "                    spirv.mlir.merge\n"
              << "                  }\n"
              << "                  spirv.Branch ^bw4_d\n";
        }
      }
    }
    out << "                ^bw4_d:\n"
        << "                  spirv.mlir.merge\n"
        << "                }\n"
        << "                spirv.Branch ^bw4_e\n"
        << "              ^bw4_e:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^bg_md\n"
        // General AdaptiveMaxPool2d bwd (0 atomics, hoisted dtype switch!)
        << "            ^b1x_br:\n"
        << "            %iw = spirv.UMod %gidx, %W : i32\n"
        << "            %t0 = spirv.UDiv %gidx, %W : i32\n"
        << "            %ih = spirv.UMod %t0, %H : i32\n"
        << "            %nc = spirv.UDiv %t0, %H : i32\n"
        << "            %op = spirv.IMul %nc, %oHW : i32\n"
        << "            %myw = spirv.IMul %ih, %W : i32\n"
        << "            %my = spirv.IAdd %myw, %iw : i32\n"
        << "            %ohs0 = spirv.IMul %ih, %oH : i32\n"
        << "            %ohs = spirv.UDiv %ohs0, %H : i32\n"
        << "            %ihp1 = spirv.IAdd %ih, %c1 : i32\n"
        << "            %ohe0 = spirv.IMul %ihp1, %oH : i32\n"
        << "            %ohe1 = spirv.IAdd %ohe0, %H : i32\n"
        << "            %ohe2 = spirv.ISub %ohe1, %c1 : i32\n"
        << "            %oher = spirv.UDiv %ohe2, %H : i32\n"
        << "            %ohel = spirv.ULessThan %oher, %oH : i32\n"
        << "            %ohe = spirv.Select %ohel, %oher, %oH : i1, i32\n"
        << "            %ows0 = spirv.IMul %iw, %oW : i32\n"
        << "            %ows = spirv.UDiv %ows0, %W : i32\n"
        << "            %iwp1 = spirv.IAdd %iw, %c1 : i32\n"
        << "            %owe0 = spirv.IMul %iwp1, %oW : i32\n"
        << "            %owe1 = spirv.IAdd %owe0, %W : i32\n"
        << "            %owe2 = spirv.ISub %owe1, %c1 : i32\n"
        << "            %ower = spirv.UDiv %owe2, %W : i32\n"
        << "            %owel = spirv.ULessThan %ower, %oW : i32\n"
        << "            %owe = spirv.Select %owel, %ower, %oW : i1, i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^bg_f32, ^bg_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "bg32" : (dm == 1 ? "bgbf" : "bg16");
      if (dm == 0) {
        out << "            ^bg_f32:\n";
      } else if (dm == 1) {
        out << "            ^bg_16:\n"
            << "              spirv.mlir.selection {\n"
            << "                spirv.BranchConditional %dt_bf, ^bg_bf, ^bg_f16\n"
            << "              ^bg_bf:\n";
      } else {
        out << "              ^bg_f16:\n";
      }
      out << "              spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "              spirv.Store \"Function\" %v_i, %ohs : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ih_" << tag << ":\n"
          << "                %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %ilt_" << tag << " = spirv.ULessThan %oh_" << tag << ", %ohe : i32\n"
          << "                spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag << ", ^ie_"
          << tag << "\n"
          << "              ^ib_" << tag << ":\n"
          << "                %or0_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                %or_" << tag << " = spirv.IAdd %op, %or0_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_j, %ows : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^jh_" << tag << ":\n"
          << "                  %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                  %jlt_" << tag << " = spirv.ULessThan %ow_" << tag << ", %owe : i32\n"
          << "                  spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag << ", ^je_"
          << tag << "\n"
          << "                ^jb_" << tag << ":\n"
          << "                  %oi_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_" << tag
          << " : i32\n"
          << "                  %ip_" << tag << " = spirv.AccessChain %b2_v2i[%c0, %oi_" << tag
          << "] : " << sbV2I32 << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
          << "                  %iv_" << tag << " = spirv.Load \"StorageBuffer\" %ip_" << tag
          << " : vector<2xi32>\n"
          << "                  %vlo_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[0 : i32] : vector<2xi32>\n"
          << "                  %vhi_" << tag << " = spirv.CompositeExtract %iv_" << tag
          << "[1 : i32] : vector<2xi32>\n"
          << "                  %mlo_" << tag << " = spirv.IEqual %vlo_" << tag << ", %my : i32\n"
          << "                  %mhi_" << tag << " = spirv.IEqual %vhi_" << tag << ", %c0 : i32\n"
          << "                  %hit_" << tag << " = spirv.LogicalAnd %mlo_" << tag << ", %mhi_"
          << tag << " : i1\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %hit_" << tag << ", ^add_" << tag
          << ", ^sk_" << tag << "\n"
          << "                  ^add_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "ld", dm, "%b1_f32", "%b1_i16", "%oi_" + tag,
                              "%go_" + tag);
      out << "                    %a_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                    %an_" << tag << " = spirv.FAdd %a_" << tag << ", %go_" << tag
          << " : f32\n"
          << "                    spirv.Store \"Function\" %v_acc, %an_" << tag << " : f32\n"
          << "                    spirv.Branch ^sk_" << tag << "\n"
          << "                  ^sk_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^jc_" << tag << "\n"
          << "                ^jc_" << tag << ":\n"
          << "                  %own_" << tag << " = spirv.IAdd %ow_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^je_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^ic_" << tag << "\n"
          << "              ^ic_" << tag << ":\n"
          << "                %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ie_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fin_" + tag);
      if (dm == 0) {
        out << "              spirv.Branch ^bg_d\n";
      } else if (dm == 1) {
        out << "                spirv.Branch ^bg_16d\n";
      } else {
        out << "                spirv.Branch ^bg_16d\n"
            << "              ^bg_16d:\n"
            << "                spirv.mlir.merge\n"
            << "              }\n"
            << "              spirv.Branch ^bg_d\n";
      }
    }
    out << "            ^bg_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^bg_md\n"
        << "          ^bg_md:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "            spirv.Branch ^ng_md\n"
        << "          ^ng_md:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^ng_end\n"
        << "        ^ng_end:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n"
        << "        spirv.Branch ^mode_done\n";
  }

  out << "      ^mode_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, "
      << (!is_bwd ? "@arg1_v2i, @arg2_f32, @arg2_i16, @arg2_i32, @arg2_v2f, @arg2_v4f, @arg2_v2i, "
                  : "@arg0_i32, @arg0_v2f, @arg0_v4f, @arg0_v2i, @arg1_f32, @arg1_i16, @arg2_v2i, ")
      << "@arg3, @arg4, @arg5, @arg6\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}

// =============================================================================
// Kernels 4 & 5: metaflux_general_upsample_trilinear3d_{fwd,bwd}
// =============================================================================
std::string build_b206_upsample_trilinear3d_spirv_mlir(const compiler::Kernel& kernel,
                                                       bool is_bwd) {
  const std::string fn_sym = mlir_symbol(kernel.name);
  const char* const sbI16 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<i16, stride=2> [0])>, StorageBuffer>";
  const char* const sbF32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4> [0])>, StorageBuffer>";
  const char* const sbV4F32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xf32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbV2I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<2xi32>, stride=8> [0])>, StorageBuffer>";
  const char* const sbV4I32 =
      "!spirv.ptr<!spirv.struct<(!spirv.rtarray<vector<4xi32>, stride=16> [0])>, StorageBuffer>";
  const char* const sbI32 = "!spirv.ptr<!spirv.struct<(i32 [0])>, StorageBuffer>";

  std::ostringstream out;
  out << "spirv.module Logical Vulkan requires #spirv.vce<v1.6, ["
      << "Shader, Float16, Int16, StorageBuffer16BitAccess, "
      << "VulkanMemoryModel, VulkanMemoryModelDeviceScope], ["
      << "SPV_KHR_storage_buffer_storage_class, SPV_KHR_16bit_storage, "
      << "SPV_KHR_vulkan_memory_model]> {\n"
      << "  spirv.GlobalVariable @__builtin_var_LocalInvocationId__ built_in(\"LocalInvocationId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @__builtin_var_WorkgroupId__ built_in(\"WorkgroupId\") : !spirv.ptr<vector<3xi32>, Input>\n"
      << "  spirv.GlobalVariable @arg0_f32 bind(0, 0) : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg0_i16 bind(0, 0) : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg0_v4f bind(0, 0) : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg0_v2i bind(0, 0) : " << sbV2I32 << "\n";
  if (!is_bwd) {
    out << "  spirv.GlobalVariable @arg0_v4i bind(0, 0) : " << sbV4I32 << "\n";
  }
  out << "  spirv.GlobalVariable @arg1_f32 bind(0, 1) {non_writable} : " << sbF32 << "\n"
      << "  spirv.GlobalVariable @arg1_i16 bind(0, 1) {non_writable} : " << sbI16 << "\n"
      << "  spirv.GlobalVariable @arg1_v4f bind(0, 1) {non_writable} : " << sbV4F32 << "\n"
      << "  spirv.GlobalVariable @arg1_" << (is_bwd ? "v4i" : "v2i")
      << " bind(0, 1) {non_writable} : " << (is_bwd ? sbV4I32 : sbV2I32) << "\n";
  for (int i = 2; i < 11; ++i) {
    out << "  spirv.GlobalVariable @arg" << i << " bind(0, " << i
        << ") {non_writable, restrict} : " << sbI32 << "\n";
  }

  out << "  spirv.func " << fn_sym << "() \"None\" {\n";
  if (!is_bwd) {
    out << "    %v_dh = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_hh = spirv.Variable : !spirv.ptr<i32, Function>\n";
    for (int k = 0; k < 6; ++k) {
      out << "    %v_mc" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  } else {
    out << "    %v_acc = spirv.Variable : !spirv.ptr<f32, Function>\n"
        << "    %v_k = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_i = spirv.Variable : !spirv.ptr<i32, Function>\n"
        << "    %v_j = spirv.Variable : !spirv.ptr<i32, Function>\n";
    for (int k = 0; k < 4; ++k) {
      out << "    %v_a" << k << " = spirv.Variable : !spirv.ptr<f32, Function>\n";
    }
  }
  out << "    %c0 = spirv.Constant 0 : i32\n"
      << "    %c1 = spirv.Constant 1 : i32\n"
      << "    %c2 = spirv.Constant 2 : i32\n"
      << "    %c3 = spirv.Constant 3 : i32\n"
      << "    %c4 = spirv.Constant 4 : i32\n"
      << "    %c6 = spirv.Constant 6 : i32\n"
      << "    %c7 = spirv.Constant 7 : i32\n"
      << "    %c8 = spirv.Constant 8 : i32\n"
      << "    %c16 = spirv.Constant 16 : i32\n"
      << "    %c_7fff = spirv.Constant 32767 : i32\n"
      << "    %c_ffff = spirv.Constant 65535 : i32\n"
      << "    %c_hi16 = spirv.Constant -65536 : i32\n"
      << "    %z_f = spirv.Constant 0.000000e+00 : f32\n"
      << "    %qtr_f = spirv.Constant 2.500000e-01 : f32\n"
      << "    %half_f = spirv.Constant 5.000000e-01 : f32\n"
      << "    %tqtr_f = spirv.Constant 7.500000e-01 : f32\n"
      << "    %one_f = spirv.Constant 1.000000e+00 : f32\n"
      << "    %three_half_f = spirv.Constant 1.500000e+00 : f32\n"
      << "    %lid_ptr = spirv.mlir.addressof @__builtin_var_LocalInvocationId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %wid_ptr = spirv.mlir.addressof @__builtin_var_WorkgroupId__ : !spirv.ptr<vector<3xi32>, Input>\n"
      << "    %lid_v = spirv.Load \"Input\" %lid_ptr : vector<3xi32>\n"
      << "    %wid_v = spirv.Load \"Input\" %wid_ptr : vector<3xi32>\n"
      << "    %tid = spirv.CompositeExtract %lid_v[0 : i32] : vector<3xi32>\n"
      << "    %wid = spirv.CompositeExtract %wid_v[0 : i32] : vector<3xi32>\n"
      << "    %wbase = spirv.ShiftLeftLogical %wid, %c7 : i32, i32\n"
      << "    %gidx = spirv.IAdd %wbase, %tid : i32\n"
      << "    %b0_f32 = spirv.mlir.addressof @arg0_f32 : " << sbF32 << "\n"
      << "    %b0_i16 = spirv.mlir.addressof @arg0_i16 : " << sbI16 << "\n"
      << "    %b0_v4f = spirv.mlir.addressof @arg0_v4f : " << sbV4F32 << "\n"
      << "    %b0_v2i = spirv.mlir.addressof @arg0_v2i : " << sbV2I32 << "\n";
  if (!is_bwd) {
    out << "    %b0_v4i = spirv.mlir.addressof @arg0_v4i : " << sbV4I32 << "\n";
  }
  out << "    %b1_f32 = spirv.mlir.addressof @arg1_f32 : " << sbF32 << "\n"
      << "    %b1_i16 = spirv.mlir.addressof @arg1_i16 : " << sbI16 << "\n"
      << "    %b1_v4f = spirv.mlir.addressof @arg1_v4f : " << sbV4F32 << "\n"
      << "    %b1_" << (is_bwd ? "v4i" : "v2i") << " = spirv.mlir.addressof @arg1_"
      << (is_bwd ? "v4i" : "v2i") << " : " << (is_bwd ? sbV4I32 : sbV2I32) << "\n";
  const char* const sn[9] = {
      "total_items", "flags", "pack_dh", "W", "pack_odh", "oW", "sc_db", "sc_hb", "sc_wb"};
  for (int i = 0; i < 9; ++i) {
    out << "    %p" << (2 + i) << " = spirv.mlir.addressof @arg" << (2 + i) << " : " << sbI32
        << "\n"
        << "    %p" << (2 + i) << "_0 = spirv.AccessChain %p" << (2 + i) << "[%c0] : " << sbI32
        << ", i32 -> !spirv.ptr<i32, StorageBuffer>\n"
        << "    %" << sn[i] << " = spirv.Load \"StorageBuffer\" %p" << (2 + i) << "_0 : i32\n";
  }

  out << "    %D = spirv.ShiftRightLogical %pack_dh, %c16 : i32, i32\n"
      << "    %H = spirv.BitwiseAnd %pack_dh, %c_ffff : i32\n"
      << "    %oD = spirv.ShiftRightLogical %pack_odh, %c16 : i32, i32\n"
      << "    %oH = spirv.BitwiseAnd %pack_odh, %c_ffff : i32\n"
      << "    %in_b = spirv.ULessThan %gidx, %total_items : i32\n"
      << "    %d_nz = spirv.INotEqual %D, %c0 : i32\n"
      << "    %h_nz = spirv.INotEqual %H, %c0 : i32\n"
      << "    %w_nz = spirv.INotEqual %W, %c0 : i32\n"
      << "    %od_nz = spirv.INotEqual %oD, %c0 : i32\n"
      << "    %oh_nz = spirv.INotEqual %oH, %c0 : i32\n"
      << "    %ow_nz = spirv.INotEqual %oW, %c0 : i32\n"
      << "    %ok0 = spirv.LogicalAnd %d_nz, %h_nz : i1\n"
      << "    %ok1 = spirv.LogicalAnd %w_nz, %od_nz : i1\n"
      << "    %ok2 = spirv.LogicalAnd %oh_nz, %ow_nz : i1\n"
      << "    %ok3 = spirv.LogicalAnd %ok0, %ok1 : i1\n"
      << "    %ok4 = spirv.LogicalAnd %ok3, %ok2 : i1\n"
      << "    %go = spirv.LogicalAnd %in_b, %ok4 : i1\n"
      << "    spirv.mlir.selection {\n"
      << "      spirv.BranchConditional %go, ^go_all, ^end_all\n"
      << "    ^go_all:\n"
      << "      %dt = spirv.BitwiseAnd %flags, %c3 : i32\n"
      << "      %dt_f32 = spirv.IEqual %dt, %c0 : i32\n"
      << "      %dt_bf = spirv.IEqual %dt, %c1 : i32\n"
      << "      %ac_sh = spirv.ShiftRightLogical %flags, %c6 : i32, i32\n"
      << "      %ac_b = spirv.BitwiseAnd %ac_sh, %c1 : i32\n"
      << "      %align_corners = spirv.INotEqual %ac_b, %c0 : i32\n"
      << "      %vec_sh = spirv.ShiftRightLogical %flags, %c7 : i32, i32\n"
      << "      %vec_b = spirv.BitwiseAnd %vec_sh, %c1 : i32\n"
      << "      %is_vec = spirv.INotEqual %vec_b, %c0 : i32\n"
      << "      %v4o_sh = spirv.ShiftRightLogical %flags, %c8 : i32, i32\n"
      << "      %v4o_b = spirv.BitwiseAnd %v4o_sh, %c1 : i32\n"
      << "      %is_v4o = spirv.INotEqual %v4o_b, %c0 : i32\n"
      << "      %HW = spirv.IMul %H, %W : i32\n"
      << "      %DHW = spirv.IMul %D, %HW : i32\n"
      << "      %oHW = spirv.IMul %oH, %oW : i32\n"
      << "      %oDHW = spirv.IMul %oD, %oHW : i32\n"
      << "      %Dm1 = spirv.ISub %D, %c1 : i32\n"
      << "      %Hm1 = spirv.ISub %H, %c1 : i32\n"
      << "      %Wm1 = spirv.ISub %W, %c1 : i32\n"
      << "      spirv.mlir.selection {\n"
      << "        spirv.BranchConditional %is_vec, ^vec2x, ^nonvec\n"
      // =====================================================================
      // Fast Path 1: Separable exact 2x ac=0 (oD=2D, oH=2H, oW=2W, W%4==0)
      // =====================================================================
      << "      ^vec2x:\n"
      << "        %wq = spirv.ShiftRightLogical %W, %c2 : i32, i32\n"
      << "        %wq_ok = spirv.INotEqual %wq, %c0 : i32\n"
      << "        spirv.mlir.selection {\n"
      << "          spirv.BranchConditional %wq_ok, ^v_go, ^v_end\n"
      << "        ^v_go:\n"
      << "          %vt = spirv.UMod %gidx, %wq : i32\n"
      << "          %vt0 = spirv.UDiv %gidx, %wq : i32\n"
      << "          %vih = spirv.UMod %vt0, %H : i32\n"
      << "          %vt1 = spirv.UDiv %vt0, %H : i32\n"
      << "          %vid = spirv.UMod %vt1, %D : i32\n"
      << "          %vnc = spirv.UDiv %vt1, %D : i32\n"
      << "          %viw0 = spirv.ShiftLeftLogical %vt, %c2 : i32, i32\n"
      << "          %has_l = spirv.INotEqual %viw0, %c0 : i32\n"
      << "          %viw4 = spirv.IAdd %viw0, %c4 : i32\n"
      << "          %has_r = spirv.ULessThan %viw4, %W : i32\n"
      << "          %vod0 = spirv.ShiftLeftLogical %vid, %c1 : i32, i32\n"
      << "          %voh0 = spirv.ShiftLeftLogical %vih, %c1 : i32, i32\n"
      << "          %id_gt0 = spirv.INotEqual %vid, %c0 : i32\n"
      << "          %id_p1 = spirv.IAdd %vid, %c1 : i32\n"
      << "          %id_nlt = spirv.ULessThan %id_p1, %D : i32\n"
      << "          %ih_gt0 = spirv.INotEqual %vih, %c0 : i32\n"
      << "          %ih_p1 = spirv.IAdd %vih, %c1 : i32\n"
      << "          %ih_nlt = spirv.ULessThan %ih_p1, %H : i32\n";

  if (!is_bwd) {
    out << "          %id_m1 = spirv.ISub %vid, %c1 : i32\n"
        << "          %d_prev = spirv.Select %id_gt0, %id_m1, %c0 : i1, i32\n"
        << "          %d_next = spirv.Select %id_nlt, %id_p1, %Dm1 : i1, i32\n"
        << "          %ih_m1 = spirv.ISub %vih, %c1 : i32\n"
        << "          %h_prev = spirv.Select %ih_gt0, %ih_m1, %c0 : i1, i32\n"
        << "          %h_next = spirv.Select %ih_nlt, %ih_p1, %Hm1 : i1, i32\n"
        << "          %iw_m1 = spirv.ISub %viw0, %c1 : i32\n"
        << "          %col_l = spirv.Select %has_l, %iw_m1, %c0 : i1, i32\n"
        << "          %col_r = spirv.Select %has_r, %viw4, %Wm1 : i1, i32\n"
        << "          %nc_d = spirv.IMul %vnc, %D : i32\n"
        << "          %nc_od = spirv.IMul %vnc, %oD : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^t2f_f32, ^t2f_16\n";
    auto emit_tl2_fwd_dt = [&](int dm, const std::string& tag) {
      auto load_row6 = [&](const std::string& rt, const std::string& d_ssa,
                           const std::string& h_ssa, std::string dst[6]) {
        out << "                %ds_" << tag << rt << " = spirv.IAdd %nc_d, " << d_ssa << " : i32\n"
            << "                %dh0_" << tag << rt << " = spirv.IMul %ds_" << tag << rt
            << ", %H : i32\n"
            << "                %dh1_" << tag << rt << " = spirv.IAdd %dh0_" << tag << rt << ", "
            << h_ssa << " : i32\n"
            << "                %vr0_" << tag << rt << " = spirv.IMul %dh1_" << tag << rt
            << ", %wq : i32\n"
            << "                %vi_" << tag << rt << " = spirv.IAdd %vr0_" << tag << rt
            << ", %vt : i32\n"
            << "                %sb_" << tag << rt << " = spirv.IMul %dh1_" << tag << rt
            << ", %W : i32\n"
            << "                %el_" << tag << rt << " = spirv.IAdd %sb_" << tag << rt
            << ", %col_l : i32\n"
            << "                %er_" << tag << rt << " = spirv.IAdd %sb_" << tag << rt
            << ", %col_r : i32\n";
        emit_compact_p2_load_sc(out, tag + rt + "l", dm, "%b1_f32", "%b1_i16",
                                "%el_" + tag + rt, "%" + tag + rt + "_L");
        dst[0] = "%" + tag + rt + "_L";
        if (dm == 0) {
          out << "                %vp_" << tag << rt << " = spirv.AccessChain %b1_v4f[%c0, %vi_"
              << tag << rt << "] : " << sbV4F32
              << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
              << "                %vx_" << tag << rt << " = spirv.Load \"StorageBuffer\" %vp_"
              << tag << rt << " : vector<4xf32>\n";
          for (int k = 0; k < 4; ++k) {
            dst[1 + k] = "%" + tag + rt + "_" + std::to_string(k);
            out << "                " << dst[1 + k] << " = spirv.CompositeExtract %vx_" << tag << rt
                << "[" << k << " : i32] : vector<4xf32>\n";
          }
        } else {
          out << "                %vp_" << tag << rt << " = spirv.AccessChain %b1_v2i[%c0, %vi_"
              << tag << rt << "] : " << sbV2I32
              << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
              << "                %vx_" << tag << rt << " = spirv.Load \"StorageBuffer\" %vp_"
              << tag << rt << " : vector<2xi32>\n"
              << "                %w0_" << tag << rt << " = spirv.CompositeExtract %vx_" << tag
              << rt << "[0 : i32] : vector<2xi32>\n"
              << "                %w1_" << tag << rt << " = spirv.CompositeExtract %vx_" << tag
              << rt << "[1 : i32] : vector<2xi32>\n";
          for (int k = 0; k < 4; ++k) dst[1 + k] = "%" + tag + rt + "_" + std::to_string(k);
          b206::emit_unpack_word_16(out, tag + rt + "0", dm, "%w0_" + tag + rt, dst[1], dst[2]);
          b206::emit_unpack_word_16(out, tag + rt + "1", dm, "%w1_" + tag + rt, dst[3], dst[4]);
        }
        emit_compact_p2_load_sc(out, tag + rt + "r", dm, "%b1_f32", "%b1_i16",
                                "%er_" + tag + rt, "%" + tag + rt + "_R");
        dst[5] = "%" + tag + rt + "_R";
      };
      out << "            spirv.Store \"Function\" %v_dh, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^dhh_" << tag << "\n"
          << "            ^dhh_" << tag << ":\n"
          << "              %dh_" << tag << " = spirv.Load \"Function\" %v_dh : i32\n"
          << "              %dhlt_" << tag << " = spirv.ULessThan %dh_" << tag << ", %c2 : i32\n"
          << "              spirv.BranchConditional %dhlt_" << tag << ", ^dhb_" << tag << ", ^dhe_"
          << tag << "\n"
          << "            ^dhb_" << tag << ":\n"
          << "              %dh0_" << tag << " = spirv.IEqual %dh_" << tag << ", %c0 : i32\n"
          << "              %doth_" << tag << " = spirv.Select %dh0_" << tag
          << ", %d_prev, %d_next : i1, i32\n"
          << "              %od_" << tag << " = spirv.IAdd %vod0, %dh_" << tag << " : i32\n"
          << "              %od_b0_" << tag << " = spirv.IAdd %nc_od, %od_" << tag << " : i32\n"
          << "              %od_b1_" << tag << " = spirv.IMul %od_b0_" << tag << ", %oH : i32\n";
      std::string rc_cur[6], rc_oth[6];
      load_row6("cc", "%vid", "%vih", rc_cur);
      load_row6("oc", "%doth_" + tag, "%vih", rc_oth);
      for (int k = 0; k < 6; ++k) {
        const std::string ks = std::to_string(k);
        out << "              %mc75_" << tag << "_" << ks << " = spirv.FMul " << rc_cur[k]
            << ", %tqtr_f : f32\n"
            << "              %mcv_" << tag << "_" << ks << " = spirv.GL.Fma %qtr_f, " << rc_oth[k]
            << ", %mc75_" << tag << "_" << ks << " : f32\n"
            << "              spirv.Store \"Function\" %v_mc" << ks << ", %mcv_" << tag << "_" << ks
            << " : f32\n";
      }
      out << "              spirv.Store \"Function\" %v_hh, %c0 : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^hhh_" << tag << "\n"
          << "              ^hhh_" << tag << ":\n"
          << "                %hh_" << tag << " = spirv.Load \"Function\" %v_hh : i32\n"
          << "                %hhlt_" << tag << " = spirv.ULessThan %hh_" << tag << ", %c2 : i32\n"
          << "                spirv.BranchConditional %hhlt_" << tag << ", ^hhb_" << tag << ", ^hhe_"
          << tag << "\n"
          << "              ^hhb_" << tag << ":\n"
          << "                %hh0_" << tag << " = spirv.IEqual %hh_" << tag << ", %c0 : i32\n"
          << "                %hoth_" << tag << " = spirv.Select %hh0_" << tag
          << ", %h_prev, %h_next : i1, i32\n"
          << "                %oh_" << tag << " = spirv.IAdd %voh0, %hh_" << tag << " : i32\n"
          << "                %ob0_" << tag << " = spirv.IAdd %od_b1_" << tag << ", %oh_" << tag
          << " : i32\n"
          << "                %ob1_" << tag << " = spirv.IMul %ob0_" << tag << ", %wq : i32\n"
          << "                %ov_" << tag << " = spirv.IAdd %ob1_" << tag << ", %vt : i32\n";
      std::string ro_cur[6], ro_oth[6];
      load_row6("co", "%vid", "%hoth_" + tag, ro_cur);
      load_row6("oo", "%doth_" + tag, "%hoth_" + tag, ro_oth);
      std::string bld[6], bld75[4];
      for (int k = 0; k < 6; ++k) {
        const std::string ks = std::to_string(k);
        bld[k] = "%bld_" + tag + "_" + ks;
        out << "                %mo75_" << tag << "_" << ks << " = spirv.FMul " << ro_cur[k]
            << ", %tqtr_f : f32\n"
            << "                %mov_" << tag << "_" << ks << " = spirv.GL.Fma %qtr_f, "
            << ro_oth[k] << ", %mo75_" << tag << "_" << ks << " : f32\n"
            << "                %mcl_" << tag << "_" << ks << " = spirv.Load \"Function\" %v_mc"
            << ks << " : f32\n"
            << "                %mcl75_" << tag << "_" << ks << " = spirv.FMul %mcl_" << tag << "_"
            << ks << ", %tqtr_f : f32\n"
            << "                " << bld[k] << " = spirv.GL.Fma %qtr_f, %mov_" << tag << "_" << ks
            << ", %mcl75_" << tag << "_" << ks << " : f32\n";
      }
      for (int k = 0; k < 4; ++k) {
        bld75[k] = "%b75_" + tag + "_" + std::to_string(k);
        out << "                " << bld75[k] << " = spirv.FMul " << bld[1 + k]
            << ", %tqtr_f : f32\n";
      }
      std::string ox[8];
      for (int k = 0; k < 4; ++k) {
        ox[2 * k] = "%ox_" + tag + "_" + std::to_string(2 * k);
        ox[2 * k + 1] = "%ox_" + tag + "_" + std::to_string(2 * k + 1);
        out << "                " << ox[2 * k] << " = spirv.GL.Fma %qtr_f, " << bld[k] << ", "
            << bld75[k] << " : f32\n"
            << "                " << ox[2 * k + 1] << " = spirv.GL.Fma %qtr_f, " << bld[k + 2]
            << ", " << bld75[k] << " : f32\n";
      }
      if (dm == 0) {
        out << "                %ra_" << tag << " = spirv.ShiftLeftLogical %ov_" << tag
            << ", %c1 : i32, i32\n"
            << "                %rb_" << tag << " = spirv.IAdd %ra_" << tag << ", %c1 : i32\n"
            << "                %va_" << tag << " = spirv.CompositeConstruct " << ox[0] << ", "
            << ox[1] << ", " << ox[2] << ", " << ox[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                %vb_" << tag << " = spirv.CompositeConstruct " << ox[4] << ", "
            << ox[5] << ", " << ox[6] << ", " << ox[7]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "                %pa_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %ra_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                %pb_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %rb_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %pa_" << tag << ", %va_" << tag
            << " : vector<4xf32>\n"
            << "                spirv.Store \"StorageBuffer\" %pb_" << tag << ", %vb_" << tag
            << " : vector<4xf32>\n";
      } else {
        std::string pks[4];
        for (int w = 0; w < 4; ++w) {
          pks[w] = "%pk_" + tag + "_" + std::to_string(w);
          b206::emit_pack2_16(out, tag + "p" + std::to_string(w), dm, ox[2 * w], ox[2 * w + 1],
                              pks[w]);
        }
        out << "                %osv_" << tag << " = spirv.CompositeConstruct " << pks[0] << ", "
            << pks[1] << ", " << pks[2] << ", " << pks[3]
            << " : (i32, i32, i32, i32) -> vector<4xi32>\n"
            << "                %dp_" << tag << " = spirv.AccessChain %b0_v4i[%c0, %ov_" << tag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                spirv.Store \"StorageBuffer\" %dp_" << tag << ", %osv_" << tag
            << " : vector<4xi32>\n";
      }
      out << "                spirv.Branch ^hhc_" << tag << "\n"
          << "              ^hhc_" << tag << ":\n"
          << "                %hhn_" << tag << " = spirv.IAdd %hh_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_hh, %hhn_" << tag << " : i32\n"
          << "                spirv.Branch ^hhh_" << tag << "\n"
          << "              ^hhe_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^dhc_" << tag << "\n"
          << "            ^dhc_" << tag << ":\n"
          << "              %dhn_" << tag << " = spirv.IAdd %dh_" << tag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_dh, %dhn_" << tag << " : i32\n"
          << "              spirv.Branch ^dhh_" << tag << "\n"
          << "            ^dhe_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
    };
    out << "          ^t2f_f32:\n";
    emit_tl2_fwd_dt(0, "t2f32");
    out << "            spirv.Branch ^t2f_d\n"
        << "          ^t2f_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^t2f_bf, ^t2f_f16\n"
        << "            ^t2f_bf:\n";
    emit_tl2_fwd_dt(1, "t2fbf");
    out << "              spirv.Branch ^t2f_16d\n"
        << "            ^t2f_f16:\n";
    emit_tl2_fwd_dt(2, "t2f16");
    out << "              spirv.Branch ^t2f_16d\n"
        << "            ^t2f_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^t2f_d\n"
        << "          ^t2f_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  } else {
    // 2x ac=0 Trilinear3d Backward (0 atomics, 0 FDiv, 0 Floor, 16B coalesced loads -> v4f/v2i store!)
    out << "          %nc_od = spirv.IMul %vnc, %oD : i32\n"
        << "          %op_nc = spirv.IMul %vnc, %oDHW : i32\n"
        << "          %vow0 = spirv.ShiftLeftLogical %viw0, %c1 : i32, i32\n"
        << "          %ow_l = spirv.ISub %vow0, %c1 : i32\n"
        << "          %ow_r = spirv.IAdd %vow0, %c8 : i32\n"
        << "          %c0_l = spirv.Select %has_l, %tqtr_f, %one_f : i1, f32\n"
        << "          %c3_r = spirv.Select %has_r, %tqtr_f, %one_f : i1, f32\n"
        << "          %wd1 = spirv.Select %id_gt0, %tqtr_f, %one_f : i1, f32\n"
        << "          %wd2 = spirv.Select %id_nlt, %tqtr_f, %one_f : i1, f32\n"
        << "          %wh1 = spirv.Select %ih_gt0, %tqtr_f, %one_f : i1, f32\n"
        << "          %wh2 = spirv.Select %ih_nlt, %tqtr_f, %one_f : i1, f32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^t2b_f32, ^t2b_16\n";
    auto emit_tl2_bwd_dt = [&](int dm, const std::string& tag) {
      for (int k = 0; k < 4; ++k) {
        out << "            spirv.Store \"Function\" %v_a" << k << ", %z_f : f32\n";
      }
      out << "            spirv.Store \"Function\" %v_k, %c0 : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^kdh_" << tag << "\n"
          << "            ^kdh_" << tag << ":\n"
          << "              %kd_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "              %kdlt_" << tag << " = spirv.ULessThan %kd_" << tag << ", %c4 : i32\n"
          << "              spirv.BranchConditional %kdlt_" << tag << ", ^kdb_" << tag << ", ^kde_"
          << tag << "\n"
          << "            ^kdb_" << tag << ":\n"
          << "              %kd0_" << tag << " = spirv.IEqual %kd_" << tag << ", %c0 : i32\n"
          << "              %kd1_" << tag << " = spirv.IEqual %kd_" << tag << ", %c1 : i32\n"
          << "              %kd2_" << tag << " = spirv.IEqual %kd_" << tag << ", %c2 : i32\n"
          << "              %kd3_" << tag << " = spirv.IEqual %kd_" << tag << ", %c3 : i32\n"
          << "              %wd_a_" << tag << " = spirv.Select %kd0_" << tag << ", %qtr_f, %wd1 : i1, f32\n"
          << "              %wd_b_" << tag << " = spirv.Select %kd2_" << tag << ", %wd2, %qtr_f : i1, f32\n"
          << "              %k01_" << tag << " = spirv.LogicalOr %kd0_" << tag << ", %kd1_" << tag << " : i1\n"
          << "              %wd_" << tag << " = spirv.Select %k01_" << tag << ", %wd_a_" << tag << ", %wd_b_" << tag << " : i1, f32\n"
          << "              %da0_" << tag << " = spirv.LogicalAnd %kd0_" << tag << ", %id_gt0 : i1\n"
          << "              %da3_" << tag << " = spirv.LogicalAnd %kd3_" << tag << ", %id_nlt : i1\n"
          << "              %da12_" << tag << " = spirv.LogicalOr %kd1_" << tag << ", %kd2_" << tag << " : i1\n"
          << "              %da03_" << tag << " = spirv.LogicalOr %da0_" << tag << ", %da3_" << tag << " : i1\n"
          << "              %dok_" << tag << " = spirv.LogicalOr %da12_" << tag << ", %da03_" << tag << " : i1\n"
          << "              spirv.mlir.selection {\n"
          << "                spirv.BranchConditional %dok_" << tag << ", ^dgo_" << tag << ", ^dge_"
          << tag << "\n"
          << "              ^dgo_" << tag << ":\n"
          << "                %od0_" << tag << " = spirv.IAdd %vod0, %kd_" << tag << " : i32\n"
          << "                %od_" << tag << " = spirv.ISub %od0_" << tag << ", %c1 : i32\n"
          << "                %odb0_" << tag << " = spirv.IAdd %nc_od, %od_" << tag << " : i32\n"
          << "                %odb1_" << tag << " = spirv.IMul %odb0_" << tag << ", %oH : i32\n"
          << "                %odp0_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "                %odp_" << tag << " = spirv.IAdd %op_nc, %odp0_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_i, %c0 : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^khh_" << tag << "\n"
          << "                ^khh_" << tag << ":\n"
          << "                  %kh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                  %khlt_" << tag << " = spirv.ULessThan %kh_" << tag << ", %c4 : i32\n"
          << "                  spirv.BranchConditional %khlt_" << tag << ", ^khb_" << tag << ", ^khe_"
          << tag << "\n"
          << "                ^khb_" << tag << ":\n"
          << "                  %kh0_" << tag << " = spirv.IEqual %kh_" << tag << ", %c0 : i32\n"
          << "                  %kh1_" << tag << " = spirv.IEqual %kh_" << tag << ", %c1 : i32\n"
          << "                  %kh2_" << tag << " = spirv.IEqual %kh_" << tag << ", %c2 : i32\n"
          << "                  %kh3_" << tag << " = spirv.IEqual %kh_" << tag << ", %c3 : i32\n"
          << "                  %wh_a_" << tag << " = spirv.Select %kh0_" << tag << ", %qtr_f, %wh1 : i1, f32\n"
          << "                  %wh_b_" << tag << " = spirv.Select %kh2_" << tag << ", %wh2, %qtr_f : i1, f32\n"
          << "                  %h01_" << tag << " = spirv.LogicalOr %kh0_" << tag << ", %kh1_" << tag << " : i1\n"
          << "                  %wh_" << tag << " = spirv.Select %h01_" << tag << ", %wh_a_" << tag << ", %wh_b_" << tag << " : i1, f32\n"
          << "                  %ha0_" << tag << " = spirv.LogicalAnd %kh0_" << tag << ", %ih_gt0 : i1\n"
          << "                  %ha3_" << tag << " = spirv.LogicalAnd %kh3_" << tag << ", %ih_nlt : i1\n"
          << "                  %ha12_" << tag << " = spirv.LogicalOr %kh1_" << tag << ", %kh2_" << tag << " : i1\n"
          << "                  %ha03_" << tag << " = spirv.LogicalOr %ha0_" << tag << ", %ha3_" << tag << " : i1\n"
          << "                  %hok_" << tag << " = spirv.LogicalOr %ha12_" << tag << ", %ha03_" << tag << " : i1\n"
          << "                  spirv.mlir.selection {\n"
          << "                    spirv.BranchConditional %hok_" << tag << ", ^hgo_" << tag << ", ^hge_"
          << tag << "\n"
          << "                  ^hgo_" << tag << ":\n"
          << "                    %wdh_" << tag << " = spirv.FMul %wd_" << tag << ", %wh_" << tag
          << " : f32\n"
          << "                    %oh0_" << tag << " = spirv.IAdd %voh0, %kh_" << tag << " : i32\n"
          << "                    %oh_" << tag << " = spirv.ISub %oh0_" << tag << ", %c1 : i32\n"
          << "                    %ob0_" << tag << " = spirv.IAdd %odb1_" << tag << ", %oh_" << tag
          << " : i32\n"
          << "                    %ob1_" << tag << " = spirv.IMul %ob0_" << tag << ", %wq : i32\n"
          << "                    %vi_" << tag << " = spirv.IAdd %ob1_" << tag << ", %vt : i32\n"
          << "                    %or0_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                    %or_" << tag << " = spirv.IAdd %odp_" << tag << ", %or0_" << tag
          << " : i32\n"
          << "                    %il_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_l : i32\n"
          << "                    %ir_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_r : i32\n"
          << "                    spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %has_l, ^ldl_" << tag << ", ^ldle_" << tag
          << "\n"
          << "                    ^ldl_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "hl", dm, "%b1_f32", "%b1_i16", "%il_" + tag,
                              "%glv_" + tag);
      out << "                      spirv.Store \"Function\" %v_acc, %glv_" << tag << " : f32\n"
          << "                      spirv.Branch ^ldle_" << tag << "\n"
          << "                    ^ldle_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    %gL_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "                    spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "                    spirv.mlir.selection {\n"
          << "                      spirv.BranchConditional %has_r, ^ldr_" << tag << ", ^ldre_" << tag
          << "\n"
          << "                    ^ldr_" << tag << ":\n";
      emit_compact_p2_load_sc(out, tag + "hr", dm, "%b1_f32", "%b1_i16", "%ir_" + tag,
                              "%grv_" + tag);
      out << "                      spirv.Store \"Function\" %v_acc, %grv_" << tag << " : f32\n"
          << "                      spirv.Branch ^ldre_" << tag << "\n"
          << "                    ^ldre_" << tag << ":\n"
          << "                      spirv.mlir.merge\n"
          << "                    }\n"
          << "                    %gR_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      std::string g[8];
      for (int k = 0; k < 8; ++k) g[k] = "%g" + std::to_string(k) + "_" + tag;
      if (dm == 0) {
        out << "                    %va_" << tag << " = spirv.ShiftLeftLogical %vi_" << tag
            << ", %c1 : i32, i32\n"
            << "                    %vb_" << tag << " = spirv.IAdd %va_" << tag << ", %c1 : i32\n"
            << "                    %pa_" << tag << " = spirv.AccessChain %b1_v4f[%c0, %va_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                    %pb_" << tag << " = spirv.AccessChain %b1_v4f[%c0, %vb_" << tag
            << "] : " << sbV4F32 << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "                    %xa_" << tag << " = spirv.Load \"StorageBuffer\" %pa_" << tag
            << " : vector<4xf32>\n"
            << "                    %xb_" << tag << " = spirv.Load \"StorageBuffer\" %pb_" << tag
            << " : vector<4xf32>\n";
        for (int k = 0; k < 4; ++k) {
          out << "                    " << g[k] << " = spirv.CompositeExtract %xa_" << tag << "[" << k
              << " : i32] : vector<4xf32>\n"
              << "                    " << g[k + 4] << " = spirv.CompositeExtract %xb_" << tag
              << "[" << k << " : i32] : vector<4xf32>\n";
        }
      } else {
        out << "                    %pv_" << tag << " = spirv.AccessChain %b1_v4i[%c0, %vi_" << tag
            << "] : " << sbV4I32 << ", i32, i32 -> !spirv.ptr<vector<4xi32>, StorageBuffer>\n"
            << "                    %xv_" << tag << " = spirv.Load \"StorageBuffer\" %pv_" << tag
            << " : vector<4xi32>\n";
        for (int w = 0; w < 4; ++w) {
          out << "                    %gw" << w << "_" << tag << " = spirv.CompositeExtract %xv_"
              << tag << "[" << w << " : i32] : vector<4xi32>\n";
          b206::emit_unpack_word_16(out, tag + "u" + std::to_string(w), dm,
                                    "%gw" + std::to_string(w) + "_" + tag, g[2 * w], g[2 * w + 1]);
        }
      }
      // Horizontal 2x ac=0 adjoint for 4 output voxels
      out << "                    %s0a_" << tag << " = spirv.FMul %qtr_f, %gL_" << tag << " : f32\n"
          << "                    %s0b_" << tag << " = spirv.GL.Fma %c0_l, " << g[0] << ", %s0a_"
          << tag << " : f32\n"
          << "                    %s0c_" << tag << " = spirv.GL.Fma %tqtr_f, " << g[1] << ", %s0b_"
          << tag << " : f32\n"
          << "                    %h0_" << tag << " = spirv.GL.Fma %qtr_f, " << g[2] << ", %s0c_"
          << tag << " : f32\n"
          << "                    %s1a_" << tag << " = spirv.FAdd " << g[1] << ", " << g[4]
          << " : f32\n"
          << "                    %s1b_" << tag << " = spirv.FAdd " << g[2] << ", " << g[3]
          << " : f32\n"
          << "                    %s1c_" << tag << " = spirv.FMul %qtr_f, %s1a_" << tag << " : f32\n"
          << "                    %h1_" << tag << " = spirv.GL.Fma %tqtr_f, %s1b_" << tag
          << ", %s1c_" << tag << " : f32\n"
          << "                    %s2a_" << tag << " = spirv.FAdd " << g[3] << ", " << g[6]
          << " : f32\n"
          << "                    %s2b_" << tag << " = spirv.FAdd " << g[4] << ", " << g[5]
          << " : f32\n"
          << "                    %s2c_" << tag << " = spirv.FMul %qtr_f, %s2a_" << tag << " : f32\n"
          << "                    %h2_" << tag << " = spirv.GL.Fma %tqtr_f, %s2b_" << tag
          << ", %s2c_" << tag << " : f32\n"
          << "                    %s3a_" << tag << " = spirv.FMul %qtr_f, " << g[5] << " : f32\n"
          << "                    %s3b_" << tag << " = spirv.GL.Fma %tqtr_f, " << g[6] << ", %s3a_"
          << tag << " : f32\n"
          << "                    %s3c_" << tag << " = spirv.GL.Fma %c3_r, " << g[7] << ", %s3b_"
          << tag << " : f32\n"
          << "                    %h3_" << tag << " = spirv.GL.Fma %qtr_f, %gR_" << tag << ", %s3c_"
          << tag << " : f32\n";
      for (int k = 0; k < 4; ++k) {
        const std::string ks = std::to_string(k);
        out << "                    %pa" << ks << "_" << tag << " = spirv.Load \"Function\" %v_a"
            << ks << " : f32\n"
            << "                    %na" << ks << "_" << tag << " = spirv.GL.Fma %wdh_" << tag
            << ", %h" << ks << "_" << tag << ", %pa" << ks << "_" << tag << " : f32\n"
            << "                    spirv.Store \"Function\" %v_a" << ks << ", %na" << ks << "_"
            << tag << " : f32\n";
      }
      out << "                    spirv.Branch ^hge_" << tag << "\n"
          << "                  ^hge_" << tag << ":\n"
          << "                    spirv.mlir.merge\n"
          << "                  }\n"
          << "                  spirv.Branch ^khc_" << tag << "\n"
          << "                ^khc_" << tag << ":\n"
          << "                  %khn_" << tag << " = spirv.IAdd %kh_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_i, %khn_" << tag << " : i32\n"
          << "                  spirv.Branch ^khh_" << tag << "\n"
          << "                ^khe_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                spirv.Branch ^dge_" << tag << "\n"
          << "              ^dge_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              spirv.Branch ^kdc_" << tag << "\n"
          << "            ^kdc_" << tag << ":\n"
          << "              %kdn_" << tag << " = spirv.IAdd %kd_" << tag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_k, %kdn_" << tag << " : i32\n"
          << "              spirv.Branch ^kdh_" << tag << "\n"
          << "            ^kde_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n";
      for (int k = 0; k < 4; ++k) {
        out << "            %fa" << k << "_" << tag << " = spirv.Load \"Function\" %v_a" << k
            << " : f32\n";
      }
      if (dm == 0) {
        out << "            %ov_" << tag << " = spirv.CompositeConstruct %fa0_" << tag << ", %fa1_"
            << tag << ", %fa2_" << tag << ", %fa3_" << tag
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, tag + "p0", dm, "%fa0_" + tag, "%fa1_" + tag, "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "p1", dm, "%fa2_" + tag, "%fa3_" + tag, "%pk1_" + tag);
        out << "            %ov_" << tag << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_"
            << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
            << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
            << " : vector<2xi32>\n";
      }
    };
    out << "          ^t2b_f32:\n";
    emit_tl2_bwd_dt(0, "t2b32");
    out << "            spirv.Branch ^t2b_d\n"
        << "          ^t2b_16:\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_bf, ^t2b_bf, ^t2b_f16\n"
        << "            ^t2b_bf:\n";
    emit_tl2_bwd_dt(1, "t2bbf");
    out << "              spirv.Branch ^t2b_16d\n"
        << "            ^t2b_f16:\n";
    emit_tl2_bwd_dt(2, "t2b16");
    out << "              spirv.Branch ^t2b_16d\n"
        << "            ^t2b_16d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^t2b_d\n"
        << "          ^t2b_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n";
  }

  out << "          spirv.Branch ^v_end\n"
      << "        ^v_end:\n"
      << "          spirv.mlir.merge\n"
      << "        }\n"
      << "        spirv.Branch ^vec_done\n"
      // =====================================================================
      // Non-2x paths (compute exact PyTorch scales ONCE, then v4o or general!)
      // =====================================================================
      << "      ^nonvec:\n"
      << "        %Df = spirv.ConvertUToF %D : i32 to f32\n"
      << "        %Hf = spirv.ConvertUToF %H : i32 to f32\n"
      << "        %Wf = spirv.ConvertUToF %W : i32 to f32\n"
      << "        %oDf = spirv.ConvertUToF %oD : i32 to f32\n"
      << "        %oHf = spirv.ConvertUToF %oH : i32 to f32\n"
      << "        %oWf = spirv.ConvertUToF %oW : i32 to f32\n"
      << "        %Dm1f = spirv.ConvertUToF %Dm1 : i32 to f32\n"
      << "        %Hm1f = spirv.ConvertUToF %Hm1 : i32 to f32\n"
      << "        %Wm1f = spirv.ConvertUToF %Wm1 : i32 to f32\n"
      << "        %oDgt1 = spirv.UGreaterThan %oD, %c1 : i32\n"
      << "        %oDm1r = spirv.ISub %oD, %c1 : i32\n"
      << "        %oDm1s = spirv.Select %oDgt1, %oDm1r, %c1 : i1, i32\n"
      << "        %oDm1f = spirv.ConvertUToF %oDm1s : i32 to f32\n"
      << "        %oHgt1 = spirv.UGreaterThan %oH, %c1 : i32\n"
      << "        %oHm1r = spirv.ISub %oH, %c1 : i32\n"
      << "        %oHm1s = spirv.Select %oHgt1, %oHm1r, %c1 : i1, i32\n"
      << "        %oHm1f = spirv.ConvertUToF %oHm1s : i32 to f32\n"
      << "        %oWgt1 = spirv.UGreaterThan %oW, %c1 : i32\n"
      << "        %oWm1r = spirv.ISub %oW, %c1 : i32\n"
      << "        %oWm1s = spirv.Select %oWgt1, %oWm1r, %c1 : i1, i32\n"
      << "        %oWm1f = spirv.ConvertUToF %oWm1s : i32 to f32\n"
      << "        %sdr = spirv.Bitcast %sc_db : i32 to f32\n"
      << "        %shr = spirv.Bitcast %sc_hb : i32 to f32\n"
      << "        %swr = spirv.Bitcast %sc_wb : i32 to f32\n"
      << "        %sdz = spirv.IEqual %sc_db, %c0 : i32\n"
      << "        %shz = spirv.IEqual %sc_hb, %c0 : i32\n"
      << "        %swz = spirv.IEqual %sc_wb, %c0 : i32\n";
  b206::emit_exact_fdiv(out, "tl3dl", "%Df", "%oDf", "%sdl");
  b206::emit_exact_fdiv(out, "tl3hl", "%Hf", "%oHf", "%shl");
  b206::emit_exact_fdiv(out, "tl3wl", "%Wf", "%oWf", "%swl");
  b206::emit_exact_fdiv(out, "tl3da", "%Dm1f", "%oDm1f", "%sda0");
  b206::emit_exact_fdiv(out, "tl3ha", "%Hm1f", "%oHm1f", "%sha0");
  b206::emit_exact_fdiv(out, "tl3wa", "%Wm1f", "%oWm1f", "%swa0");
  out << "        %sda = spirv.Select %oDgt1, %sda0, %z_f : i1, f32\n"
      << "        %sdd = spirv.Select %align_corners, %sda, %sdl : i1, f32\n"
      << "        %sd_tl = spirv.Select %sdz, %sdd, %sdr : i1, f32\n"
      << "        %sha = spirv.Select %oHgt1, %sha0, %z_f : i1, f32\n"
      << "        %shd = spirv.Select %align_corners, %sha, %shl : i1, f32\n"
      << "        %sh_tl = spirv.Select %shz, %shd, %shr : i1, f32\n"
      << "        %swa = spirv.Select %oWgt1, %swa0, %z_f : i1, f32\n"
      << "        %swd = spirv.Select %align_corners, %swa, %swl : i1, f32\n"
      << "        %sw_tl = spirv.Select %swz, %swd, %swr : i1, f32\n";

  if (!is_bwd) {
    // Fast Path 2 (bit8=0x100, oW%4==0): hoist d/h coords & row bases once per 4 outputs!
    out << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %is_v4o, ^v4o_br, ^gen_br\n"
        << "        ^v4o_br:\n"
        << "          %owq = spirv.ShiftRightLogical %oW, %c2 : i32, i32\n"
        << "          %owq_ok = spirv.INotEqual %owq, %c0 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %owq_ok, ^v4o_go, ^v4o_end\n"
        << "          ^v4o_go:\n"
        << "            %v4_t = spirv.UMod %gidx, %owq : i32\n"
        << "            %v4_t0 = spirv.UDiv %gidx, %owq : i32\n"
        << "            %v4_oh = spirv.UMod %v4_t0, %oH : i32\n"
        << "            %v4_t1 = spirv.UDiv %v4_t0, %oH : i32\n"
        << "            %v4_od = spirv.UMod %v4_t1, %oD : i32\n"
        << "            %v4_nc = spirv.UDiv %v4_t1, %oD : i32\n"
        << "            %v4_ow0 = spirv.ShiftLeftLogical %v4_t, %c2 : i32, i32\n";
    b206::emit_bl_coord(out, "v4d", "%v4_od", "%sd_tl", "%Dm1", "%Dm1f", "%v4_d0", "%v4_d1",
                        "%v4_dl0", "%v4_dl1");
    b206::emit_bl_coord(out, "v4h", "%v4_oh", "%sh_tl", "%Hm1", "%Hm1f", "%v4_h0", "%v4_h1",
                        "%v4_hl0", "%v4_hl1");
    out << "            %v4_ip = spirv.IMul %v4_nc, %DHW : i32\n"
        << "            %v4_d0p = spirv.IMul %v4_d0, %HW : i32\n"
        << "            %v4_d1p = spirv.IMul %v4_d1, %HW : i32\n"
        << "            %v4_h0w = spirv.IMul %v4_h0, %W : i32\n"
        << "            %v4_h1w = spirv.IMul %v4_h1, %W : i32\n"
        << "            %v4_b0 = spirv.IAdd %v4_ip, %v4_d0p : i32\n"
        << "            %v4_b1 = spirv.IAdd %v4_ip, %v4_d1p : i32\n"
        << "            %v4_r00 = spirv.IAdd %v4_b0, %v4_h0w : i32\n"
        << "            %v4_r01 = spirv.IAdd %v4_b0, %v4_h1w : i32\n"
        << "            %v4_r10 = spirv.IAdd %v4_b1, %v4_h0w : i32\n"
        << "            %v4_r11 = spirv.IAdd %v4_b1, %v4_h1w : i32\n"
        << "            spirv.mlir.selection {\n"
        << "              spirv.BranchConditional %dt_f32, ^v4_f32, ^v4_16\n";
    auto emit_v4o_dt = [&](int dm, const std::string& tag) {
      std::string res[4];
      for (int k = 0; k < 4; ++k) {
        const std::string kt = tag + "_k" + std::to_string(k);
        res[k] = "%res_" + kt;
        if (k == 0) {
          out << "            %ow_" << kt << " = spirv.IAdd %v4_ow0, %c0 : i32\n";
        } else {
          out << "            %ow_" << kt << " = spirv.IAdd %v4_ow0, %c" << k << " : i32\n";
        }
        b206::emit_bl_coord(out, kt, "%ow_" + kt, "%sw_tl", "%Wm1", "%Wm1f", "%w0_" + kt,
                            "%w1_" + kt, "%wl0_" + kt, "%wl1_" + kt);
        out << "            %e000_" << kt << " = spirv.IAdd %v4_r00, %w0_" << kt << " : i32\n"
            << "            %e001_" << kt << " = spirv.IAdd %v4_r00, %w1_" << kt << " : i32\n"
            << "            %e010_" << kt << " = spirv.IAdd %v4_r01, %w0_" << kt << " : i32\n"
            << "            %e011_" << kt << " = spirv.IAdd %v4_r01, %w1_" << kt << " : i32\n"
            << "            %e100_" << kt << " = spirv.IAdd %v4_r10, %w0_" << kt << " : i32\n"
            << "            %e101_" << kt << " = spirv.IAdd %v4_r10, %w1_" << kt << " : i32\n"
            << "            %e110_" << kt << " = spirv.IAdd %v4_r11, %w0_" << kt << " : i32\n"
            << "            %e111_" << kt << " = spirv.IAdd %v4_r11, %w1_" << kt << " : i32\n";
        emit_compact_p2_load_sc(out, kt + "_000", dm, "%b1_f32", "%b1_i16", "%e000_" + kt, "%v000_" + kt);
        emit_compact_p2_load_sc(out, kt + "_001", dm, "%b1_f32", "%b1_i16", "%e001_" + kt, "%v001_" + kt);
        emit_compact_p2_load_sc(out, kt + "_010", dm, "%b1_f32", "%b1_i16", "%e010_" + kt, "%v010_" + kt);
        emit_compact_p2_load_sc(out, kt + "_011", dm, "%b1_f32", "%b1_i16", "%e011_" + kt, "%v011_" + kt);
        emit_compact_p2_load_sc(out, kt + "_100", dm, "%b1_f32", "%b1_i16", "%e100_" + kt, "%v100_" + kt);
        emit_compact_p2_load_sc(out, kt + "_101", dm, "%b1_f32", "%b1_i16", "%e101_" + kt, "%v101_" + kt);
        emit_compact_p2_load_sc(out, kt + "_110", dm, "%b1_f32", "%b1_i16", "%e110_" + kt, "%v110_" + kt);
        emit_compact_p2_load_sc(out, kt + "_111", dm, "%b1_f32", "%b1_i16", "%e111_" + kt, "%v111_" + kt);
        out << "            %c00a_" << kt << " = spirv.FMul %wl0_" << kt << ", %v000_" << kt << " : f32\n"
            << "            %c00_" << kt << " = spirv.GL.Fma %wl1_" << kt << ", %v001_" << kt << ", %c00a_" << kt << " : f32\n"
            << "            %c01a_" << kt << " = spirv.FMul %wl0_" << kt << ", %v010_" << kt << " : f32\n"
            << "            %c01_" << kt << " = spirv.GL.Fma %wl1_" << kt << ", %v011_" << kt << ", %c01a_" << kt << " : f32\n"
            << "            %c10a_" << kt << " = spirv.FMul %wl0_" << kt << ", %v100_" << kt << " : f32\n"
            << "            %c10_" << kt << " = spirv.GL.Fma %wl1_" << kt << ", %v101_" << kt << ", %c10a_" << kt << " : f32\n"
            << "            %c11a_" << kt << " = spirv.FMul %wl0_" << kt << ", %v110_" << kt << " : f32\n"
            << "            %c11_" << kt << " = spirv.GL.Fma %wl1_" << kt << ", %v111_" << kt << ", %c11a_" << kt << " : f32\n"
            << "            %c0a_" << kt << " = spirv.FMul %v4_hl0, %c00_" << kt << " : f32\n"
            << "            %c0_" << kt << " = spirv.GL.Fma %v4_hl1, %c01_" << kt << ", %c0a_" << kt << " : f32\n"
            << "            %c1a_" << kt << " = spirv.FMul %v4_hl0, %c10_" << kt << " : f32\n"
            << "            %c1_" << kt << " = spirv.GL.Fma %v4_hl1, %c11_" << kt << ", %c1a_" << kt << " : f32\n"
            << "            %ra_" << kt << " = spirv.FMul %v4_dl0, %c0_" << kt << " : f32\n"
            << "            " << res[k] << " = spirv.GL.Fma %v4_dl1, %c1_" << kt << ", %ra_" << kt << " : f32\n";
      }
      if (dm == 0) {
        out << "            %ov_" << tag << " = spirv.CompositeConstruct " << res[0] << ", "
            << res[1] << ", " << res[2] << ", " << res[3]
            << " : (f32, f32, f32, f32) -> vector<4xf32>\n"
            << "            %dp_" << tag << " = spirv.AccessChain %b0_v4f[%c0, %gidx] : " << sbV4F32
            << ", i32, i32 -> !spirv.ptr<vector<4xf32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
            << " : vector<4xf32>\n";
      } else {
        b206::emit_pack2_16(out, tag + "p0", dm, res[0], res[1], "%pk0_" + tag);
        b206::emit_pack2_16(out, tag + "p1", dm, res[2], res[3], "%pk1_" + tag);
        out << "            %ov_" << tag << " = spirv.CompositeConstruct %pk0_" << tag << ", %pk1_"
            << tag << " : (i32, i32) -> vector<2xi32>\n"
            << "            %dp_" << tag << " = spirv.AccessChain %b0_v2i[%c0, %gidx] : " << sbV2I32
            << ", i32, i32 -> !spirv.ptr<vector<2xi32>, StorageBuffer>\n"
            << "            spirv.Store \"StorageBuffer\" %dp_" << tag << ", %ov_" << tag
            << " : vector<2xi32>\n";
      }
    };
    out << "            ^v4_f32:\n";
    emit_v4o_dt(0, "v432");
    out << "              spirv.Branch ^v4_d\n"
        << "            ^v4_16:\n"
        << "              spirv.mlir.selection {\n"
        << "                spirv.BranchConditional %dt_bf, ^v4_bf, ^v4_f16\n"
        << "              ^v4_bf:\n";
    emit_v4o_dt(1, "v4bf");
    out << "                spirv.Branch ^v4_16d\n"
        << "              ^v4_f16:\n";
    emit_v4o_dt(2, "v416");
    out << "                spirv.Branch ^v4_16d\n"
        << "              ^v4_16d:\n"
        << "                spirv.mlir.merge\n"
        << "              }\n"
        << "              spirv.Branch ^v4_d\n"
        << "            ^v4_d:\n"
        << "              spirv.mlir.merge\n"
        << "            }\n"
        << "            spirv.Branch ^v4o_end\n"
        << "          ^v4o_end:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nv_md\n"
        // General Trilinear3d fwd (hoisted dtype switch!)
        << "        ^gen_br:\n"
        << "          %ow = spirv.UMod %gidx, %oW : i32\n"
        << "          %gt0 = spirv.UDiv %gidx, %oW : i32\n"
        << "          %oh = spirv.UMod %gt0, %oH : i32\n"
        << "          %gt1 = spirv.UDiv %gt0, %oH : i32\n"
        << "          %od = spirv.UMod %gt1, %oD : i32\n"
        << "          %nc = spirv.UDiv %gt1, %oD : i32\n";
    b206::emit_bl_coord(out, "gd", "%od", "%sd_tl", "%Dm1", "%Dm1f", "%gd0", "%gd1", "%gdl0", "%gdl1");
    b206::emit_bl_coord(out, "gh", "%oh", "%sh_tl", "%Hm1", "%Hm1f", "%gh0", "%gh1", "%ghl0", "%ghl1");
    b206::emit_bl_coord(out, "gw", "%ow", "%sw_tl", "%Wm1", "%Wm1f", "%gw0", "%gw1", "%gwl0", "%gwl1");
    out << "          %g_ip = spirv.IMul %nc, %DHW : i32\n"
        << "          %g_d0p = spirv.IMul %gd0, %HW : i32\n"
        << "          %g_d1p = spirv.IMul %gd1, %HW : i32\n"
        << "          %g_h0w = spirv.IMul %gh0, %W : i32\n"
        << "          %g_h1w = spirv.IMul %gh1, %W : i32\n"
        << "          %g_b0 = spirv.IAdd %g_ip, %g_d0p : i32\n"
        << "          %g_b1 = spirv.IAdd %g_ip, %g_d1p : i32\n"
        << "          %g_r00 = spirv.IAdd %g_b0, %g_h0w : i32\n"
        << "          %g_r01 = spirv.IAdd %g_b0, %g_h1w : i32\n"
        << "          %g_r10 = spirv.IAdd %g_b1, %g_h0w : i32\n"
        << "          %g_r11 = spirv.IAdd %g_b1, %g_h1w : i32\n"
        << "          %e000 = spirv.IAdd %g_r00, %gw0 : i32\n"
        << "          %e001 = spirv.IAdd %g_r00, %gw1 : i32\n"
        << "          %e010 = spirv.IAdd %g_r01, %gw0 : i32\n"
        << "          %e011 = spirv.IAdd %g_r01, %gw1 : i32\n"
        << "          %e100 = spirv.IAdd %g_r10, %gw0 : i32\n"
        << "          %e101 = spirv.IAdd %g_r10, %gw1 : i32\n"
        << "          %e110 = spirv.IAdd %g_r11, %gw0 : i32\n"
        << "          %e111 = spirv.IAdd %g_r11, %gw1 : i32\n"
        << "          spirv.mlir.selection {\n"
        << "            spirv.BranchConditional %dt_f32, ^gn_f32, ^gn_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gf32" : (dm == 1 ? "gfbf" : "gf16");
      if (dm == 0) {
        out << "          ^gn_f32:\n";
      } else if (dm == 1) {
        out << "          ^gn_16:\n"
            << "            spirv.mlir.selection {\n"
            << "              spirv.BranchConditional %dt_bf, ^gn_bf, ^gn_f16\n"
            << "            ^gn_bf:\n";
      } else {
        out << "            ^gn_f16:\n";
      }
      emit_compact_p2_load_sc(out, tag + "_000", dm, "%b1_f32", "%b1_i16", "%e000", "%v000_" + tag);
      emit_compact_p2_load_sc(out, tag + "_001", dm, "%b1_f32", "%b1_i16", "%e001", "%v001_" + tag);
      emit_compact_p2_load_sc(out, tag + "_010", dm, "%b1_f32", "%b1_i16", "%e010", "%v010_" + tag);
      emit_compact_p2_load_sc(out, tag + "_011", dm, "%b1_f32", "%b1_i16", "%e011", "%v011_" + tag);
      emit_compact_p2_load_sc(out, tag + "_100", dm, "%b1_f32", "%b1_i16", "%e100", "%v100_" + tag);
      emit_compact_p2_load_sc(out, tag + "_101", dm, "%b1_f32", "%b1_i16", "%e101", "%v101_" + tag);
      emit_compact_p2_load_sc(out, tag + "_110", dm, "%b1_f32", "%b1_i16", "%e110", "%v110_" + tag);
      emit_compact_p2_load_sc(out, tag + "_111", dm, "%b1_f32", "%b1_i16", "%e111", "%v111_" + tag);
      out << "            %c00a_" << tag << " = spirv.FMul %gwl0, %v000_" << tag << " : f32\n"
          << "            %c00_" << tag << " = spirv.GL.Fma %gwl1, %v001_" << tag << ", %c00a_" << tag << " : f32\n"
          << "            %c01a_" << tag << " = spirv.FMul %gwl0, %v010_" << tag << " : f32\n"
          << "            %c01_" << tag << " = spirv.GL.Fma %gwl1, %v011_" << tag << ", %c01a_" << tag << " : f32\n"
          << "            %c10a_" << tag << " = spirv.FMul %gwl0, %v100_" << tag << " : f32\n"
          << "            %c10_" << tag << " = spirv.GL.Fma %gwl1, %v101_" << tag << ", %c10a_" << tag << " : f32\n"
          << "            %c11a_" << tag << " = spirv.FMul %gwl0, %v110_" << tag << " : f32\n"
          << "            %c11_" << tag << " = spirv.GL.Fma %gwl1, %v111_" << tag << ", %c11a_" << tag << " : f32\n"
          << "            %c0a_" << tag << " = spirv.FMul %ghl0, %c00_" << tag << " : f32\n"
          << "            %c0_" << tag << " = spirv.GL.Fma %ghl1, %c01_" << tag << ", %c0a_" << tag << " : f32\n"
          << "            %c1a_" << tag << " = spirv.FMul %ghl0, %c10_" << tag << " : f32\n"
          << "            %c1_" << tag << " = spirv.GL.Fma %ghl1, %c11_" << tag << ", %c1a_" << tag << " : f32\n"
          << "            %ra_" << tag << " = spirv.FMul %gdl0, %c0_" << tag << " : f32\n"
          << "            %res_" << tag << " = spirv.GL.Fma %gdl1, %c1_" << tag << ", %ra_" << tag << " : f32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%res_" + tag);
      if (dm == 0) {
        out << "            spirv.Branch ^gn_d\n";
      } else if (dm == 1) {
        out << "              spirv.Branch ^gn_16d\n";
      } else {
        out << "              spirv.Branch ^gn_16d\n"
            << "            ^gn_16d:\n"
            << "              spirv.mlir.merge\n"
            << "            }\n"
            << "            spirv.Branch ^gn_d\n";
      }
    }
    out << "          ^gn_d:\n"
        << "            spirv.mlir.merge\n"
        << "          }\n"
        << "          spirv.Branch ^nv_md\n"
        << "        ^nv_md:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  } else {
    // General Trilinear3d bwd: 0 atomics, exact separable tent weights + tightened bounds!
    out << "        %iw = spirv.UMod %gidx, %W : i32\n"
        << "        %gt0 = spirv.UDiv %gidx, %W : i32\n"
        << "        %ih = spirv.UMod %gt0, %H : i32\n"
        << "        %gt1 = spirv.UDiv %gt0, %H : i32\n"
        << "        %id = spirv.UMod %gt1, %D : i32\n"
        << "        %nc = spirv.UDiv %gt1, %D : i32\n"
        << "        %op = spirv.IMul %nc, %oDHW : i32\n"
        << "        %id_f = spirv.ConvertUToF %id : i32 to f32\n"
        << "        %ih_f = spirv.ConvertUToF %ih : i32 to f32\n"
        << "        %iw_f = spirv.ConvertUToF %iw : i32 to f32\n"
        << "        %adj = spirv.Select %align_corners, %z_f, %half_f : i1, f32\n"
        << "        %bd0 = spirv.FMul %half_f, %sd_tl : f32\n"
        << "        %bd1 = spirv.FSub %bd0, %half_f : f32\n"
        << "        %bias_d = spirv.Select %align_corners, %z_f, %bd1 : i1, f32\n"
        << "        %bh0 = spirv.FMul %half_f, %sh_tl : f32\n"
        << "        %bh1 = spirv.FSub %bh0, %half_f : f32\n"
        << "        %bias_h = spirv.Select %align_corners, %z_f, %bh1 : i1, f32\n"
        << "        %bw0 = spirv.FMul %half_f, %sw_tl : f32\n"
        << "        %bw1 = spirv.FSub %bw0, %half_f : f32\n"
        << "        %bias_w = spirv.Select %align_corners, %z_f, %bw1 : i1, f32\n";
    auto emit_tent_w = [&](const std::string& pfx, const std::string& ox_i32, const char* sc,
                           const char* bias, const char* max_f, const char* ix_f,
                           const std::string& out_w) {
      out << "            %of_" << pfx << " = spirv.ConvertUToF " << ox_i32 << " : i32 to f32\n"
          << "            %rw_" << pfx << " = spirv.GL.Fma %of_" << pfx << ", " << sc << ", "
          << bias << " : f32\n"
          << "            %c0_" << pfx << " = spirv.GL.FMax %rw_" << pfx << ", %z_f : f32\n"
          << "            %cx_" << pfx << " = spirv.GL.FMin %c0_" << pfx << ", " << max_f
          << " : f32\n"
          << "            %df_" << pfx << " = spirv.FSub %cx_" << pfx << ", " << ix_f << " : f32\n"
          << "            %ad_" << pfx << " = spirv.GL.FAbs %df_" << pfx << " : f32\n"
          << "            %w0_" << pfx << " = spirv.FSub %one_f, %ad_" << pfx << " : f32\n"
          << "            " << out_w << " = spirv.GL.FMax %z_f, %w0_" << pfx << " : f32\n";
    };
    auto emit_bwd_bounds = [&](const char* ax, const char* ix, const char* ix_f, const char* sc,
                               const char* bias, const char* max_i, const char* max_f,
                               const char* oX, const char* out_s, const char* out_e) {
      const std::string t = std::string("tb") + ax;
      out << "        %sp_" << t << " = spirv.FOrdGreaterThan " << sc << ", %z_f : f32\n"
          << "        %ss_" << t << " = spirv.Select %sp_" << t << ", " << sc << ", %one_f : i1, f32\n"
          << "        %lna_" << t << " = spirv.FSub " << ix_f << ", %one_f : f32\n"
          << "        %lnn_" << t << " = spirv.FSub " << ix_f << ", %half_f : f32\n"
          << "        %ln_" << t << " = spirv.Select %align_corners, %lna_" << t << ", %lnn_" << t << " : i1, f32\n"
          << "        %lq_" << t << " = spirv.FDiv %ln_" << t << ", %ss_" << t << " : f32\n"
          << "        %lx_" << t << " = spirv.FSub %lq_" << t << ", %adj : f32\n"
          << "        %lfl_" << t << " = spirv.GL.Floor %lx_" << t << " : f32\n"
          << "        %li0_" << t << " = spirv.ConvertFToS %lfl_" << t << " : f32 to i32\n"
          << "        %li_" << t << " = spirv.ISub %li0_" << t << ", %c1 : i32\n";
      b206::emit_clamp_0_hi(out, t + "s", "%li_" + t, oX, "%os0_" + t);
      out << "        %i0_" << t << " = spirv.IEqual " << ix << ", %c0 : i32\n"
          << "        %snp_" << t << " = spirv.LogicalNot %sp_" << t << " : i1\n"
          << "        %sz_" << t << " = spirv.LogicalOr %i0_" << t << ", %snp_" << t << " : i1\n"
          << "        %osc_" << t << " = spirv.Select %sz_" << t << ", %c0, %os0_" << t << " : i1, i32\n"
          << "        %hna_" << t << " = spirv.FAdd " << ix_f << ", %one_f : f32\n"
          << "        %hnn_" << t << " = spirv.FAdd " << ix_f << ", %three_half_f : f32\n"
          << "        %hn_" << t << " = spirv.Select %align_corners, %hna_" << t << ", %hnn_" << t << " : i1, f32\n"
          << "        %hq_" << t << " = spirv.FDiv %hn_" << t << ", %ss_" << t << " : f32\n"
          << "        %hx_" << t << " = spirv.FSub %hq_" << t << ", %adj : f32\n"
          << "        %hfl_" << t << " = spirv.GL.Floor %hx_" << t << " : f32\n"
          << "        %hi0_" << t << " = spirv.ConvertFToS %hfl_" << t << " : f32 to i32\n"
          << "        %hi_" << t << " = spirv.IAdd %hi0_" << t << ", %c2 : i32\n";
      b206::emit_clamp_0_hi(out, t + "e", "%hi_" + t, oX, "%oe0_" + t);
      out << "        %il_" << t << " = spirv.IEqual " << ix << ", " << max_i << " : i32\n"
          << "        %ef_" << t << " = spirv.LogicalOr %il_" << t << ", %snp_" << t << " : i1\n"
          << "        %oec_" << t << " = spirv.Select %ef_" << t << ", " << oX << ", %oe0_" << t << " : i1, i32\n"
          // Tighten [osc, oec) once so EVERY iteration in the triple loop has strictly positive weight!
          << "        spirv.Store \"Function\" %v_k, %osc_" << t << " : i32\n"
          << "        spirv.mlir.loop {\n"
          << "          spirv.Branch ^tlo_h_" << t << "\n"
          << "        ^tlo_h_" << t << ":\n"
          << "          %tlc_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
          << "          %tll_" << t << " = spirv.ULessThan %tlc_" << t << ", %oec_" << t << " : i32\n"
          << "          spirv.BranchConditional %tll_" << t << ", ^tlo_b_" << t << ", ^tlo_e_" << t << "\n"
          << "        ^tlo_b_" << t << ":\n";
      emit_tent_w(t + "lo", "%tlc_" + t, sc, bias, max_f, ix_f, "%tlw_" + t);
      out << "          %tlz_" << t << " = spirv.FOrdLessThanEqual %tlw_" << t << ", %z_f : f32\n"
          << "          spirv.BranchConditional %tlz_" << t << ", ^tlo_c_" << t << ", ^tlo_e_" << t << "\n"
          << "        ^tlo_c_" << t << ":\n"
          << "          %tln_" << t << " = spirv.IAdd %tlc_" << t << ", %c1 : i32\n"
          << "          spirv.Store \"Function\" %v_k, %tln_" << t << " : i32\n"
          << "          spirv.Branch ^tlo_h_" << t << "\n"
          << "        ^tlo_e_" << t << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n"
          << "        " << out_s << " = spirv.Load \"Function\" %v_k : i32\n"
          << "        spirv.Store \"Function\" %v_k, %oec_" << t << " : i32\n"
          << "        spirv.mlir.loop {\n"
          << "          spirv.Branch ^thi_h_" << t << "\n"
          << "        ^thi_h_" << t << ":\n"
          << "          %thc_" << t << " = spirv.Load \"Function\" %v_k : i32\n"
          << "          %thg_" << t << " = spirv.UGreaterThan %thc_" << t << ", " << out_s << " : i32\n"
          << "          spirv.BranchConditional %thg_" << t << ", ^thi_b_" << t << ", ^thi_e_" << t << "\n"
          << "        ^thi_b_" << t << ":\n"
          << "          %thm_" << t << " = spirv.ISub %thc_" << t << ", %c1 : i32\n";
      emit_tent_w(t + "hi", "%thm_" + t, sc, bias, max_f, ix_f, "%thw_" + t);
      out << "          %thz_" << t << " = spirv.FOrdLessThanEqual %thw_" << t << ", %z_f : f32\n"
          << "          spirv.BranchConditional %thz_" << t << ", ^thi_c_" << t << ", ^thi_e_" << t << "\n"
          << "        ^thi_c_" << t << ":\n"
          << "          spirv.Store \"Function\" %v_k, %thm_" << t << " : i32\n"
          << "          spirv.Branch ^thi_h_" << t << "\n"
          << "        ^thi_e_" << t << ":\n"
          << "          spirv.mlir.merge\n"
          << "        }\n"
          << "        " << out_e << " = spirv.Load \"Function\" %v_k : i32\n";
    };
    emit_bwd_bounds("d", "%id", "%id_f", "%sd_tl", "%bias_d", "%Dm1", "%Dm1f", "%oD", "%ods", "%ode");
    emit_bwd_bounds("h", "%ih", "%ih_f", "%sh_tl", "%bias_h", "%Hm1", "%Hm1f", "%oH", "%ohs", "%ohe");
    emit_bwd_bounds("w", "%iw", "%iw_f", "%sw_tl", "%bias_w", "%Wm1", "%Wm1f", "%oW", "%ows", "%owe");
    out << "        %nz_d = spirv.ULessThan %ods, %ode : i32\n"
        << "        %nz_h = spirv.ULessThan %ohs, %ohe : i32\n"
        << "        %nz_w = spirv.ULessThan %ows, %owe : i32\n"
        << "        %nz_0 = spirv.LogicalAnd %nz_d, %nz_h : i1\n"
        << "        %has_nz = spirv.LogicalAnd %nz_0, %nz_w : i1\n"
        << "        spirv.mlir.selection {\n"
        << "          spirv.BranchConditional %dt_f32, ^gb_f32, ^gb_16\n";
    for (int dm = 0; dm < 3; ++dm) {
      const std::string tag = (dm == 0) ? "gb32" : (dm == 1 ? "gbbf" : "gb16");
      if (dm == 0) {
        out << "        ^gb_f32:\n";
      } else if (dm == 1) {
        out << "        ^gb_16:\n"
            << "          spirv.mlir.selection {\n"
            << "            spirv.BranchConditional %dt_bf, ^gb_bf, ^gb_f16\n"
            << "          ^gb_bf:\n";
      } else {
        out << "          ^gb_f16:\n";
      }
      out << "          spirv.Store \"Function\" %v_acc, %z_f : f32\n"
          << "          spirv.mlir.selection {\n"
          << "            spirv.BranchConditional %has_nz, ^go3_" << tag << ", ^sk3_" << tag << "\n"
          << "          ^go3_" << tag << ":\n"
          << "            spirv.Store \"Function\" %v_k, %ods : i32\n"
          << "            spirv.mlir.loop {\n"
          << "              spirv.Branch ^kh_" << tag << "\n"
          << "            ^kh_" << tag << ":\n"
          << "              %od_" << tag << " = spirv.Load \"Function\" %v_k : i32\n"
          << "              %klt_" << tag << " = spirv.ULessThan %od_" << tag << ", %ode : i32\n"
          << "              spirv.BranchConditional %klt_" << tag << ", ^kb_" << tag << ", ^ke_" << tag << "\n"
          << "            ^kb_" << tag << ":\n";
      emit_tent_w(tag + "d", "%od_" + tag, "%sd_tl", "%bias_d", "%Dm1f", "%id_f", "%wd_" + tag);
      out << "              %odp_" << tag << " = spirv.IMul %od_" << tag << ", %oHW : i32\n"
          << "              %od0_" << tag << " = spirv.IAdd %op, %odp_" << tag << " : i32\n"
          << "              spirv.Store \"Function\" %v_a0, %z_f : f32\n"
          << "              spirv.Store \"Function\" %v_i, %ohs : i32\n"
          << "              spirv.mlir.loop {\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ih_" << tag << ":\n"
          << "                %oh_" << tag << " = spirv.Load \"Function\" %v_i : i32\n"
          << "                %ilt_" << tag << " = spirv.ULessThan %oh_" << tag << ", %ohe : i32\n"
          << "                spirv.BranchConditional %ilt_" << tag << ", ^ib_" << tag << ", ^ie_" << tag << "\n"
          << "              ^ib_" << tag << ":\n";
      emit_tent_w(tag + "h", "%oh_" + tag, "%sh_tl", "%bias_h", "%Hm1f", "%ih_f", "%wh_" + tag);
      out << "                %ohw_" << tag << " = spirv.IMul %oh_" << tag << ", %oW : i32\n"
          << "                %or_" << tag << " = spirv.IAdd %od0_" << tag << ", %ohw_" << tag << " : i32\n"
          << "                spirv.Store \"Function\" %v_a1, %z_f : f32\n"
          << "                spirv.Store \"Function\" %v_j, %ows : i32\n"
          << "                spirv.mlir.loop {\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^jh_" << tag << ":\n"
          << "                  %ow_" << tag << " = spirv.Load \"Function\" %v_j : i32\n"
          << "                  %jlt_" << tag << " = spirv.ULessThan %ow_" << tag << ", %owe : i32\n"
          << "                  spirv.BranchConditional %jlt_" << tag << ", ^jb_" << tag << ", ^je_" << tag << "\n"
          << "                ^jb_" << tag << ":\n";
      emit_tent_w(tag + "w", "%ow_" + tag, "%sw_tl", "%bias_w", "%Wm1f", "%iw_f", "%ww_" + tag);
      out << "                  %oi_" << tag << " = spirv.IAdd %or_" << tag << ", %ow_" << tag << " : i32\n";
      emit_compact_p2_load_sc(out, tag + "go", dm, "%b1_f32", "%b1_i16", "%oi_" + tag, "%go_" + tag);
      out << "                  %aw_" << tag << " = spirv.Load \"Function\" %v_a1 : f32\n"
          << "                  %awn_" << tag << " = spirv.GL.Fma %go_" << tag << ", %ww_" << tag
          << ", %aw_" << tag << " : f32\n"
          << "                  spirv.Store \"Function\" %v_a1, %awn_" << tag << " : f32\n"
          << "                  spirv.Branch ^jc_" << tag << "\n"
          << "                ^jc_" << tag << ":\n"
          << "                  %own_" << tag << " = spirv.IAdd %ow_" << tag << ", %c1 : i32\n"
          << "                  spirv.Store \"Function\" %v_j, %own_" << tag << " : i32\n"
          << "                  spirv.Branch ^jh_" << tag << "\n"
          << "                ^je_" << tag << ":\n"
          << "                  spirv.mlir.merge\n"
          << "                }\n"
          << "                %awf_" << tag << " = spirv.Load \"Function\" %v_a1 : f32\n"
          << "                %ah_" << tag << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "                %ahn_" << tag << " = spirv.GL.Fma %awf_" << tag << ", %wh_" << tag
          << ", %ah_" << tag << " : f32\n"
          << "                spirv.Store \"Function\" %v_a0, %ahn_" << tag << " : f32\n"
          << "                spirv.Branch ^ic_" << tag << "\n"
          << "              ^ic_" << tag << ":\n"
          << "                %ohn_" << tag << " = spirv.IAdd %oh_" << tag << ", %c1 : i32\n"
          << "                spirv.Store \"Function\" %v_i, %ohn_" << tag << " : i32\n"
          << "                spirv.Branch ^ih_" << tag << "\n"
          << "              ^ie_" << tag << ":\n"
          << "                spirv.mlir.merge\n"
          << "              }\n"
          << "              %ahf_" << tag << " = spirv.Load \"Function\" %v_a0 : f32\n"
          << "              %ad_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n"
          << "              %adn_" << tag << " = spirv.GL.Fma %ahf_" << tag << ", %wd_" << tag
          << ", %ad_" << tag << " : f32\n"
          << "              spirv.Store \"Function\" %v_acc, %adn_" << tag << " : f32\n"
          << "              spirv.Branch ^kc_" << tag << "\n"
          << "            ^kc_" << tag << ":\n"
          << "              %odn_" << tag << " = spirv.IAdd %od_" << tag << ", %c1 : i32\n"
          << "              spirv.Store \"Function\" %v_k, %odn_" << tag << " : i32\n"
          << "              spirv.Branch ^kh_" << tag << "\n"
          << "            ^ke_" << tag << ":\n"
          << "              spirv.mlir.merge\n"
          << "            }\n"
          << "            spirv.Branch ^sk3_" << tag << "\n"
          << "          ^sk3_" << tag << ":\n"
          << "            spirv.mlir.merge\n"
          << "          }\n"
          << "          %fin_" << tag << " = spirv.Load \"Function\" %v_acc : f32\n";
      emit_compact_p2_store_sc(out, tag + "st", dm, "%gidx", "%fin_" + tag);
      if (dm == 0) {
        out << "          spirv.Branch ^gb_d\n";
      } else if (dm == 1) {
        out << "            spirv.Branch ^gb_16d\n";
      } else {
        out << "            spirv.Branch ^gb_16d\n"
            << "          ^gb_16d:\n"
            << "            spirv.mlir.merge\n"
            << "          }\n"
            << "          spirv.Branch ^gb_d\n";
      }
    }
    out << "        ^gb_d:\n"
        << "          spirv.mlir.merge\n"
        << "        }\n";
  }

  out << "        spirv.Branch ^vec_done\n"
      << "      ^vec_done:\n"
      << "        spirv.mlir.merge\n"
      << "      }\n"
      << "      spirv.Branch ^end_all\n"
      << "    ^end_all:\n"
      << "      spirv.mlir.merge\n"
      << "    }\n"
      << "    spirv.Return\n"
      << "  }\n"
      << "  spirv.EntryPoint \"GLCompute\" " << fn_sym
      << ", @__builtin_var_LocalInvocationId__, @__builtin_var_WorkgroupId__, "
      << "@arg0_f32, @arg0_i16, @arg0_v4f, @arg0_v2i, "
      << (!is_bwd ? "@arg0_v4i, @arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v2i, "
                  : "@arg1_f32, @arg1_i16, @arg1_v4f, @arg1_v4i, ")
      << "@arg2, @arg3, @arg4, @arg5, @arg6, @arg7, @arg8, @arg9, @arg10\n"
      << "  spirv.ExecutionMode " << fn_sym << " \"LocalSize\", 128, 1, 1\n"
      << "}\n";
  return out.str();
}
