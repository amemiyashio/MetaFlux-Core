#!/usr/bin/env python3
"""Compile, optimize, validate and embed Vulkan-Uni GLSL 460 kernels as MFSPV2 SPIR-V."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
TARGET_DIR = SCRIPT_DIR.parent
KERNELS_DIR = TARGET_DIR / "kernels"
OUT_HEADER = TARGET_DIR / "include/metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"

MODE_BDA_PUSH_CONST = 0
MODE_SSBO_PUSH_DESC = 1

# (kernel_id, filename, entry_point, mode, required_subgroup_size, push_constant_bytes, ssbo_bindings)
KERNEL_SPECS = [
    ("elementwise_add_i32", "elementwise_add_i32.comp", "main", MODE_BDA_PUSH_CONST, 0, 28, 0),
    ("silu_mul_f32", "silu_mul_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 28, 0),
    ("rmsnorm_f32", "rmsnorm_f32.comp", "main", MODE_BDA_PUSH_CONST, 32, 36, 0),
    ("rope_f32", "rope_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 36, 0),
    ("gemm_coopmat_fp16", "gemm_coopmat_fp16.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    ("gemm_tiled_f32", "gemm_tiled_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("gemv_w4", "gemv_w4.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("flash_attention_v2", "flash_attention_v2.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    (
        "flash_attention_v2_coopmat_fp16",
        "flash_attention_v2_coopmat_fp16.comp",
        "main",
        MODE_BDA_PUSH_CONST,
        32,
        64,
        0,
    ),
    ("stream_triad_f32", "stream_triad_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 32, 0),
    ("fma_ilp16_f32", "fma_ilp16_f32.comp", "main", MODE_BDA_PUSH_CONST, 32, 20, 0),
    # Universal GGML full-model LLM serving kernel suite (pure Vulkan 1.3 + BDA + Wave32 CoopMat).
    ("ggml_cast_f32_to_f16", "ggml_cast_f32_to_f16.comp", "main", MODE_BDA_PUSH_CONST, 0, 24, 0),
    ("ggml_rmsnorm_f32", "ggml_rmsnorm_f32.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_elementwise_f32", "ggml_elementwise_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("ggml_rope_table_f32", "ggml_rope_table_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 48, 0),
    ("ggml_rope_neox_f32", "ggml_rope_neox_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("ggml_rope_neox_kv", "ggml_rope_neox_kv.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_kv_set_rows", "ggml_kv_set_rows.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    ("ggml_get_rows", "ggml_get_rows.comp", "main", MODE_BDA_PUSH_CONST, 0, 56, 0),
    ("ggml_gemm_w4a16_coopmat", "ggml_gemm_w4a16_coopmat.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    ("ggml_gemm_w4a16_coopmat_qkv", "ggml_gemm_w4a16_coopmat_qkv.comp", "main", MODE_BDA_PUSH_CONST, 32, 128, 0),
    ("ggml_ffn_w4a16_coopmat_swiglu", "ggml_ffn_w4a16_coopmat_swiglu.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_ffn_w4a16_gemv_swiglu", "ggml_ffn_w4a16_gemv_swiglu.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_gemv_w4a16_qkv", "ggml_gemv_w4a16_qkv.comp", "main", MODE_BDA_PUSH_CONST, 32, 128, 0),
    ("ggml_gemv_w4a16_m1", "ggml_gemv_w4a16_m1.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_gemv_w4a16_rows", "ggml_gemv_w4a16_rows.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_split_k_reduce_f4", "ggml_split_k_reduce_f4.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("ggml_split_k_reduce_swiglu", "ggml_split_k_reduce_swiglu.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("ggml_split_k_reduce_res_rmsnorm", "ggml_split_k_reduce_res_rmsnorm.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_gemm_affine_coopmat", "ggml_gemm_affine_coopmat.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    ("ggml_ffn_affine_u4_coopmat_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu.comp", "main", MODE_BDA_PUSH_CONST, 32, 80, 0),
    ("ggml_gemv_affine_m1", "ggml_gemv_affine_m1.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_gemv_affine", "ggml_gemv_affine.comp", "main", MODE_BDA_PUSH_CONST, 32, 60, 0),
    ("ggml_attn_mask_ranges_f16", "ggml_attn_mask_ranges_f16.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("ggml_flash_attn_gqa128", "ggml_flash_attn_gqa128.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_flash_attn_gqa128_coopmat", "ggml_flash_attn_gqa128_coopmat.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_flash_attn_gqa128_coopmat128", "ggml_flash_attn_gqa128_coopmat128.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_flash_attn_gqa128_split", "ggml_flash_attn_gqa128_split.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_flash_attn_gqa128_sparse", "ggml_flash_attn_gqa128_sparse.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_flash_attn_gqa128_sparse_wmma", "ggml_flash_attn_gqa128_sparse_wmma.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("ggml_kv_sparse_score_f16", "ggml_kv_sparse_score_f16.comp", "main", MODE_BDA_PUSH_CONST, 32, 104, 0),
    ("ggml_kv_sparse_score_topk", "ggml_kv_sparse_score_topk.comp", "main", MODE_BDA_PUSH_CONST, 32, 104, 0),
    ("ggml_flash_attn_gqa128_combine", "ggml_flash_attn_gqa128_combine.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    ("ggml_flash_attn_generic", "ggml_flash_attn_generic.comp", "main", MODE_BDA_PUSH_CONST, 32, 112, 0),
    ("ggml_top_k_f32", "ggml_top_k_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 88, 0),
    ("ggml_argsort_f32", "ggml_argsort_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 48, 0),
    ("ggml_argmax_f32", "ggml_argmax_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 32, 0),
    ("ggml_fill_f32", "ggml_fill_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 16, 0),
    ("ggml_pad_f32_2d", "ggml_pad_f32_2d.comp", "main", MODE_BDA_PUSH_CONST, 0, 56, 0),
    ("ggml_gemm_f32_small", "ggml_gemm_f32_small.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("ggml_gemm_f32_small_t32", "ggml_gemm_f32_small_t32.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("ggml_gemm_f16_wmma", "ggml_gemm_f16_wmma.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_gemm_f32_small_kv", "ggml_gemm_f32_small_kv.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_rope_gemm_f32_small", "ggml_rope_gemm_f32_small.comp", "main", MODE_BDA_PUSH_CONST, 32, 80, 0),
    ("ggml_rope_gemm_f16_wmma", "ggml_rope_gemm_f16_wmma.comp", "main", MODE_BDA_PUSH_CONST, 32, 80, 0),
    ("ggml_rope_fwht128", "ggml_rope_fwht128.comp", "main", MODE_BDA_PUSH_CONST, 32, 80, 0),
    ("ggml_fwht_kv", "ggml_fwht_kv.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("ggml_sample_fixed_f32", "ggml_sample_fixed_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 64, 0),
    ("ggml_rejection_sample_f32", "ggml_rejection_sample_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 72, 0),
    ("ggml_pack_weights", "ggml_pack_weights.comp", "main", MODE_BDA_PUSH_CONST, 0, 48, 0),
    # P2.3b next-gen LLM operators (Paged Attention, SpecConst FP8/MXFP4 Group-32 GEMM, MoE Grouped GEMM).
    ("paged_attention_f16", "paged_attention_f16.comp", "main", MODE_BDA_PUSH_CONST, 32, 88, 0),
    ("gemm_fp8_mxfp4_group32", "gemm_fp8_mxfp4_group32.comp", "main", MODE_BDA_PUSH_CONST, 32, 48, 0),
    ("moe_grouped_gemm_f16", "moe_grouped_gemm_f16.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    # Route B next-gen DeepSeek-inspired operators (V41 FP8/FP4 MLA, DeepSelect, MoE chain, Certified FP8 SwiGLU).
    ("kv_quant_v41", "kv_quant_v41.comp", "main", MODE_BDA_PUSH_CONST, 32, 48, 0),
    ("mla_decode_v41", "mla_decode_v41.comp", "main", MODE_BDA_PUSH_CONST, 32, 92, 0),
    ("deep_select_topk_f32", "deep_select_topk_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 48, 0),
    ("moe_topk_router_f32", "moe_topk_router_f32.comp", "main", MODE_BDA_PUSH_CONST, 32, 64, 0),
    ("moe_permute_tokens", "moe_permute_tokens.comp", "main", MODE_BDA_PUSH_CONST, 0, 64, 0),
    ("moe_unpermute_combine_f32", "moe_unpermute_combine_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 56, 0),
    ("moe_grouped_gemm_quant", "moe_grouped_gemm_quant.comp", "main", MODE_BDA_PUSH_CONST, 32, 80, 0),
    ("ggml_mul_mat_id_f16", "ggml_mul_mat_id_f16.comp", "main", MODE_BDA_PUSH_CONST, 32, 116, 0),
    ("swiglu_to_fp8_certified", "swiglu_to_fp8_certified.comp", "main", MODE_BDA_PUSH_CONST, 32, 56, 0),
    # Route C: Zero-copy structured output bitmask & GPU-native resilient collective allreduce.
    ("apply_vocab_bitmask_f32", "apply_vocab_bitmask_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("collective_allreduce_f32", "collective_allreduce_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 48, 0),
]


def find_tool(name: str) -> str:
    sdk = os.environ.get("VULKAN_SDK", "")
    if sdk:
        candidate = Path(sdk) / "bin" / name
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise RuntimeError(f"Required Vulkan shader tool not found: {name}")


def pack_mfspv2(
    spv_bytes: bytes,
    entry: str,
    mode: int,
    required_subgroup_size: int,
    push_constant_bytes: int,
    ssbo_bindings: int,
    spec_consts: list[tuple[int, int]] | None = None,
) -> bytes:
    entry_bytes = entry.encode("utf-8")
    spec_consts = spec_consts or []
    hdr = struct.pack(
        "<8s6I",
        b"MFSPV2\x00\x00",
        mode,
        required_subgroup_size,
        push_constant_bytes,
        ssbo_bindings,
        len(entry_bytes),
        len(spec_consts),
    )
    pad_len = (-len(entry_bytes)) & 3
    spec_blob = b"".join(struct.pack("<2I", cid, val) for cid, val in spec_consts)
    return hdr + entry_bytes + (b"\x00" * pad_len) + spec_blob + spv_bytes


def compile_kernel(
    glslang: str, spirv_opt: str, spirv_val: str, src: Path, tmp_dir: Path
) -> bytes:
    raw_spv = tmp_dir / f"{src.stem}.raw.spv"
    opt_spv = tmp_dir / f"{src.stem}.opt.spv"
    subprocess.run(
        [
            glslang,
            "-V",
            "--target-env",
            "vulkan1.3",
            "-S",
            "comp",
            "-o",
            str(raw_spv),
            str(src),
        ],
        check=True,
    )
    subprocess.run(
        [spirv_opt, "-O", "--target-env=vulkan1.3", str(raw_spv), "-o", str(opt_spv)],
        check=True,
    )
    subprocess.run(
        [spirv_val, "--target-env", "vulkan1.3", str(opt_spv)],
        check=True,
    )
    data = opt_spv.read_bytes()
    if len(data) < 4 or (len(data) % 4) != 0:
        raise RuntimeError(f"Invalid SPIR-V output size for {src.name}: {len(data)}")
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != 0x07230203:
        raise RuntimeError(f"Invalid SPIR-V magic for {src.name}: 0x{magic:08x}")
    return data


def format_byte_array(name: str, blob: bytes) -> str:
    lines = [f"inline constexpr std::uint8_t kSpv2_{name}[] = {{"]
    for off in range(0, len(blob), 16):
        chunk = blob[off : off + 16]
        hex_vals = ", ".join(f"0x{b:02x}U" for b in chunk)
        lines.append(f"    {hex_vals},")
    lines.append("};")
    return "\n".join(lines)


def generate_header() -> str:
    glslang = find_tool("glslangValidator")
    spirv_opt = find_tool("spirv-opt")
    spirv_val = find_tool("spirv-val")

    entries: list[tuple[str, bytes, str]] = []
    with tempfile.TemporaryDirectory(prefix="metaflux-vuni-spv-") as tmp:
        tmp_dir = Path(tmp)
        for name, filename, entry, mode, req_sg, pc_bytes, ssbo_cnt in KERNEL_SPECS:
            src_path = KERNELS_DIR / filename
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing GLSL kernel source: {src_path}")
            spv = compile_kernel(glslang, spirv_opt, spirv_val, src_path, tmp_dir)
            envelope = pack_mfspv2(spv, entry, mode, req_sg, pc_bytes, ssbo_cnt)
            src_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
            entries.append((name, envelope, src_sha))

    out_lines = [
        "#pragma once",
        "// Auto-generated by compute/targets/vulkan-uni/tools/generate_spirv_bundle.py",
        "// Compiled with glslangValidator (--target-env vulkan1.3) -> spirv-opt -O -> spirv-val.",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <span>",
        "#include <string_view>",
        "",
        "namespace metaflux::compute::vulkan_uni {",
        "",
    ]
    for name, envelope, src_sha in entries:
        out_lines.append(f"// {name} (source sha256 prefix: {src_sha}, {len(envelope)} bytes)")
        out_lines.append(format_byte_array(name, envelope))
        out_lines.append("")

    out_lines.append("struct EmbeddedKernel {")
    out_lines.append("  std::string_view name;")
    out_lines.append("  std::span<const std::uint8_t> artifact;")
    out_lines.append("};")
    out_lines.append("")
    out_lines.append("inline std::span<const std::uint8_t> find_embedded_kernel(std::string_view name) noexcept {")
    for name, _, _ in entries:
        out_lines.append(f'  if (name == "{name}") {{')
        out_lines.append(f"    return std::span<const std::uint8_t>(kSpv2_{name}, sizeof(kSpv2_{name}));")
        out_lines.append("  }")
    out_lines.append("  return {};")
    out_lines.append("}")
    out_lines.append("")
    out_lines.append("} // namespace metaflux::compute::vulkan_uni")
    out_lines.append("")
    return "\n".join(out_lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed header matches freshly compiled SPIR-V bundle",
    )
    args = parser.parse_args()

    generated = generate_header()
    if args.check:
        if not OUT_HEADER.is_file():
            print(f"error: missing generated header: {OUT_HEADER}", file=sys.stderr)
            return 1
        existing = OUT_HEADER.read_text(encoding="utf-8")
        if existing != generated:
            print(
                f"error: {OUT_HEADER} is out of date; re-run generate_spirv_bundle.py",
                file=sys.stderr,
            )
            return 1
        print(f"vulkan-uni SPIR-V bundle verified ({len(KERNEL_SPECS)} kernels, spirv-val clean)")
        return 0

    OUT_HEADER.parent.mkdir(parents=True, exist_ok=True)
    OUT_HEADER.write_text(generated, encoding="utf-8")
    print(f"Generated {OUT_HEADER} ({len(KERNEL_SPECS)} validated MFSPV2 kernels)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
