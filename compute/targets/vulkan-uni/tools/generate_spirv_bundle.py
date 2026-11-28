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
OUT_HEADER = TARGET_DIR / "include/metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"

MODE_BDA_PUSH_CONST = 0
MODE_SSBO_PUSH_DESC = 1

# (kernel_id, filename, entry_point, mode, required_subgroup_size, push_constant_bytes, ssbo_bindings)
KERNEL_SPECS = [
    ("elementwise_add_i32", "elementwise_add_i32.comp", "main", MODE_BDA_PUSH_CONST, 0, 28, 0),
    ("silu_mul_f32", "silu_mul_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 28, 0),
    ("rmsnorm_f32", "rmsnorm_f32.comp", "main", MODE_BDA_PUSH_CONST, 32, 36, 0),
    ("rope_f32", "rope_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 36, 0),
    ("gemm_coopmat_fp16", "gemm_coopmat_fp16.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("gemm_tiled_f32", "gemm_tiled_f32.comp", "main", MODE_BDA_PUSH_CONST, 0, 40, 0),
    ("gemv_w4_i8", "gemv_w4_i8.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
    ("gemv_w4_f16s", "gemv_w4_f16s.comp", "main", MODE_BDA_PUSH_CONST, 32, 40, 0),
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
