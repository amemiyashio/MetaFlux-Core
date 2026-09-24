#!/usr/bin/env python3
"""Regenerate the RDNA3 kernel code object header from the tracked kernel source.

The kernel code object is a tracked artifact: the runtime loads it, so it has to
be committed rather than built on demand. This compiles the tracked kernel source
into that code object and writes the header the repository embeds, so the header
and the source cannot drift apart.

Run through the clean Nix entry, where clang is available:

    nix develop . --ignore-environment --keep HOME --keep USER --command \
      python3 -B plugins/backend/amd/direct/rdna3/tools/generate_kernel_blob.py
"""

from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[6]
KERNEL_SOURCE = (
    REPO_ROOT / "plugins/backend/amd/direct/rdna3/src/amdgpu_rdna3_kfd_direct_kernels.cl"
)
BLOB_HEADER = (
    REPO_ROOT
    / "plugins/backend/amd/direct/rdna3/include/metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
)

# A bare `-c` object carries no kernel descriptors and the runtime rejects it as
# an invalid code object, so the code object is linked with -shared.
COMPILE_FLAGS = [
    "-x", "cl",
    "-cl-std=CL2.0",
    "-target", "amdgcn-amd-amdhsa",
    "-mcpu=gfx1103",
    "-O3",
    "-Xclang", "-finclude-default-header",
    "-shared",
]


def find_clang(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    # The unwrapped toolchain compiler is preferred: the wrapper on PATH adds
    # hardening flags the device target rejects.
    for candidate in sorted(pathlib.Path("/nix/store").glob("*/bin/clang-2*")):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("clang")


def read_existing_size(header: pathlib.Path) -> int | None:
    if not header.exists():
        return None
    for line in header.read_text().splitlines():
        if "kernels_hsaco_size" in line and "=" in line:
            return int(line.rsplit("=", 1)[1].strip().rstrip(";"))
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clang", default=None, help="compiler to use for the kernel source")
    parser.add_argument("--check", action="store_true",
                        help="report whether the committed code object matches the source, without writing")
    args = parser.parse_args()

    clang = find_clang(args.clang)
    if clang is None:
        print("no clang found; run this through the clean Nix entry", file=sys.stderr)
        return 1
    if not KERNEL_SOURCE.exists():
        print(f"missing kernel source: {KERNEL_SOURCE}", file=sys.stderr)
        return 1

    object_path = REPO_ROOT / "tmp/build/kernels-rdna3.hsaco"
    object_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for name in ("NIX_CFLAGS_COMPILE", "NIX_LDFLAGS", "NIX_CC_WRAPPER_FLAGS_SET"):
        env.pop(name, None)
    result = subprocess.run([clang, *COMPILE_FLAGS, str(KERNEL_SOURCE), "-o", str(object_path)],
                            capture_output=True, text=True, env=env)
    if result.returncode != 0 or not object_path.exists():
        print("the kernel source did not compile:", file=sys.stderr)
        print(result.stderr[-4000:], file=sys.stderr)
        return 1

    payload = object_path.read_bytes()
    if args.check:
        committed = read_existing_size(BLOB_HEADER)
        if committed == len(payload):
            print(f"the committed code object matches the source ({committed} bytes)")
            return 0
        print(f"the committed code object is stale: {committed} bytes against {len(payload)}")
        return 1

    body = ",\n  ".join(
        ", ".join(f"0x{byte:02x}" for byte in payload[start:start + 16])
        for start in range(0, len(payload), 16)
    )
    BLOB_HEADER.write_text(
        "// Auto-generated native RDNA3 (gfx1103) HSA Code Object blob for MetaFlux Core\n"
        "#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_KERNELS_BLOB_HPP\n"
        "#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_KERNELS_BLOB_HPP\n"
        "\n"
        "#include <cstddef>\n"
        "\n"
        f"inline constexpr std::size_t g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size = {len(payload)};\n"
        f"inline constexpr unsigned char g_amdgpu_rdna3_kfd_direct_kernels_hsaco[{len(payload)}] = {{\n"
        f"  {body}\n"
        "};\n"
        "\n"
        "#endif\n"
    )
    print(f"wrote {BLOB_HEADER.relative_to(REPO_ROOT)} from {KERNEL_SOURCE.relative_to(REPO_ROOT)} "
          f"({len(payload)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
