#!/usr/bin/env bash
# Build the MetaFlux diagnostic interposition harness for stock llama.cpp.
#
# The harness is compiled against the tracked KFD driver bridge and the tracked
# native RDNA3 kernel code object, so it exercises exactly the kernels the
# product route uses. Run it through the repository Nix entry:
#   nix develop . --ignore-environment --keep HOME --keep USER --command \
#     bash -c "benchmark/llama.cpp/build_accel.sh"
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

BRIDGE_DIR="$REPO_ROOT/plugins/compat/cuda/abi/driver/src"
BLOB_HPP="$REPO_ROOT/plugins/backend/amd/direct/rdna3/include/metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
BUILD_DIR="$REPO_ROOT/tmp/bench/llama-harness"
OUTPUT="$SCRIPT_DIR/libmetaflux_accel.so"

if [ ! -f "$BRIDGE_DIR/kfd_driver_bridge.c" ]; then
  echo "ERROR: tracked KFD bridge source not found at $BRIDGE_DIR" >&2
  exit 1
fi
if [ ! -f "$BLOB_HPP" ]; then
  echo "ERROR: tracked kernel code object not found at $BLOB_HPP" >&2
  exit 1
fi

HSA_INCLUDE="${ROCM_PATH:+$ROCM_PATH/include}"
if [ -z "$HSA_INCLUDE" ] || [ ! -f "$HSA_INCLUDE/hsa/hsa.h" ]; then
  HSA_INCLUDE="$(dirname "$(find /nix/store -maxdepth 4 -path '*/include/hsa/hsa.h' 2>/dev/null | head -n 1)")"
  HSA_INCLUDE="$(dirname "$HSA_INCLUDE")"
fi
if [ -z "$HSA_INCLUDE" ] || [ ! -f "$HSA_INCLUDE/hsa/hsa.h" ]; then
  echo "ERROR: HSA headers not found; enter the repository Nix environment" >&2
  exit 1
fi

HSA_LIB_DIR="$(dirname "$(find /nix/store -maxdepth 4 -name 'libhsa-runtime64.so.1' 2>/dev/null | head -n 1)")"
if [ -z "$HSA_LIB_DIR" ] || [ ! -e "$HSA_LIB_DIR/libhsa-runtime64.so.1" ]; then
  echo "ERROR: libhsa-runtime64.so.1 not found; the harness cannot reach /dev/kfd" >&2
  exit 1
fi

mkdir -p "$BUILD_DIR"

echo "=== Extracting tracked kernel code object ==="
python3 - "$BLOB_HPP" "$BUILD_DIR/kfd-kernels-blob.h" <<'PY'
import re
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
text = source.read_text(encoding="utf-8", errors="replace")
match = re.search(r"g_amdgpu_rdna3_kfd_direct_kernels_hsaco\[(\d+)\]\s*=\s*\{(.*?)\};", text, re.DOTALL)
if match is None:
    raise SystemExit("code object array not found in tracked blob header")
size = int(match.group(1))
values = re.findall(r"0x([0-9a-fA-F]{2})", match.group(2))
if len(values) != size:
    raise SystemExit(f"code object size mismatch: {len(values)} bytes vs declared {size}")
body = ",".join(f"0x{value}" for value in values)
target.write_text(
    "#ifndef METAFLUX_CUDA_KFD_KERNELS_BLOB_H\n"
    "#define METAFLUX_CUDA_KFD_KERNELS_BLOB_H\n"
    "#include <stddef.h>\n"
    f"static const size_t g_kfd_kernels_hsaco_size = {size};\n"
    f"static const unsigned char g_kfd_kernels_hsaco[{size}] = {{{body}}};\n"
    "#endif\n",
    encoding="utf-8",
)
print(f"    {size} bytes -> {target}")
PY

KERNEL_SOURCE="$REPO_ROOT/plugins/backend/amd/direct/rdna3/src/amdgpu_rdna3_kfd_direct_kernels.cl"
NIBBLE_BLOB="$BUILD_DIR/kernels_nibble.hsaco"
CLANG_RAW="$(find /nix/store -maxdepth 4 -name 'clang-22' -type f 2>/dev/null | head -n 1)"
if [ -n "$CLANG_RAW" ] && [ -f "$KERNEL_SOURCE" ]; then
  echo "=== Compiling the kernel library (nibble decode kernel) ==="
  # -shared is required: a bare -c object carries no kernel descriptors and the
  # runtime rejects it as an invalid code object.
  "$CLANG_RAW" -x cl -cl-std=CL2.0 -target amdgcn-amd-amdhsa -mcpu=gfx1103 -O3 \
    -Xclang -finclude-default-header -shared "$KERNEL_SOURCE" -o "$NIBBLE_BLOB" 2>/dev/null
  if [ -f "$NIBBLE_BLOB" ]; then
    echo "    $NIBBLE_BLOB"
  fi
fi

echo "=== Building MetaFlux 780M full-GPU harness ==="
echo "    HSA headers : $HSA_INCLUDE"
echo "    HSA runtime : $HSA_LIB_DIR"
clang -O2 -g -shared -fPIC -std=gnu11 \
  -I"$BUILD_DIR" -I"$BRIDGE_DIR" -I"$HSA_INCLUDE" \
  -Wl,-rpath,"$HSA_LIB_DIR" \
  -o "$OUTPUT" \
  "$SCRIPT_DIR/metaflux_accel.c" \
  "$BRIDGE_DIR/kfd_driver_bridge.c" \
  -ldl -lpthread -lm

echo "Successfully built: $OUTPUT"
ls -lh "$OUTPUT"
