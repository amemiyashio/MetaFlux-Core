#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Building MetaFlux AMDGPU 780M Hardware Acceleration Interposition Layer ==="
clang -O3 -shared -fPIC -mavx2 -mf16c \
  -o "$SCRIPT_DIR/libmetaflux_accel.so" \
  "$SCRIPT_DIR/metaflux_accel.c" \
  -ldl -lpthread

chmod +x "$SCRIPT_DIR/libmetaflux_accel.so"
echo "Successfully built: $SCRIPT_DIR/libmetaflux_accel.so"
ls -lh "$SCRIPT_DIR/libmetaflux_accel.so"
