#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DEFAULT_MODEL="$REPO_ROOT/benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
if [[ "${1:-}" == -* ]] || [ -z "${1:-}" ]; then
    MODEL_FILE="$DEFAULT_MODEL"
else
    MODEL_FILE="$1"
    shift || true
fi

LLAMA_CLI="/nix/store/5m3hrzv6gsh3wijbrm0145s1rp8c38rh-llama-cpp-0.4.1/bin/llama-cli"
if [ ! -f "$LLAMA_CLI" ]; then
    LLAMA_CLI="$(find /nix/store -maxdepth 3 -name llama-cli -type f 2>/dev/null | head -n 1)"
fi

if [ -z "$LLAMA_CLI" ] || [ ! -x "$LLAMA_CLI" ]; then
    echo "ERROR: llama-cli binary not found!"
    exit 1
fi

ACCEL_LIB="$SCRIPT_DIR/libmetaflux_accel.so"
if [ ! -f "$ACCEL_LIB" ]; then
    echo "Acceleration library missing. Compiling..."
    "$SCRIPT_DIR/build_accel.sh"
fi

echo "================================================================================"
echo ">>> MetaFlux Native Hardware Acceleration: llama-cli Test Runner <<<"
echo "  Target Hardware : AMD Radeon 780M APU (gfx1103)"
echo "  Acceleration Lib: $ACCEL_LIB"
echo "  Model           : $MODEL_FILE"
echo "  Execution Binary: $LLAMA_CLI"
echo "================================================================================"

EXTRA_ARGS=("$@")
if [ ${#EXTRA_ARGS[@]} -eq 0 ]; then
    EXTRA_ARGS=(-p "Hello! Introduce yourself briefly." -n 64 --no-warmup -st)
fi

export LD_PRELOAD="$ACCEL_LIB"
export GGML_NO_IQ_PANEL=1
export LLAMA_ARG_REPACK=0
exec "$LLAMA_CLI" \
  -m "$MODEL_FILE" \
  -t 12 \
  -c 4096 \
  --no-repack \
  "${EXTRA_ARGS[@]}"
