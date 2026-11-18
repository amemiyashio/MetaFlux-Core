#!/usr/bin/env bash
# Single-stream Qwen profile for the MetaFlux native W4 backend.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "usage: $0 MODEL.gguf [llama-server options]" >&2
    exit 2
fi
model="$1"
shift
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export METAFLUX_CLIENT_DIR="${METAFLUX_CLIENT_DIR:-$root/tmp/build/llama.cpp-client/bin}"
export GGML_BACKEND_PATH="${GGML_BACKEND_PATH:-$root/tmp/build/release/adapters/ggml/libggml-metaflux.so}"
export LD_LIBRARY_PATH="$METAFLUX_CLIENT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_METAFLUX_GPU_COMPUTE=1 MF_METAFLUX_WEIGHTS=w4 MF_METAFLUX_ASYNC=0
export MF_METAFLUX_W4_ROWS8=1 MF_METAFLUX_W4_M1_FUSED_CAST=1 MF_ATTN_AUDIT=0
export MF_LLAMA_ADAPTIVE_DRAFT=0
if [[ ! -r "$GGML_BACKEND_PATH" || ! -x "$METAFLUX_CLIENT_DIR/llama-server" ]]; then
    echo "Build the ggml adapter and server, or set GGML_BACKEND_PATH and METAFLUX_CLIENT_DIR." >&2
    exit 2
fi

exec "$METAFLUX_CLIENT_DIR/llama-server" -m "$model" --device MetaFlux0 -ngl 99 \
    -t 1 -tb 1 --poll 0 --poll-batch 0 -c 1024 -np 1 -b 512 -ub 128 \
    --no-repack --no-webui --kv-unified --spec-type ngram-simple \
    --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 7 "$@"
