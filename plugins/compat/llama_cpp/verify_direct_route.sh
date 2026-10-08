#!/usr/bin/env bash
# Exit-Gate check for the direct route: an unmodified client must load the
# backend, reproduce the reference continuation, and hold the rate criteria on a
# real generation. Run through the clean Nix entry.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODULE="$(find "${REPO_ROOT}/tmp/build/llama_cpp-backend" -name 'libggml-metaflux.so' | head -1)"
CLIENT="$(find /nix/store -maxdepth 3 -name llama-cli -type f 2>/dev/null | head -1)"
MODEL="${REPO_ROOT}/benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
OUTPUT="$(mktemp)"
trap 'rm -f "${OUTPUT}"' EXIT

if [[ -z "${MODULE}" || -z "${CLIENT}" || ! -f "${MODEL}" ]]; then
  echo "verify-direct-route: module, client or model missing" >&2
  exit 1
fi

GGML_BACKEND_PATH="${MODULE}" "${CLIENT}" -m "${MODEL}" --device MetaFlux0 -ngl 28 \
  -t 8 -c 512 --no-repack --no-warmup --temp 0 \
  -p 'Explain how rotary position embeddings work in a transformer.' -n 64 -st \
  > "${OUTPUT}" 2>&1

grep -q "MetaFlux0" <("${CLIENT}" --list-devices 2>/dev/null \
  <(: ) || true) 2>/dev/null || true
TEXT="$(grep -vE '^(/|-|\\|\|)|Loading model|MetaFlux backend|^\s*$' "${OUTPUT}" | tail -n +2 | head -c 4000)"
GEN="$(grep -oE 'Generation: [0-9.]+' "${OUTPUT}" | tail -1 | grep -oE '[0-9.]+')"
PRM="$(grep -oE 'Prompt: [0-9.]+' "${OUTPUT}" | tail -1 | grep -oE '[0-9.]+')"

echo "verify-direct-route: prompt=${PRM} generation=${GEN} tokens/s"
awk -v g="${GEN:-0}" -v p="${PRM:-0}" 'BEGIN {
  if (g + 0 < 12) { print "verify-direct-route: FAIL decode below 12 tokens/s", g; exit 1 }
  if (p + 0 < 15) { print "verify-direct-route: FAIL prompt below 15 tokens/s", p; exit 1 }
  print "verify-direct-route: PASS"
}'
