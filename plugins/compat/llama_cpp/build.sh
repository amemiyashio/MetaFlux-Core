#!/usr/bin/env bash
# Builds the MetaFlux ggml backend module against the pinned client headers and
# reports the module the installed client can load. The client resolves backends
# from shared objects at runtime, so nothing here is installed beside it: the
# module is loaded from the client's backend path.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BUILD_DIR="${REPO_ROOT}/tmp/build/llama_cpp-backend"
PIN_MANIFEST="${REPO_ROOT}/toolchains/llama-cpp-client-1.json"
SOURCE_DIR="${METAFLUX_LLAMA_CPP_SOURCE:-${BUILD_DIR}/llama.cpp-pinned}"

CLIENT_BIN="$(find /nix/store -maxdepth 3 -name llama-cli -type f 2>/dev/null | head -1)"
if [[ -z "${CLIENT_BIN}" ]]; then
  echo "llama_cpp-backend-build: no installed llama-cli to build the module against" >&2
  exit 1
fi
CLIENT_LIB="$(ls "$(dirname "${CLIENT_BIN}")/../lib"/libggml-base.so 2>/dev/null | head -1)"
if [[ -z "${CLIENT_LIB}" ]]; then
  echo "llama_cpp-backend-build: no libggml-base.so beside ${CLIENT_BIN}" >&2
  exit 1
fi

if [[ ! -f "${SOURCE_DIR}/ggml/src/ggml-backend-impl.h" ]]; then
  python3 "${REPO_ROOT}/plugins/compat/llama_cpp/materialize_client_headers.py" \
    "${PIN_MANIFEST}" "${BUILD_DIR}" "${SOURCE_DIR}"
fi

echo "llama_cpp-backend-build: client ${CLIENT_BIN}"
echo "llama_cpp-backend-build: headers ${SOURCE_DIR}"
cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
  -DMETAFLUX_BUILD_LLAMA_BACKEND=ON \
  -DMETAFLUX_LLAMA_CPP_SOURCE="${SOURCE_DIR}" \
  -DMETAFLUX_LLAMA_CPP_LIBRARY="${CLIENT_LIB}" \
  > "${BUILD_DIR}/configure.log" 2>&1
cmake --build "${BUILD_DIR}" --target metaflux_ggml_backend metaflux_ggml_backend_parity \
  -j "$(nproc)" 2>&1 | tail -4

MODULE="$(find "${BUILD_DIR}" -name 'libggml-metaflux.so' | head -1)"
if [[ -z "${MODULE}" ]]; then
  echo "llama_cpp-backend-build: the module was not produced; see ${BUILD_DIR}/configure.log" >&2
  exit 1
fi
ls -la "${MODULE}"
echo "llama_cpp-backend-build: module ${MODULE}"

# The parity test loads the module the way the client does and compares what the
# device produced against the same arithmetic written out independently.
PARITY="$(find "${BUILD_DIR}" -name 'metaflux_ggml_backend_parity' -type f | head -1)"
"${PARITY}" "${MODULE}"
