"""Check full decoder logits and W4 dispatch at the qualified projection widths."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from adaptive_draft import client_path
from native_draft import paths


def check_mode(binaries, fixture, client, model, out, rows, mode, hidden, ffn, kv, vocab):
    stem = f"{hidden}-{rows}-{mode}"
    logits = out / f"{stem}.f32"
    log = out / f"{stem}.log"
    env = dict(os.environ, METAFLUX_CLIENT_DIR=str(client),
               GGML_BACKEND_PATH=str(binaries / "libggml-metaflux.so"),
               LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
               MF_METAFLUX_GPU_COMPUTE="1", MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0",
               MF_METAFLUX_W4_ROWS8=mode, MF_METAFLUX_W4_M1_FUSED_CAST="1",
               MF_METAFLUX_ATTN_WAVE8="1", MF_ATTN_AUDIT="0", MF_REPO_ROUTE_TRACE="1",
               MF_REPO_FINAL_LOGITS=str(logits), MF_REPO_AUDIT_SEQUENCES=str(rows),
               MF_REPO_QUALITY_BLOCKS="1")
    env.pop("MF_REPO_AUDIT_SERIAL", None)
    with log.open("w") as stderr:
        subprocess.run([binaries / "metaflux_gpu_residency", model, fixture / "corpus.txt",
                        fixture / "fixed-tokens.txt", out / f"{stem}.json", "metaflux"],
                       env=env, stderr=stderr, check=True)
    launches = {tuple(map(int, match)) for match in re.findall(
        r"MF_ROWS8_DISPATCH m=(\d+) n=(\d+) k=(\d+)", log.read_text())}
    qualified = {(rows, ffn, hidden), (rows, hidden, ffn),
                 (rows, hidden, hidden), (rows, kv, hidden)}
    assert launches == (qualified if mode == "1" else set()), (stem, launches)
    data = logits.read_bytes()
    assert len(data) == rows * vocab * 4, stem
    digest = hashlib.sha256(data).hexdigest()
    return data, digest


def main():
    common = subprocess.check_output(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
    )
    root = Path(common.strip()).parent
    client = client_path(root)
    build = Path("tmp/build/w4-widths-check").resolve()
    subprocess.run([
        "cmake", "--preset", "dev", "-B", build, "-DCMAKE_BUILD_TYPE=Release",
        "-DMETAFLUX_BUILD_LLAMA_BACKEND=ON",
        "-DMETAFLUX_BUILD_AMDGPU_RDNA3_KFD_DIRECT_BACKEND=ON",
        f"-DMETAFLUX_LLAMA_CPP_SOURCE={root}/tmp/build/llama.cpp-source",
        f"-DMETAFLUX_LLAMA_CPP_LIBRARY={client}/libggml-base.so",
    ], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", "6", "--target",
                    "metaflux_adapter_ggml", "metaflux_gpu_residency"], check=True)
    binaries = build / "adapters/ggml"
    fixture = root / "tmp/bench/20261118-gpu-m8/v1"
    _, _, big, _, small = paths(root)
    models = (
        (small, 1536, 8960, 256, 151936, "4750c9a4eae86fe54a5dab0b33181a20b7f78536e6c740bc62aeb0e4961eb3bd"),
        (big, 3584, 18944, 512, 152064, "d6e5279f07fcf912baa864b2a00e9b5132cc0907a462579baf5eca69cb8c5876"),
    )
    out = Path(tempfile.mkdtemp(prefix="logits-", dir=build))
    observations = {}
    with (root / "agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for model, hidden, ffn, kv, vocab, expected in models:
            for rows in (8, 16):
                params = (hidden, ffn, kv, vocab)
                reference, _ = check_mode(binaries, fixture, client, model, out, rows, "0", *params)
                candidate, digest = check_mode(binaries, fixture, client, model, out, rows, "1", *params)
                assert candidate == reference, (model.name, rows)
                if rows == 8:
                    assert digest == expected, (model.name, digest)
                observations[f"{hidden}-{rows}"] = dict(logits=rows * vocab, sha256=digest)
    print(json.dumps({"repo_metadata": {"rows8_widths": observations}}))


if __name__ == "__main__":
    main()
