"""Check full decoder logits and W4 dispatch at the qualified projection widths."""

import argparse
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


def check_mode(binaries, fixture, client, model, out, rows, mode, hidden, ffn, kv, vocab,
               *, graph_mode="both", tokens=None, final_rows=None, prefill64=False, split_affine=False):
    stem = f"{hidden}-{rows}-{mode}-{graph_mode}"
    active_rows = rows if final_rows is None else final_rows
    if final_rows is not None:
        stem += f"-tail{final_rows}"
    if prefill64:
        stem += "-prefill64"
    logits = out / f"{stem}.f32"
    log = out / f"{stem}.log"
    env = dict(os.environ, METAFLUX_CLIENT_DIR=str(client),
               GGML_BACKEND_PATH=str(binaries / "libggml-metaflux.so"),
               LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
               MF_METAFLUX_GPU_COMPUTE="1", MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0",
               MF_GRAPH_REUSE=graph_mode, MF_METAFLUX_W4_ROWS8=mode, MF_METAFLUX_W4_M1_FUSED_CAST="1",
               MF_METAFLUX_ATTN_WAVE8="1", MF_ATTN_AUDIT="0", MF_REPO_ROUTE_TRACE="1",
               MF_REPO_FINAL_LOGITS=str(logits), MF_REPO_AUDIT_SEQUENCES=str(rows),
               MF_REPO_QUALITY_BLOCKS="1")
    env["MF_REPO_FINAL_ROWS"] = str(active_rows)
    env.pop("MF_REPO_AUDIT_SERIAL", None)
    if prefill64:
        env["MF_REPO_AUDIT_PREFILL64"] = "1"
    else:
        env.pop("MF_REPO_AUDIT_PREFILL64", None)
    with log.open("w") as stderr:
        subprocess.run([binaries / "metaflux_gpu_residency", model, fixture / "corpus.txt",
                        tokens or fixture / "fixed-tokens.txt", out / f"{stem}.json", "metaflux"],
                       env=env, stderr=stderr, check=True)
    trace = log.read_text()
    if split_affine:
        for op, n, k in (("ffn_gate", ffn, hidden), ("ffn_down", hidden, ffn)):
            assert f"MF_ROUTE_AFFINE weight=blk.0.{op}.weight m={active_rows} n={n} k={k}" in trace, stem
    if prefill64:
        for n, k in ((ffn, hidden), (hidden, ffn)):
            assert f"MF_ROUTE_DISPATCH w4=1 m=64 n={n} k={k}" in trace, stem
    if (vocab, hidden) == (152064, 3584):
        assert f"MF_ROUTE_AFFINE weight=output.weight m={active_rows} n={vocab} k={hidden}" in trace, stem
    launches = {tuple(map(int, match)) for match in re.findall(
        r"MF_ROWS8_DISPATCH m=(\d+) n=(\d+) k=(\d+)", trace)}
    qualified = set()
    if ffn is not None and mode == "1" and active_rows >= 5:
        qualified = {(active_rows, ffn, hidden), (active_rows, hidden, ffn),
                     (active_rows, hidden, hidden), (active_rows, kv, hidden)}
    if ffn is not None and 2 <= active_rows <= 4:
        for n, k in ((ffn, hidden), (hidden, ffn)):
            assert f"MF_ROUTE_DISPATCH w4=1 m={active_rows} n={n} k={k}" in trace, stem
    assert launches == qualified, (stem, launches)
    data = logits.read_bytes()
    assert len(data) == active_rows * vocab * 4, stem
    digest = hashlib.sha256(data).hexdigest()
    return data, digest


def check_tail_rows(binaries, fixture, client, model, out, params, full_logits, tokens=None):
    observations = {}
    hidden, _, _, vocab = params
    for active in (5, 6, 7):
        args = (binaries, fixture, client, model, out, 8)
        reference, _ = check_mode(*args, "0", *params, final_rows=active, tokens=tokens)
        candidate, digest = check_mode(*args, "1", *params, final_rows=active, tokens=tokens)
        assert candidate == reference == full_logits[:active * vocab * 4], (model.name, active)
        observations[f"{hidden}-{active}"] = dict(logits=active * vocab, sha256=digest)
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinyllama", type=Path, nargs=2, metavar=("MODEL", "TOKENS"),
                        help="also check the pinned TinyLlama Q4_K_M model and its tokenized corpus")
    parser.add_argument("--tail-rows", action="store_true",
                        help="also compare five, six and seven live W4 rows against four-row dispatch")
    parser.add_argument("--i8-output-tail", action="store_true",
                        help="check the 7B output projection at five to eight rows against frozen logits")
    parser.add_argument("--i8-split-rows", action="store_true",
                        help="check split affine projections and small-row controls on both model sizes")
    parser.add_argument("--w4-small-rows", action="store_true",
                        help="compare two to four active rows with the frozen eight-row decoder output")
    parser.add_argument("--w4-prefill64", action="store_true",
                        help="verify full decoder logits after 64-row W4 prefill on both Qwen sizes")
    options = parser.parse_args()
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
                    "metaflux_adapter_ggml", "metaflux_gpu_residency", "metaflux_compute_dispatch_test"], check=True)
    subprocess.run(["ctest", "--test-dir", build, "--output-on-failure", "--no-tests=error",
                    "-R", r"^metaflux\.compute-routing\.(w4|w8)$"], check=True)
    binaries = build / "adapters/ggml"
    fixture = root / "tmp/bench/20261118-gpu-m8/v1"
    _, _, big, _, small = paths(root)
    models = (
        (small, 1536, 8960, 256, 151936, "4750c9a4eae86fe54a5dab0b33181a20b7f78536e6c740bc62aeb0e4961eb3bd"),
        (big, 3584, 18944, 512, 152064, "d6e5279f07fcf912baa864b2a00e9b5132cc0907a462579baf5eca69cb8c5876"),
    )
    out = Path(tempfile.mkdtemp(prefix="logits-", dir=build))
    expected16 = {
        1536: "afa737d266e17b3b83d2967a60b8d64903e62668cc5360e1541fbd1308a04e28",
        3584: "ba28fd2881d4561e8af9f7788e1e98b28dae4102cae22d039336fd18411bcd3b",
    }
    observations = {}
    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if options.i8_split_rows:
            for model, hidden, ffn, kv, vocab, expected in models:
                args = (binaries, fixture, client, model, out, 8, "1", hidden, ffn, kv, vocab)
                full, digest = check_mode(*args, split_affine=True)
                assert digest == expected, model.name
                observations[f"{hidden}-8"] = digest
                for rows in range(2, 8):
                    data, digest = check_mode(*args, final_rows=rows, split_affine=True)
                    assert data == full[:rows * vocab * 4], (model.name, rows)
                    observations[f"{hidden}-{rows}"] = digest
            print(json.dumps({"repo_metadata": {"i8_split_rows": observations}}))
            return
        if options.w4_prefill64:
            for model, hidden, ffn, kv, vocab, expected in models:
                for width in (64, 128):
                    data, digest = check_mode(binaries, fixture, client, model, out, 8, "1",
                                              hidden, ffn, kv, vocab, prefill64=(width == 64))
                    assert digest == expected, (model.name, width, digest)
                    observations[f"{hidden}-{width}"] = dict(logits=len(data) // 4, sha256=digest)
            print(json.dumps({"repo_metadata": {"w4_prefill64": observations}}))
            return
        if options.w4_small_rows:
            for model, hidden, ffn, kv, vocab, expected in models:
                args = (binaries, fixture, client, model, out, 8, "1", hidden, ffn, kv, vocab)
                full, digest = check_mode(*args)
                assert digest == expected, (model.name, digest)
                for active in (2, 3, 4):
                    data, digest = check_mode(*args, final_rows=active)
                    assert data == full[:active * vocab * 4], (model.name, active)
                    observations[f"{hidden}-{active}"] = dict(logits=active * vocab, sha256=digest)
            print(json.dumps({"repo_metadata": {"w4_small_rows": observations}}))
            return
        if options.i8_output_tail:
            model, hidden, ffn, kv, vocab, expected8 = models[1]
            frozen = {
                5: "6d6816198495c05ce5503528c91bcf1e5da1012ba12521558a9274527a96370b",
                6: "2c0bdd7849bfe5fcab5444d8375c756383ddcd8fb667e0014eadba02a7041e62",
                7: "25f07687da080e56f196ff3309e213a6a7576f7d41313642685e0c25de2e5707",
                8: expected8,
            }
            for active, expected in frozen.items():
                data, digest = check_mode(binaries, fixture, client, model, out, 8, "1",
                                          hidden, ffn, kv, vocab, final_rows=active)
                assert digest == expected, (model.name, active, digest)
                observations[active] = dict(logits=len(data) // 4, sha256=digest)
            print(json.dumps({"repo_metadata": {"i8_output_tail": observations}}))
            return
        for model, hidden, ffn, kv, vocab, expected in models:
            for rows in (8, 16):
                params = (hidden, ffn, kv, vocab)
                reference, _ = check_mode(binaries, fixture, client, model, out, rows, "0", *params)
                candidate, digest = check_mode(binaries, fixture, client, model, out, rows, "1", *params)
                assert candidate == reference, (model.name, rows)
                assert digest == (expected if rows == 8 else expected16[hidden]), (model.name, rows, digest)
                observations[f"{hidden}-{rows}"] = dict(logits=rows * vocab, sha256=digest)
                if options.tail_rows and rows == 8:
                    observations.update(check_tail_rows(binaries, fixture, client, model, out,
                                                        params, reference))
        if options.tinyllama:
            model, tokens = options.tinyllama
            with model.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == (
                    "9fecc3b3cd76bba89d504f29b616eedf7da85b96540e490ca5824d3f7d2776a0")
            for rows, expected in (
                (8, "52dc5824b077f6d8ed4d3ef293d3a9fd0e6c95db2d3b4ca59cbe368030ef3ebf"),
                (16, "56c3f18ac4e9cb7c96330a89200b270d65188214b39223e43458aa3fd4336133"),
            ):
                for graph_mode in ("off", "both"):
                    full_logits, digest = check_mode(binaries, fixture, client, model, out, rows, "1",
                                           2048, None, None, 32000, graph_mode=graph_mode, tokens=tokens)
                    assert digest == expected, (rows, graph_mode, digest)
                if options.tail_rows and rows == 8:
                    observations.update(check_tail_rows(binaries, fixture, client, model, out,
                                                        (2048, 5632, 256, 32000), full_logits, tokens))
                observations[f"tinyllama-{rows}"] = dict(logits=rows * 32000, sha256=digest)
    print(json.dumps({"repo_metadata": {"rows8_widths": observations}}))


if __name__ == "__main__":
    main()
