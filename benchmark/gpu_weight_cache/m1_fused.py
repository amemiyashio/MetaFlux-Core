"""Screen fused-cast W4 FFN shapes and qualify a single-stream Qwen route."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from analyze import integrate, sha
from m8 import pairs
from rows8 import EXPECTED_TEXT, HEALTH_FLAGS, SHAPES, SOURCE_PATHS, WORK, read, write

MODE = "MF_METAFLUX_W4_M1_FUSED_CAST"
REPORT = "docs/performance/2026-11-18-gpu-m1-fused.md"
LABELS = dict(zip(SHAPES, ("gate-up", "down")))
KERNEL = "gemv_w4a16_x4_lds_cast"
RUN_SECONDS = 3


def check(folder, mode):
    status = read(folder / "execution.json")
    assert status["mode"] == mode and status["returncode"] == 0 and not status["timeout"], folder
    assert not any(status["health"][name] for name in HEALTH_FLAGS), folder


def operator_name(pair, arm, n):
    return f"op-{pair}-{arm}-{n}"


def screen(output):
    results = {}
    for n, k in SHAPES:
        elapsed = {"control": [], "candidate": []}
        errors = []
        for pair, arm in pairs(3):
            folder = output / operator_name(pair, arm, n)
            check(folder, "1" if arm == "candidate" else "0")
            row = read(folder / "stdout")
            assert (row["m"], row["n"], row["k"]) == (1, n, k)
            assert row["passed"] and row["exact_parity"] and row["cpu_samples"] == 66
            error = row["max_normalized_error"]
            assert 0 <= error <= 1e-4
            seconds = row["end"] - row["start"]
            assert seconds >= RUN_SECONDS and row["iterations"] > 0
            elapsed[arm].append(1000 * seconds / row["iterations"])
            errors.append(error)
        ratios = [a / b for a, b in zip(elapsed["control"], elapsed["candidate"])]
        results[LABELS[n, k]] = dict(milliseconds=elapsed, paired_speedup=ratios, max_error=max(errors),
                                    qualified=min(ratios) > 1 and statistics.median(ratios) >= 1.02)
    selected = [name for name, result in results.items() if result["qualified"]]
    return results, "1" if len(selected) == 2 else selected[0] if selected else None


def logits_hash(output, mode):
    hashes = []
    for arm in ("control", "candidate"):
        folder = output / f"logits-{arm}"
        check(folder, mode if arm == "candidate" else "0")
        events = re.findall(r"MF_M1_FUSED_CAST n=(\d+) k=(\d+)", (folder / "stderr").read_text())
        shapes = {tuple(map(int, event)) for event in events}
        expected = {shape for shape, name in LABELS.items() if mode in ("1", name)} if arm == "candidate" else set()
        assert shapes == expected, (arm, shapes, expected)
        path = folder / "logits.f32"
        assert path.stat().st_size == 8 * 152064 * 4
        hashes.append(sha(path))
    assert hashes[0] == hashes[1], hashes
    return hashes[0]


def run(root, output, probe):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    client = root / "tmp/bench/20261109-system-baseline/inputs/client"
    model = root / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    build = WORK / "tmp/build/release/adapters/ggml"
    artifacts = {
        "module.so": build / "libggml-metaflux.so",
        "probe": probe,
        "residency": build / "metaflux_gpu_residency",
        "kernel.hsaco": WORK / "tmp/build/kernels-rdna3.hsaco",
        "utilization.py": WORK / "adapters/ggml/tests/utilization_benchmark.py",
        "corpus.txt": WORK / "adapters/ggml/tests/serving_corpus.txt",
        "fixed-tokens.txt": root / "tmp/bench/20261109-hardware-utilization/fixed-tokens.txt",
    }
    for name in (*SOURCE_PATHS, "benchmark/gpu_weight_cache/m8.py", "benchmark/gpu_weight_cache/m1_fused.py"):
        artifacts["source/" + name] = WORK / name
    for name, origin in artifacts.items():
        to = output / name
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(origin, to)
    assert (output / "kernel.hsaco").read_bytes() in (output / "module.so").read_bytes(), "stale embedded kernel"
    inputs = [client / "llama-server", *sorted(client.glob("*.so*")), *sorted(model.parent.glob("*.gguf"))]
    write(output / "identities.json", {
        "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORK, text=True).strip(),
        "frozen": {name: sha(output / name) for name in artifacts},
        "inputs": {str(path): sha(path) for path in inputs},
    })
    notes = subprocess.check_output(["llvm-readelf", "-n", str(output / "kernel.hsaco")], text=True)
    block = next(note for note in notes.split("  - .args:") if re.search(rf"\.name:\s+{KERNEL}\b", note))
    write(output / "resources.json", {key: int(re.search(rf"\.{key}:\s+(\d+)", block)[1])
        for key in ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size", "group_segment_fixed_size")})
    common = dict(os.environ, MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0", MF_ATTN_AUDIT="0",
                  MF_METAFLUX_W4_ROWS8="1", METAFLUX_CLIENT_DIR=str(client),
                  LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("MF_REPO_ROUTE_TRACE", "MF_REPO_MEMORY_TIMING", "MF_BACKEND_TRACE_OPS",
                "MF_REPO_AUDIT_SERIAL", "GGML_BACKEND_PATH", "LD_PRELOAD"):
        common.pop(key, None)

    def invoke(name, argv, mode, gpu="1", **overrides):
        folder = output / name
        folder.mkdir()
        env = common | {MODE: mode, "MF_METAFLUX_GPU_COMPUTE": gpu} | overrides
        argv = list(map(str, argv))
        print(f"Starting {name}", flush=True)
        with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
            code, timed, health = execute(argv, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
        write(folder / "execution.json", dict(argv=argv, mode=mode, returncode=code, timeout=timed, health=health,
            environment={key: value for key, value in env.items() if key.startswith("MF_")}))
        check(folder, mode)
        print(f"Passed {name}", flush=True)

    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, arm in pairs(3):
            for n, k in SHAPES:
                invoke(operator_name(pair, arm, n),
                       [output / "probe", output / "module.so", "fine", 1, n, k, 1, RUN_SECONDS],
                       "1" if arm == "candidate" else "0", gpu="0")
        results, mode = screen(output)
        print(json.dumps(dict(operators=results, qualified_mode=mode)), flush=True)
        if not mode:
            return
        for arm in ("control", "candidate"):
            name = f"logits-{arm}"
            folder = output / name
            invoke(name, [output / "residency", model, output / "corpus.txt", output / "fixed-tokens.txt",
                          folder / "quality.json", "metaflux"], mode if arm == "candidate" else "0",
                   GGML_BACKEND_PATH=str(output / "module.so"), MF_BACKEND_TRACE_OPS="1", MF_REPO_ROUTE_TRACE="1",
                   MF_REPO_AUDIT_SEQUENCES="8", MF_REPO_QUALITY_BLOCKS="1", MF_REPO_AUDIT_SERIAL="1",
                   MF_REPO_FINAL_LOGITS=str(folder / "logits.f32"))
        logits_hash(output, mode)
        for pair, arm in pairs(3):
            name = f"c1-{pair}-{arm}"
            invoke(name, [
                sys.executable, "-B", output / "utilization.py", "--output", output / name / "requests",
                "--client-dir", client, "--module", output / "module.so", "--model", model,
                "--corpus", output / "corpus.txt", "--threads", 1, "--poll", 0, "--slots", 1,
                "--repetitions", 1, "--workload", "short", "--gpu-compute",
            ], mode if arm == "candidate" else "0")


def model_results(output, mode):
    results = {"control": [], "candidate": []}
    for pair, arm in pairs(3):
        folder = output / f"c1-{pair}-{arm}"
        check(folder, mode if arm == "candidate" else "0")
        requests = folder / "requests"
        data = read(requests / "resident-result.json")
        groups = [group for group in data["groups"] if not group["warmup"]]
        assert data["status"] == "passed" and len(groups) == 1
        group = groups[0]
        assert group["status"] == "passed" and len(group["requests"]) == 1
        req = group["requests"][0]
        assert req["status"] == "passed" and req["timings"]["predicted_n"] == 128
        assert not req["terminal"].get("truncated")
        assert hashlib.sha256(req["content"].encode()).hexdigest() == EXPECTED_TEXT
        start, end = group["started"], group["ended"]
        telemetry = [json.loads(line) for line in (requests / "resident-telemetry.jsonl").read_text().splitlines()]
        energy = integrate(telemetry, "power1_average", start, end, 1e-6)
        assert 0 < energy["minimum"] <= energy["maximum"] < 200
        results[arm].append(dict(tps=128 / (end - start), decode=req["timings"]["predicted_per_second"],
                                 joules_per_token=energy["integral"] / 128))
    paired = {metric: [b[metric] / a[metric] for a, b in zip(results["control"], results["candidate"])]
              for metric in ("tps", "decode", "joules_per_token")}
    accepted = (min(paired["decode"]) > 1 and statistics.median(paired["decode"]) >= 1.02
                and statistics.median(paired["joules_per_token"]) <= 1.01)
    return dict(results=results, paired=paired, accepted=accepted)


def analyze(output):
    identity = read(output / "identities.json")
    for name, digest in identity["frozen"].items():
        assert sha(output / name) == digest, name
    for name, digest in identity["inputs"].items():
        assert sha(Path(name)) == digest, name
    assert (output / "kernel.hsaco").read_bytes() in (output / "module.so").read_bytes()
    operators, mode = screen(output)
    model = model_results(output, mode) if mode else None
    logits = logits_hash(output, mode) if mode else None
    return dict(operators=operators, qualified_mode=mode, model=model, logits_sha256=logits,
                resources=read(output / "resources.json"),
                raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                     if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", type=Path, metavar="PROBE")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / "tmp/bench/20261118-gpu-m1-fused/v1").resolve()
    if args.run:
        run(root, output, args.run.resolve())
    result = analyze(output)
    path = output / "results.json"
    summary = {key: result[key] for key in ("operators", "qualified_mode", "model", "logits_sha256", "resources")}
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        if result["model"] and result["model"]["accepted"]:
            for name in SOURCE_PATHS:
                assert sha(WORK / name) == sha(output / "source" / name), name
        else:
            assert MODE not in (WORK / "compute/targets/amd/rdna3/dispatch/src/matmul.c").read_text()
        evidence = dict(repo_status="passed", repo_passed=True, repo_regression=False, measurement_only=True,
                        result_sha256=sha(path), m1_fused=summary)
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(path, result)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
