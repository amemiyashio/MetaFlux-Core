"""Measure the M8 W4 FFN route with the same M16 policy in both arms."""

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
from rows8 import EXPECTED_TEXT, HEALTH_FLAGS, MODE, SHAPES, SOURCE_PATHS, WORK, read, write

REPORT = "docs/performance/2026-11-18-gpu-ffn-tuning.md"
ARMS = {"control": "m16", "candidate": "1"}
WINDOW_SECONDS = 3


def pairs(count):
    for pair in range(count):
        for arm in (("control", "candidate") if pair % 2 == 0 else ("candidate", "control")):
            yield pair, arm


def op_name(pair, arm, n):
    return f"operator-{pair}-{arm}-{n}"


def model_name(slots, pair, arm):
    return f"c{slots}-{pair}-{arm}"


def check(directory, arm):
    record = read(directory / "execution.json")
    assert record["mode"] == ARMS[arm] and record["returncode"] == 0 and not record["timeout"], directory
    assert not any(record["health"][key] for key in HEALTH_FLAGS), directory


def operator_results(output):
    summary = {}
    for n, k in SHAPES:
        timings = {arm: [] for arm in ARMS}
        for pair, arm in pairs(3):
            directory = output / op_name(pair, arm, n)
            check(directory, arm)
            row = read(directory / "stdout")
            assert (row["m"], row["n"], row["k"]) == (8, n, k)
            assert row["passed"] and row["exact_parity"] and row["cpu_samples"] == 66
            assert 0 <= row["max_normalized_error"] <= 1e-4
            elapsed = row["end"] - row["start"]
            assert elapsed >= WINDOW_SECONDS and row["iterations"] > 0
            timings[arm].append(1000 * elapsed / row["iterations"])
        gains = [a / b for a, b in zip(timings["control"], timings["candidate"])]
        summary[f"{n}x{k}"] = dict(milliseconds=timings, paired_speedup=gains,
                                    passed=min(gains) > 1 and statistics.median(gains) >= 1.03)
    return summary


def logits_hash(output):
    hashes = set()
    for arm in ARMS:
        directory = output / f"logits-{arm}"
        check(directory, arm)
        trace = (directory / "stderr").read_text()
        observed = {tuple(map(int, entry)) for entry in re.findall(r"MF_ROWS8_DISPATCH m=8 n=(\d+) k=(\d+)", trace)}
        assert observed == (set(SHAPES) if arm == "candidate" else set()), observed
        path = directory / "logits.f32"
        assert path.stat().st_size == 8 * 152064 * 4
        hashes.add(sha(path))
    assert len(hashes) == 1, hashes
    return hashes.pop()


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
        "utilization.py": WORK / "adapters/ggml/tests/utilization_benchmark.py",
        "corpus.txt": WORK / "adapters/ggml/tests/serving_corpus.txt",
        "fixed-tokens.txt": root / "tmp/bench/20261109-hardware-utilization/fixed-tokens.txt",
    }
    for name, source in artifacts.items():
        shutil.copy2(source, output / name)
    inputs = [client / "llama-server", *sorted(client.glob("*.so*")), *sorted(model.parent.glob("*.gguf"))]
    write(output / "identities.json", {
        "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORK, text=True).strip(),
        "source": {name: sha(WORK / name) for name in (*SOURCE_PATHS, "benchmark/gpu_weight_cache/m8.py")},
        "frozen": {name: sha(output / name) for name in artifacts},
        "inputs": {str(path): sha(path) for path in inputs},
    })
    common = dict(os.environ, MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0", MF_ATTN_AUDIT="0",
                  METAFLUX_CLIENT_DIR=str(client),
                  LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("MF_REPO_ROUTE_TRACE", "MF_REPO_MEMORY_TIMING", "MF_BACKEND_TRACE_OPS",
                "MF_REPO_AUDIT_SERIAL", "GGML_BACKEND_PATH", "LD_PRELOAD"):
        common.pop(key, None)

    def invoke(name, argv, arm, gpu="1", **overrides):
        directory = output / name
        directory.mkdir()
        env = common | {MODE: ARMS[arm], "MF_METAFLUX_GPU_COMPUTE": gpu} | overrides
        argv = list(map(str, argv))
        print(f"Starting {name}", flush=True)
        with (directory / "stdout").open("x") as stdout, (directory / "stderr").open("x") as stderr:
            code, timed, health = execute(argv, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
        write(directory / "execution.json", dict(argv=argv, mode=ARMS[arm], gpu=gpu,
            environment={k: v for k, v in env.items() if k.startswith("MF_")},
            returncode=code, timeout=timed, health=health))
        check(directory, arm)
        print(f"Passed {name}", flush=True)

    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, arm in pairs(3):
            for n, k in SHAPES:
                invoke(op_name(pair, arm, n),
                       [output / "probe", output / "module.so", "fine", 8, n, k, 1, WINDOW_SECONDS],
                       arm, gpu="0")
        operators = operator_results(output)
        print(json.dumps(operators), flush=True)
        if not all(shape["passed"] for shape in operators.values()):
            return
        for arm in ARMS:
            name = f"logits-{arm}"
            folder = output / name
            invoke(name, [output / "residency", model, output / "corpus.txt", output / "fixed-tokens.txt",
                          folder / "quality.json", "metaflux"], arm,
                   GGML_BACKEND_PATH=str(output / "module.so"), MF_BACKEND_TRACE_OPS="1", MF_REPO_ROUTE_TRACE="1",
                   MF_REPO_AUDIT_SEQUENCES="8", MF_REPO_QUALITY_BLOCKS="1",
                   MF_REPO_FINAL_LOGITS=str(folder / "logits.f32"))
        logits_hash(output)
        for slots, count in ((8, 3), (1, 1)):
            for pair, arm in pairs(count):
                name = model_name(slots, pair, arm)
                invoke(name, [
                    sys.executable, "-B", output / "utilization.py", "--output", output / name / "requests",
                    "--client-dir", client, "--module", output / "module.so", "--model", model,
                    "--corpus", output / "corpus.txt", "--threads", 1, "--poll", 0, "--slots", slots,
                    "--repetitions", 1, "--workload", "short" if slots == 1 else "concurrent", "--gpu-compute",
                ], arm)


def model_results(output):
    model = {}
    for slots, count in ((8, 3), (1, 1)):
        scored = {arm: [] for arm in ARMS}
        for pair, arm in pairs(count):
            directory = output / model_name(slots, pair, arm)
            check(directory, arm)
            folder = directory / "requests"
            resident = read(folder / "resident-result.json")
            groups = [group for group in resident["groups"] if not group["warmup"]]
            assert resident["status"] == "passed" and len(groups) == 1
            group = groups[0]
            assert group["status"] == "passed" and len(group["requests"]) == slots
            for request in group["requests"]:
                assert request["status"] == "passed" and request["timings"]["predicted_n"] == 128
                assert not request["terminal"].get("truncated")
                assert hashlib.sha256(request["content"].encode()).hexdigest() == EXPECTED_TEXT
            start, end = group["started"], group["ended"]
            rows = [json.loads(line) for line in (folder / "resident-telemetry.jsonl").read_text().splitlines()]
            energy = integrate(rows, "power1_average", start, end, 1e-6)
            assert 0 < energy["minimum"] <= energy["maximum"] < 200
            scored[arm].append(dict(tps=slots * 128 / (end - start),
                decode_tps=statistics.median(r["timings"]["predicted_per_second"] for r in group["requests"]),
                joules_per_token=energy["integral"] / (slots * 128)))
        ratios = {key: [b[key] / a[key] for a, b in zip(scored["control"], scored["candidate"])]
                  for key in ("tps", "decode_tps", "joules_per_token")}
        model[str(slots)] = dict(runs=scored, paired=ratios)
    return model


def analyze(root, output):
    manifest = read(output / "identities.json")
    for key, source in (("source", WORK), ("frozen", output), ("inputs", root)):
        for name, digest in manifest[key].items():
            assert sha(source / name) == digest, name
    operators = operator_results(output)
    qualified = all(shape["passed"] for shape in operators.values())
    archive = root / "tmp/bench/20261118-gpu-tile16"
    rejection = read(archive / "v2/results.json")
    assert rejection["selected_mode"] is None and rejection["model"] is None
    for name, digest in rejection["raw"].items():
        assert sha(archive / "v2" / name) == digest, name
    failure = archive / "v1/op-0-r16-18944/execution.json"
    assert read(failure)["returncode"] == 1
    archive_source = root / ".agent/agent_tmp/gpu-tile16"
    assert sha(archive_source / "tile16-v2.py") == read(archive / "v2/identities.json")["source"]["benchmark/gpu_weight_cache/tile16.py"]
    return dict(operator=operators, model=model_results(output) if qualified else None,
                logits_sha256=logits_hash(output) if qualified else None, rejected_m16=rejection["operator"],
                rejected_m16_sha256=sha(archive / "v2/results.json"), initial_failure_sha256=sha(failure),
                rejected_source_patch_sha256=sha(archive_source / "candidate-v2.patch"),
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
    output = (args.output or root / "tmp/bench/20261118-gpu-m8/v1").resolve()
    if args.run:
        run(root, output, args.run.resolve())
    result = analyze(root, output)
    path = output / "results.json"
    summary = {key: result[key] for key in ("operator", "model", "rejected_m16", "logits_sha256")}
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        evidence = dict(repo_status="passed", repo_passed=True, repo_regression=False, measurement_only=True,
                        result_sha256=sha(path), ffn_tuning=summary)
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(path, result)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
