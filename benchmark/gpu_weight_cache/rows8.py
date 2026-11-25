"""Compare W4 FFN row groups on the same gfx1103 module and Qwen fixture."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from analyze import integrate, sha

WORK = Path(__file__).resolve().parents[2]
SHAPES = ((18944, 3584), (3584, 18944))
MODE = "MF_METAFLUX_W4_ROWS8"
EXPECTED_TEXT = "1ce912421f0386b2daa13ee6131a18fba0d22c54fc7842ab567483b7e5419777"
REPORT = "docs/performance/2026-11-18-gpu-rows8.md"
SOURCE_PATHS = (
    "benchmark/gpu_weight_cache/rows8.py",
    "benchmark/gpu_weight_cache/probe.c",
    "benchmark/gpu_weight_cache/analyze.py",
    "adapters/ggml/tests/gpu_acceptance.py",
    "adapters/ggml/tests/gpu_residency.cpp",
    "compute/targets/amd/rdna3/dispatch/src/matmul.c",
    "compute/targets/amd/rdna3/kernels/native.cl",
    "compute/targets/amd/rdna3/include/metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp",
)
HEALTH_FLAGS = (
    "repo_reset_flags_before", "repo_reset_flags_after", "repo_remaining_pids",
    "repo_kfd_remaining_pids", "repo_unexpected_children",
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def cases():
    for pair in range(3):
        for width in ((4, 8) if pair % 2 == 0 else (8, 4)):
            for n, k in SHAPES:
                yield (f"op-{pair}-r{width}-{n}", width, (n, k))
    for width in (4, 8):
        yield (f"logits-r{width}", width, None)
    for slots in (1, 16):
        for pair in range(3):
            for width in ((4, 8) if pair % 2 == 0 else (8, 4)):
                yield (f"c{slots}-{pair}-r{width}", width, slots)


def run(root, output, probe):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    client = root / "tmp/bench/20261109-system-baseline/inputs/client"
    model = root / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    build = WORK / "tmp/build/release/adapters/ggml"
    copies = {
        "module.so": build / "libggml-metaflux.so",
        "probe": probe,
        "residency": build / "metaflux_gpu_residency",
        "kernel.hsaco": WORK / "tmp/build/kernels-rdna3.hsaco",
        "utilization.py": WORK / "adapters/ggml/tests/utilization_benchmark.py",
        "corpus.txt": WORK / "adapters/ggml/tests/serving_corpus.txt",
        "fixed-tokens.txt": root / "tmp/bench/20261109-hardware-utilization/fixed-tokens.txt",
    }
    for name, origin in copies.items():
        shutil.copy2(origin, output / name)
    inputs = [client / "llama-server", *sorted(client.glob("*.so*")), *sorted(model.parent.glob("*.gguf"))]
    write(output / "identities.json", {
        "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORK, text=True).strip(),
        "source": {name: sha(WORK / name) for name in SOURCE_PATHS},
        "frozen": {name: sha(output / name) for name in copies},
        "inputs": {str(path): sha(path) for path in inputs},
    })
    notes = subprocess.check_output(["llvm-readelf", "-n", str(output / "kernel.hsaco")], text=True)
    resources = {}
    for block in notes.split("  - .args:"):
        match = re.search(r"\.name:\s+gemv_w4a16_rows([48])\b", block)
        if match:
            resources[match[1]] = {
                key: int(re.search(rf"\.{key}:\s+(\d+)", block)[1])
                for key in ("vgpr_count", "vgpr_spill_count", "private_segment_fixed_size")
            }
    assert resources.keys() == {"4", "8"}
    write(output / "resources.json", resources)
    common = dict(os.environ, MF_METAFLUX_GPU_COMPUTE="1", MF_METAFLUX_WEIGHTS="w4",
                  MF_METAFLUX_ASYNC="0", MF_ATTN_AUDIT="0", METAFLUX_CLIENT_DIR=str(client),
                  LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    for key in ("MF_REPO_ROUTE_TRACE", "MF_REPO_MEMORY_TIMING", "MF_BACKEND_TRACE_OPS",
                "MF_REPO_AUDIT_SERIAL", "GGML_BACKEND_PATH", "LD_PRELOAD"):
        common.pop(key, None)

    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, width, subject in cases():
            directory = output / name
            directory.mkdir()
            env = common | {MODE: "1" if width == 8 else "0"}
            if isinstance(subject, tuple):
                n, k = subject
                env["MF_METAFLUX_GPU_COMPUTE"] = "0"
                argv = [output / "probe", output / "module.so", "fine", 16, n, k, 1, 3]
            elif subject is None:
                env.update(GGML_BACKEND_PATH=str(output / "module.so"), MF_BACKEND_TRACE_OPS="1",
                           MF_REPO_ROUTE_TRACE="1", MF_REPO_AUDIT_SEQUENCES="16", MF_REPO_QUALITY_BLOCKS="1",
                           MF_REPO_FINAL_LOGITS=str(directory / "logits.f32"))
                argv = [output / "residency", model, output / "corpus.txt", output / "fixed-tokens.txt",
                        directory / "quality.json", "metaflux"]
            else:
                argv = [sys.executable, "-B", output / "utilization.py", "--output", directory / "requests",
                        "--client-dir", client, "--module", output / "module.so", "--model", model,
                        "--corpus", output / "corpus.txt", "--threads", 1, "--poll", 0, "--slots", subject,
                        "--repetitions", 1, "--workload", "short" if subject == 1 else "concurrent", "--gpu-compute"]
            argv = list(map(str, argv))
            print(f"Starting {name}", flush=True)
            with (directory / "stdout").open("x") as stdout, (directory / "stderr").open("x") as stderr:
                code, timed, health = execute(argv, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
            write(directory / "execution.json", {
                "argv": argv, "environment": {k: v for k, v in env.items() if k.startswith("MF_")},
                "returncode": code, "timeout": timed, "health": health,
            })
            assert code == 0 and not timed and not any(health[k] for k in HEALTH_FLAGS), name
            if name == "logits-r8":
                assert sha(directory / "logits.f32") == sha(output / "logits-r4/logits.f32")
            print(f"Passed {name}", flush=True)


def analyze(output):
    identity = read(output / "identities.json")
    for name, digest in identity["source"].items():
        assert sha(WORK / name) == digest, name
    for name, digest in identity["frozen"].items():
        assert sha(output / name) == digest, name
    for name, digest in identity["inputs"].items():
        assert sha(Path(name)) == digest, name
    operators = {}
    model = {}
    for name, width, subject in cases():
        directory = output / name
        record = read(directory / "execution.json")
        assert record["returncode"] == 0 and not record["timeout"], name
        assert not any(record["health"][key] for key in HEALTH_FLAGS), name
        assert record["environment"][MODE] == ("1" if width == 8 else "0"), name
        if isinstance(subject, tuple):
            n, k = subject
            event = read(directory / "stdout")
            assert (event["m"], event["n"], event["k"]) == (16, n, k)
            assert event["passed"] and event["exact_parity"] and event["cpu_samples"] == 66
            assert 0 <= event["max_normalized_error"] <= 1e-4
            elapsed = event["end"] - event["start"]
            assert elapsed >= 3 and event["iterations"] > 0
            operators[name] = dict(milliseconds=elapsed * 1000 / event["iterations"],
                                   error=event["max_normalized_error"])
        elif subject is None:
            launches = re.findall(r"MF_ROWS8_DISPATCH m=(\d+) n=(\d+) k=(\d+)",
                                  (directory / "stderr").read_text())
            if width == 4:
                assert not launches
            else:
                assert {tuple(map(int, entry)) for entry in launches} == {(16, n, k) for n, k in SHAPES}
            assert (directory / "logits.f32").stat().st_size == 16 * 152064 * 4
        else:
            requests = directory / "requests"
            data = read(requests / "resident-result.json")
            assert data["status"] == "passed"
            groups = [group for group in data["groups"] if not group["warmup"]]
            assert len(groups) == 1 and len(groups[0]["requests"]) == subject
            group = groups[0]
            assert group["status"] == "passed"
            for request in group["requests"]:
                assert request["status"] == "passed" and request["timings"]["predicted_n"] == 128
                assert not request["terminal"].get("truncated")
                assert hashlib.sha256(request["content"].encode()).hexdigest() == EXPECTED_TEXT
            start, end = group["started"], group["ended"]
            telemetry = [json.loads(line) for line in (requests / "resident-telemetry.jsonl").read_text().splitlines()]
            energy = integrate(telemetry, "power1_average", start, end, 1e-6)
            assert 0 < energy["minimum"] <= energy["maximum"] < 200
            model[name] = dict(tps=subject * 128 / (end - start),
                               decode_tps=statistics.median(r["timings"]["predicted_per_second"] for r in group["requests"]),
                               joules_per_token=energy["integral"] / (subject * 128))
    logits = sha(output / "logits-r4/logits.f32")
    assert logits == sha(output / "logits-r8/logits.f32")
    comparison = {}
    for slots in (1, 16):
        candidate = [model[f"c{slots}-{pair}-r8"] for pair in range(3)]
        control = [model[f"c{slots}-{pair}-r4"] for pair in range(3)]
        comparison[str(slots)] = {
            "rows4_tps": statistics.median(row["tps"] for row in control),
            "rows8_tps": statistics.median(row["tps"] for row in candidate),
            "paired_tps_ratios": [b["tps"] / a["tps"] for a, b in zip(control, candidate)],
            "paired_decode_ratios": [b["decode_tps"] / a["decode_tps"] for a, b in zip(control, candidate)],
            "paired_energy_ratios": [b["joules_per_token"] / a["joules_per_token"] for a, b in zip(control, candidate)],
        }
    target = statistics.median(comparison["16"]["paired_tps_ratios"]) >= 1.10
    single_stream = statistics.median(comparison["1"]["paired_decode_ratios"]) >= 0.99
    return dict(
        operator=operators, model=model, comparison=comparison, logits_sha256=logits,
        output_requests=sum(1 if name.startswith("c1-") else 16 for name in model),
        resources=read(output / "resources.json"), target_met=target, single_stream_protected=single_stream,
        raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
             if path.is_file() and path.name != "results.json"},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", type=Path, metavar="PROBE")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / "tmp/bench/20261118-gpu-rows8/v1").resolve()
    if args.run:
        run(root, output, args.run.resolve())
    result = analyze(output)
    result_path = output / "results.json"
    if args.verify:
        assert read(result_path) == result
        assert sha(result_path) in (WORK / REPORT).read_text()
        evidence = {
            "repo_status": "passed", "repo_passed": True, "repo_regression": False,
            "measurement_only": True, "result_sha256": sha(result_path), "comparison": result["comparison"],
            "target_met": result["target_met"], "single_stream_protected": result["single_stream_protected"],
            "runtime_default": "rows4", "logits_sha256": result["logits_sha256"],
        }
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(result_path, result)
        print(json.dumps({key: result[key] for key in ("comparison", "resources", "target_met")}, indent=2))


if __name__ == "__main__":
    main()
