"""Measure a Qwen target and draft on the same native MetaFlux device."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

from analyze import integrate, sha
from draft_model import DRAFT_HASH, MODULE_HASH
from rows8 import HEALTH_FLAGS, WORK, read, write
from speculative import PROMPTS, TOKENS, worker

BASE = "tmp/bench/20261118-gpu-draft/v1"
BASE_HASH = "529f16289b477facadb6801205001178a90c8a263bb34fb42ca2e64bc2d9f14b"
HOME = "tmp/bench/20261118-gpu-native-draft"
REPORT = "docs/performance/2026-11-18-gpu-native-draft.md"
DRAFT_15_HASH = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
CAPTURE_RUNNER_HASH = "620bd9b20bc95ad61cdb2297044bda6582711f465caff09cb954f80170e20036"
ORDERS = (("control", "native"), ("native", "control"), ("control", "native"))
METRICS = ("decode", "wall", "joules_per_token")


def flags(model):
    return ["--spec-type", "draft-simple", "--spec-draft-model", str(model),
            "--spec-draft-device", "MetaFlux0", "--spec-draft-ngl", "all",
            "--spec-draft-threads", "1", "--spec-draft-threads-batch", "1",
            "--spec-draft-n-min", "1", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.65"]


def paths(root):
    client = root / "tmp/bench/20261109-system-baseline/inputs/client"
    module = root / HOME / "inputs/native-norm.so"
    target = root / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    small = root / "tmp/bench/20261118-gpu-draft/inputs/qwen2.5-0.5b-q4_k_m.gguf"
    large = root / HOME / "inputs/qwen2.5-1.5b-q4_k_m.gguf"
    return client, module, target, small, large


def parity_binary(root):
    return root / HOME / "inputs/metaflux_ggml_affine_parity"


def fingerprint(root):
    client, module, target, small, large = paths(root)
    assert not tuple(client.glob("*vulkan*"))
    assert sha(root / BASE / "results.json") == BASE_HASH
    reference = read(root / BASE / "results.json")
    identity = read(root / BASE / "identities.json")["input_sha256"]
    binaries = [client / "llama-server", *sorted(client.glob("*.so*"))]
    old_module = root / BASE / "module.so"
    files = [module, old_module, parity_binary(root), *target.parent.glob("*.gguf"), small, large, *binaries]
    files.extend(root / HOME / "diag" / f"n{cap}" / name
                 for cap in (7, 3) for name in ("server.stderr", "execution.json"))
    inputs = {str(path): sha(path) for path in files}
    assert inputs[str(old_module)] == MODULE_HASH and inputs[str(small)] == DRAFT_HASH
    assert inputs[str(module)] != MODULE_HASH
    assert inputs[str(large)] == DRAFT_15_HASH
    for path in binaries:
        assert inputs[str(path)] == identity[str(root / BASE / "client" / path.name)]
    for path in target.parent.glob("*.gguf"):
        assert inputs[str(path)] == identity[str(path)]
    for name in PROMPTS:
        ordinary = f"pair0-control/{name}.json"
        assert sha(root / BASE / ordinary) == reference["raw"][ordinary]
    sources = [f"benchmark/gpu_weight_cache/{name}.py" for name in ("native_draft", "analyze", "speculative", "rows8")]
    sources.append("adapters/ggml/tests/gpu_acceptance.py")
    sources.extend(("compute/targets/amd/rdna3/dispatch/src/ops.c", "adapters/ggml/tests/test_affine_route.c"))
    return dict(previous=BASE_HASH, inputs=inputs, sources={name: sha(WORK / name) for name in sources})


def run(root, output, reuse_norm=None):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    identity = fingerprint(root)
    output.mkdir(parents=True)
    write(output / "identities.json", identity)
    client, module, target, small, large = paths(root)
    shutil.copytree(root / HOME / "v1/audit-05", output / "audit-05")
    jobs = [("audit-15", large, "native", 0, True)]
    for pair, order in enumerate(ORDERS):
        jobs.extend((f"pair{pair}-{arm}", large, arm, pair, False) for arm in order)
    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reuse_norm:
            original = read(reuse_norm / "identities.json")
            runner = str(Path(__file__).relative_to(WORK))
            current_sources = {name: digest for name, digest in identity["sources"].items() if name != runner}
            assert all(original["sources"][name] == digest for name, digest in current_sources.items())
            assert original["inputs"] == identity["inputs"]
            for label in ("old-norm", "fixed-norm"):
                shutil.copytree(reuse_norm / label, output / label)
        else:
            for label, parity_module in (("old-norm", root / BASE / "module.so"), ("fixed-norm", module)):
                folder = output / label
                folder.mkdir()
                env = dict(os.environ, LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
                           MF_METAFLUX_WEIGHTS="w4", MF_ATTN_AUDIT="0")
                command = [str(parity_binary(root)), str(parity_module)]
                with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                    rc, timeout, health = execute(command, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=240)
                write(folder / "execution.json", dict(returncode=rc, timeout=timeout, health=health))
                print(f"Completed {label} (exit={rc})", flush=True)
        norm_regression(output)
        for label, draft, arm, pair, audit in jobs:
            folder = output / label
            folder.mkdir()
            env = dict(os.environ, LLAMA_ARG_LOG_VERBOSITY="4", MF_BACKEND_TRACE="50000" if audit else "0")
            cmd = [sys.executable, "-B", str(Path(__file__)), "--worker", str(folder),
                   *map(str, (client, module, target, draft)), arm, str(pair)]
            print(f"Starting {label}", flush=True)
            with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                rc, timeout, health = execute(cmd, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
            write(folder / "execution.json", dict(returncode=rc, timeout=timeout, health=health))
            assert rc == 0 and not timeout and not any(health[key] for key in HEALTH_FLAGS), folder
            print(f"Passed {label}", flush=True)


def norm_regression(output):
    result = {}
    for label, passed in (("old-norm", False), ("fixed-norm", True)):
        folder = output / label
        execution = read(folder / "execution.json")
        assert execution["returncode"] == (0 if passed else 1) and not execution["timeout"], label
        assert not any(execution["health"][key] for key in HEALTH_FLAGS), label
        records = [json.loads(line) for line in (folder / "stdout").read_text().splitlines() if line.startswith("{")]
        case, = [row for row in records if row.get("case") == "rmsnorm-alternating-widths"]
        assert case["passed"] == passed and (case["iterations"] == 2048 if passed else 0 < case["iterations"] < 1024)
        result[label] = dict(case=case, passing=sum(row.get("passed", False) for row in records))
    return result


def collect(root, folder, draft, arm, pair, audit=False):
    execution = read(folder / "execution.json")
    assert execution["returncode"] == 0 and not execution["timeout"]
    assert not any(execution["health"][key] for key in HEALTH_FLAGS)
    config = read(folder / "configuration.json")
    assert config["order"] == pair and config["mode"] == ("control" if arm == "control" else "candidate")
    argv = config["argv"]
    assert argv[argv.index("--device") + 1] == "MetaFlux0"
    end_flags = ["--spec-type", "none"] if arm == "control" else flags(draft)
    assert argv[-len(end_flags):] == end_flags
    assert config["environment"]["MF_BACKEND_TRACE"] == ("50000" if audit else "0")
    expected_module = root / BASE / "module.so" if folder.name == "audit-05" else paths(root)[1]
    assert config["environment"]["GGML_BACKEND_PATH"] == str(expected_module)
    log = (folder / "server.stderr").read_text()
    assert "loaded Vulkan backend" not in log and "offloaded 29/29 layers to GPU" in log
    packed = [int(value) for value in re.findall(r"packed_weights=(\d+)", log)]
    expected_packed = 212 if folder.name == "audit-05" else (189 if arm == "control" else 378)
    assert packed and max(packed) == expected_packed, folder
    devices = re.findall(r"using device (\S+)", log)
    assert devices == (["MetaFlux0"] if arm == "control" else ["MetaFlux0", "MetaFlux0"]), devices
    layers = re.findall(r"offloaded (\d+/\d+) layers to GPU", log)
    rejects = re.findall(r"matmul not claimed \(([^)]+)\).*? k=(\d+) n=(\d+) m=(\d+)", log)
    # Empty graph nodes are skipped by the backend and perform no matrix multiply.
    dense_rejects = sorted({(reason, int(k), int(n)) for reason, k, n, m in rejects
                            if int(m) > 0 and reason != "invalid matmul node"})
    placement = dict(devices=devices, layers=layers, packed=max(packed), dense_rejects=[list(row) for row in dense_rejects])
    rows = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
    result = {}
    for name in PROMPTS:
        entry = read(folder / f"{name}.json")
        golden = read(root / BASE / f"pair0-control/{name}.json")
        assert entry["payload"] == golden["payload"]
        response = entry["response"]
        timing = response["timings"]
        assert timing["predicted_n"] == len(response["tokens"]) == TOKENS and timing.get("cache_n", 0) == 0
        assert not response.get("truncated")
        start, end = entry["started"], entry["ended"]
        energy = integrate(rows, "power1_average", start, end, 1e-6)
        assert 0 < energy["minimum"] <= energy["maximum"] < 200
        proposed, accepted = timing.get("draft_n", 0), timing.get("draft_n_accepted", 0)
        assert 0 <= accepted <= proposed and (proposed == 0 if arm == "control" else proposed > 0)
        reference = golden["response"]
        result[name] = dict(decode=timing["predicted_per_second"], wall=TOKENS / (end - start),
                            joules_per_token=energy["integral"] / TOKENS, proposed=proposed, accepted=accepted,
                            exact=response["tokens"] == reference["tokens"] and response["content"] == reference["content"])
    return result, placement


def analyze(root, output):
    recorded = read(output / "identities.json")
    expected = fingerprint(root)
    runner = str(Path(__file__).relative_to(WORK))
    if recorded["sources"][runner] != expected["sources"][runner]:
        # The captured runner used the same workload but counted empty graph nodes.
        assert recorded["sources"][runner] == sha(output / "capture-runner.py") == CAPTURE_RUNNER_HASH
        expected["sources"][runner] = CAPTURE_RUNNER_HASH
    assert recorded == expected
    _, _, _, small, large = paths(root)
    audits = {}
    for label, draft in (("audit-05", small), ("audit-15", large)):
        metrics, placement = collect(root, output / label, draft, "native", 0, audit=True)
        audits[label] = dict(metrics=metrics, placement=placement)
    assert any(row[1] == 896 for row in audits["audit-05"]["placement"]["dense_rejects"])
    assert audits["audit-15"]["placement"]["packed"] == 378
    assert not any(row[1] in (1536, 8960) for row in audits["audit-15"]["placement"]["dense_rejects"])
    samples = {arm: [] for arm in ("control", "native")}
    placement = {arm: [] for arm in samples}
    for pair in range(len(ORDERS)):
        for arm in samples:
            metrics, evidence = collect(root, output / f"pair{pair}-{arm}", large, arm, pair)
            samples[arm].append(metrics)
            placement[arm].append(evidence)
    summary = {}
    for name in PROMPTS:
        control = [trial[name] for trial in samples["control"]]
        native = [trial[name] for trial in samples["native"]]
        paired = {key: [b[key] / a[key] for a, b in zip(control, native, strict=True)] for key in METRICS}
        summary[name] = dict(paired=paired,
                             median={arm: {key: median(row[key] for row in rows) for key in METRICS}
                                     for arm, rows in (("control", control), ("native", native))},
                             exact={arm: sum(row["exact"] for row in rows)
                                    for arm, rows in (("control", control), ("native", native))},
                             accepted=sum(row["accepted"] for row in native), proposed=sum(row["proposed"] for row in native))
    return dict(summary=summary, samples=samples, audits=audits, placement=placement, norm=norm_regression(output),
                raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                     if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--summarize", action="store_true", help="write the summary for an existing collection")
    actions.add_argument("--worker", nargs=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse-norm", type=Path, help="reuse the two completed norm runs with identical binaries")
    args = parser.parse_args()
    if args.worker:
        output, client, module, target, draft, arm, pair = args.worker
        worker(Path(output), Path(client), Path(module), Path(target), "control" if arm == "control" else "candidate",
               int(pair), candidate_flags=flags(Path(draft)))
        return
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / HOME / "v3").resolve()
    if not output.is_relative_to(root / "tmp/bench"):
        parser.error("output must be under the project tmp/bench directory")
    if args.run:
        reuse_norm = args.reuse_norm.resolve() if args.reuse_norm else None
        if reuse_norm and not reuse_norm.is_relative_to(root / HOME):
            parser.error("norm evidence must be under the native draft benchmark directory")
        run(root, output, reuse_norm)
    result = analyze(root, output)
    path = output / "results.json"
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        evidence = dict(repo_status="passed", repo_passed=True, measurement_only=True,
                        result_sha256=sha(path), summary=result["summary"], placement=result["placement"])
        sys.stdout.write(json.dumps({"repo_metadata": {"benchmark": evidence}}) + "\n")
    else:
        write(path, result)
        sys.stdout.write(json.dumps(result["summary"], indent=2) + "\n")


if __name__ == "__main__":
    main()
