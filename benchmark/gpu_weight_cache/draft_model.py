"""Measure a compatible 0.5B draft on CPU and Vulkan against direct Qwen decode."""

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
from rows8 import EXPECTED_TEXT, HEALTH_FLAGS, WORK, read, write
from speculative import PROMPTS, TOKENS, worker

REPORT = "docs/performance/2026-11-18-gpu-draft.md"
DRAFT_HASH = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
MODULE_HASH = "3161a15068629761bb4e924670841cb1ab41cf74ccff1d79d51050a36d8c0eff"
ORDERS = (("control", "cpu", "vulkan"), ("cpu", "vulkan", "control"), ("vulkan", "control", "cpu"))


def draft_args(model, mode):
    return [
        "--spec-type", "draft-simple", "--spec-draft-model", str(model),
        "--spec-draft-device", "Vulkan0" if mode == "vulkan" else "none",
        "--spec-draft-ngl", "all" if mode == "vulkan" else "0",
        "--spec-draft-threads", "4" if mode == "cpu" else "1",
        "--spec-draft-threads-batch", "4" if mode == "cpu" else "1",
        "--spec-draft-n-min", "1", "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.65",
    ]


def source_files():
    return (Path(__file__), Path(__file__).with_name("speculative.py"),
            WORK / "adapters/ggml/tests/gpu_acceptance.py")


def run(root, output):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    bundle = root / "tmp/bench/20261118-gpu-draft/inputs"
    draft = bundle / "qwen2.5-0.5b-q4_k_m.gguf"
    assert sha(draft) == DRAFT_HASH
    target = root / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    frozen = root / "tmp/bench/20261109-system-baseline/inputs/client"
    client = output / "client"
    client.mkdir()
    for file in (frozen / "llama-server", *sorted(frozen.glob("*.so*"))):
        shutil.copy2(file, client / file.name)
    shutil.copy2(bundle / "vulkan-build/bin/libggml-vulkan.so", client)
    module = output / "module.so"
    shutil.copy2(root / "tmp/bench/20261118-gpu-m1-fused/v1/module.so", module)
    assert sha(module) == MODULE_HASH
    inputs = [draft, *sorted(target.parent.glob("*.gguf")), module, *sorted(client.iterdir())]
    write(output / "identities.json", dict(
        source={str(path.relative_to(WORK)): sha(path) for path in source_files()},
        input_sha256={str(path): sha(path) for path in inputs},
        draft_sha256=DRAFT_HASH, target_module_sha256=MODULE_HASH,
        vulkan_runtime=os.environ.get("VULKAN_RUNTIME"),
        client_revision="b29c606e28a01b1bc8c1351026a0fa6e616bf6c4"))
    assert os.environ.get("VULKAN_RUNTIME"), "run with the pinned Vulkan runtime shell"
    env = dict(os.environ, LLAMA_ARG_LOG_VERBOSITY="4")
    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, order in enumerate(ORDERS):
            for arm in order:
                folder = output / f"pair{pair}-{arm}"
                folder.mkdir()
                cmd = [sys.executable, "-B", str(Path(__file__)), "--worker", str(folder), str(client),
                       str(module), str(target), str(draft), arm, str(pair)]
                print(f"Starting {folder.name}", flush=True)
                with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                    rc, timed, health = execute(cmd, cwd=WORK, env=env, stdout=stdout,
                                                stderr=stderr, timeout=600)
                write(folder / "execution.json", dict(argv=cmd, returncode=rc, timeout=timed, health=health))
                assert rc == 0 and not timed and not any(health[k] for k in HEALTH_FLAGS), folder
                print(f"Passed {folder.name}", flush=True)


def metrics(folder, arm, pair):
    execution = read(folder / "execution.json")
    assert execution["returncode"] == 0 and not execution["timeout"]
    assert not any(execution["health"][key] for key in HEALTH_FLAGS)
    config = read(folder / "configuration.json")
    assert config["order"] == pair
    assert config["mode"] == ("control" if arm == "control" else "candidate")
    log = (folder / "server.stderr").read_text()
    assert "packed_weights=189" in log
    if arm != "control":
        model = Path(config["argv"][config["argv"].index("--spec-draft-model") + 1])
        assert config["argv"][-len(draft_args(model, arm)):] == draft_args(model, arm)
        if arm == "vulkan":
            assert re.search(r"using device Vulkan0 .*780M", log), "no detected 780M draft offload"
            assert re.search(r"offloaded 25/25 layers to GPU", log), "incomplete draft layer offload"
    telemetry = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
    result = {}
    for name in PROMPTS:
        entry = read(folder / f"{name}.json")
        response = entry["response"]
        timing = response["timings"]
        assert timing["predicted_n"] == len(response["tokens"]) == TOKENS and timing.get("cache_n", 0) == 0
        assert not response.get("truncated")
        start, end = entry["started"], entry["ended"]
        energy = integrate(telemetry, "power1_average", start, end, 1e-6)
        assert 0 < energy["minimum"] <= energy["maximum"] < 200
        drafts = timing.get("draft_n", 0)
        accepted = timing.get("draft_n_accepted", 0)
        assert 0 <= accepted <= drafts and (drafts > 0 if arm != "control" else drafts == 0)
        result[name] = dict(payload=entry["payload"], tokens=response["tokens"], text=response["content"],
                            decode=timing["predicted_per_second"], wall=TOKENS / (end - start),
                            joules_per_token=energy["integral"] / TOKENS, drafts=drafts, accepted=accepted)
    return result


def analyze(output):
    identity = read(output / "identities.json")
    for name, digest in identity["source"].items():
        assert sha(WORK / name) == digest, name
    for name, digest in identity["input_sha256"].items():
        assert sha(Path(name)) == digest, name
    assert identity["draft_sha256"] == DRAFT_HASH and identity["target_module_sha256"] == MODULE_HASH
    arms = ORDERS[0]
    trials = {name: {arm: [] for arm in arms} for name in PROMPTS}
    for pair in range(3):
        result = {arm: metrics(output / f"pair{pair}-{arm}", arm, pair) for arm in arms}
        for name in PROMPTS:
            control = result["control"][name]
            if name == "explain":
                assert hashlib.sha256(control["text"].encode()).hexdigest() == EXPECTED_TEXT
            for arm in arms:
                row = result[arm][name]
                assert row["payload"] == control["payload"]
                prefix = next((index for index, (a, b) in enumerate(zip(row["tokens"], control["tokens"])) if a != b), TOKENS)
                exact = prefix == TOKENS and row["text"] == control["text"]
                keys = ("decode", "wall", "joules_per_token", "drafts", "accepted")
                trials[name][arm].append(dict(exact=exact, prefix=prefix, **{key: row[key] for key in keys}))
    summary = {}
    for name, rows in trials.items():
        summary[name] = {}
        for arm, values in rows.items():
            keys = ("decode", "wall", "joules_per_token")
            paired = {key: [b[key] / a[key] for a, b in zip(rows["control"], values)] for key in keys}
            summary[name][arm] = dict(
                median={key: statistics.median(row[key] for row in values) for key in keys},
                paired=paired, exact_pairs=sum(row["exact"] for row in values),
                drafts=sum(row["drafts"] for row in values), accepted=sum(row["accepted"] for row in values))
    return dict(summary=summary, trials=trials,
                raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                     if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", nargs=7)
    args = parser.parse_args()
    if args.worker:
        output, client, module, model, draft, arm, order = args.worker
        worker(Path(output), Path(client), Path(module), Path(model), "control" if arm == "control" else "candidate",
               int(order), candidate_flags=draft_args(Path(draft), arm))
        return
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / "tmp/bench/20261118-gpu-draft/v1").resolve()
    if args.run:
        run(root, output)
    result = analyze(output)
    path = output / "results.json"
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        evidence = dict(repo_status="passed", repo_passed=True, repo_regression=False, measurement_only=True,
                        result_sha256=sha(path), draft_model=result["summary"])
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(path, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
