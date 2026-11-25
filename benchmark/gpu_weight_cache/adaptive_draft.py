"""Measure optional adaptive native drafting on the frozen Qwen workload."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from analyze import sha
from native_draft import METRICS, collect, flags, paths
from rows8 import HEALTH_FLAGS, WORK, read, write
from speculative import PROMPTS, TOKENS, worker

OUTPUT = "tmp/bench/20261118-gpu-adaptive-draft/v1"
REPORT = "docs/performance/2026-11-18-gpu-adaptive-draft.md"
PLUGIN = "adapters/ggml/adaptive_draft"
ENV = "MF_LLAMA_ADAPTIVE_DRAFT"
ORDERS = (("control", "fixed", "adaptive"), ("fixed", "adaptive", "control"), ("adaptive", "control", "fixed"))
REFERENCE = "tmp/bench/20261118-gpu-native-draft/v3"
REFERENCE_HASH = "cb707ea792d5763b6603d01aaae361b550c23382bfeb30cd9e7f68cd21b1821e"
DRAFT_LOG = re.compile(
    r"adaptive_draft: state=(draft|retired|baseline|catchup) baseline_steps=(\d+) baseline_us=(\d+) "
    r"draft_steps=(\d+) draft_tokens=(\d+) draft_us=(\d+) catchup_us=(\d+) retired_steps=(\d+)"
)
DRAFT_KEYS = ("state", "baseline_steps", "baseline_us", "draft_steps", "draft_tokens", "draft_us",
              "catchup_us", "retired_steps")


def client_path(root):
    return root / "tmp/build/llama.cpp-adaptive-draft/client/bin"


def fingerprint(root):
    _, module, target, _, draft = paths(root)
    client = client_path(root)
    assert (client / "llama-server").is_file()
    assert not tuple(client.glob("*vulkan*"))
    reference = root / REFERENCE / "results.json"
    assert sha(reference) == REFERENCE_HASH
    files = [client / "llama-server", *client.glob("*.so*"), module, draft, *target.parent.glob("*.gguf"), reference]
    files.extend(root / REFERENCE / f"pair0-control/{name}.json" for name in PROMPTS)
    sources = [*sorted((WORK / PLUGIN).iterdir()), Path(__file__), WORK / "toolchains/llama-cpp-client-1.json",
               *(Path(__file__).with_name(name + ".py") for name in
                 ("analyze", "draft_model", "m8", "native_draft", "rows8", "speculative")),
               WORK / "adapters/ggml/tests/gpu_acceptance.py"]
    return dict(inputs={str(path): sha(path) for path in files},
                sources={str(path.relative_to(WORK)): sha(path) for path in sources})


def run(root, output):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    write(output / "identities.json", fingerprint(root))
    client = client_path(root)
    _, module, target, _, draft = paths(root)
    lock_file = root / ".agent/agent_tmp/locks/gpu-gfx1103.lock"
    with lock_file.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, order in enumerate(ORDERS):
            for arm in order:
                folder = output / f"pair{pair}-{arm}"
                folder.mkdir()
                env = dict(os.environ, LLAMA_ARG_LOG_VERBOSITY="4", MF_BACKEND_TRACE="0")
                env[ENV] = "1" if arm == "adaptive" else "0"
                command = [sys.executable, "-B", str(Path(__file__)), "--worker", str(folder),
                           *map(str, (client, module, target, draft)), arm, str(pair)]
                print(f"Starting {folder.name}", flush=True)
                with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                    rc, timeout, health = execute(command, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
                write(folder / "execution.json", dict(returncode=rc, timeout=timeout, health=health))
                assert rc == 0 and not timeout and not any(health[key] for key in HEALTH_FLAGS), folder
                print(f"Passed {folder.name}", flush=True)


def decisions(folder, pair, arm):
    config = read(folder / "configuration.json")
    assert config["environment"][ENV] == ("1" if arm == "adaptive" else "0")
    log = (folder / "server.stderr").read_text()
    matches = DRAFT_LOG.findall(log)
    if arm != "adaptive":
        assert not matches
        return {}

    assert len(matches) == 1 + len(PROMPTS) and "adaptive_draft catch-up failed" not in log, folder
    labels = list(PROMPTS)
    names = ["warmup", *labels[pair:], *labels[:pair]]
    result = {}
    for name, (state, *values) in zip(names, matches, strict=True):
        metrics = dict(zip(DRAFT_KEYS, (state, *map(int, values)), strict=True))
        assert metrics["baseline_steps"] == 8 and metrics["baseline_us"] > 0, (folder, name, metrics)
        assert metrics["catchup_us"] > 0 and metrics["draft_us"] > 0 and metrics["draft_tokens"] > 0
        if name != "warmup":
            assert metrics["draft_tokens"] + metrics["baseline_steps"] + metrics["retired_steps"] + 1 == TOKENS
            result[name] = metrics
    return result


def analyze(root, output):
    assert read(output / "identities.json") == fingerprint(root)
    _, _, _, _, draft = paths(root)
    samples = {arm: [] for arm in ORDERS[0]}
    placement = {arm: [] for arm in samples}
    for pair, order in enumerate(ORDERS):
        for arm in order:
            folder = output / f"pair{pair}-{arm}"
            metrics, device = collect(root, folder, draft, "control" if arm == "control" else "native", pair)
            assert all(data["exact"] for data in metrics.values()), (folder, metrics)
            for name, policy in decisions(folder, pair, arm).items():
                metrics[name]["policy"] = policy
            for name, data in metrics.items():
                raw = read(folder / f"{name}.json")
                response = raw["response"]
                reference = read(root / REFERENCE / f"pair0-control/{name}.json")["response"]
                assert response["tokens"] == reference["tokens"] and response["content"] == reference["content"]
                assert data["wall"] > 0
            samples[arm].append(metrics)
            placement[arm].append(device)

    summary = {}
    for name in PROMPTS:
        groups = {arm: [trial[name] for trial in group] for arm, group in samples.items()}
        summary[name] = dict(
            median={arm: {metric: median(row[metric] for row in group) for metric in METRICS}
                    for arm, group in groups.items()},
            relative_to_control={arm: {metric: median(row[metric] / base[metric]
                                                       for row, base in zip(groups[arm], groups["control"], strict=True))
                                       for metric in METRICS} for arm in ("fixed", "adaptive")},
            exact={arm: sum(row["exact"] for row in group) for arm, group in groups.items()},
            retired_steps=[row["policy"]["retired_steps"] for row in groups["adaptive"]],
            accepted={arm: sum(row["accepted"] for row in groups[arm]) for arm in ("fixed", "adaptive")},
            proposed={arm: sum(row["proposed"] for row in groups[arm]) for arm in ("fixed", "adaptive")},
        )
    assert any(any(row["retired_steps"]) for row in summary.values())
    return dict(summary=summary, samples=samples, placement=placement,
                raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                     if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--run", action="store_true")
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--worker", nargs=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        output, client, module, target, draft, arm, pair = args.worker
        worker(Path(output), Path(client), Path(module), Path(target), "control" if arm == "control" else "candidate",
               int(pair), candidate_flags=flags(Path(draft)))
        return

    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / OUTPUT).resolve()
    if not output.is_relative_to(root / "tmp/bench"):
        parser.error("output must be under the project tmp/bench directory")
    if args.run:
        run(root, output)
    result = analyze(root, output)
    path = output / "results.json"
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        evidence = dict(repo_status="passed", repo_passed=True, measurement_only=True,
                        result_sha256=sha(path), summary=result["summary"], placement=result["placement"])
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(path, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
