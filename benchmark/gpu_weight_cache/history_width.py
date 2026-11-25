"""Compare direct Qwen decode with target-only history verification on MetaFlux0."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

from adaptive_draft import client_path
from analyze import integrate, sha
from native_draft import paths
from rows8 import HEALTH_FLAGS, WORK, read, write
from speculative import PROMPTS, TOKENS, worker

ROOT = Path(subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                   cwd=WORK, text=True).strip()).parent
REFERENCE = ROOT / "tmp/bench/20261118-gpu-adaptive-draft/v1"
OUTPUT = ROOT / "tmp/bench/20261118-qwen-history-width/v1"
REPORT = WORK / "docs/performance/2026-11-18-qwen-history-width.md"
ORDERS = (("direct", "7", "15"), ("15", "direct", "7"), ("7", "15", "direct"))


def history_flags(width):
    return ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4",
            "--spec-ngram-simple-size-m", width]


def identities():
    client = client_path(ROOT)
    _, module, target, _, _ = paths(ROOT)
    frozen = read(REFERENCE / "identities.json")["inputs"]
    inputs = [client / "llama-server", *client.glob("*.so*"), module, *target.parent.glob("*.gguf")]
    digests = {str(path): sha(path) for path in inputs}
    assert all(frozen[path] == digest for path, digest in digests.items())
    assert sha(REFERENCE / "results.json") == "60b807d05554aacd19b4d43a73b0af15007e8dcb8fe3c19d269db04835ed2cbd"
    return dict(inputs=digests, runner=sha(Path(__file__)))


def run(output):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    write(output / "identities.json", identities())
    env = dict(os.environ, MF_LLAMA_ADAPTIVE_DRAFT="0", MF_BACKEND_TRACE="0", LLAMA_ARG_LOG_VERBOSITY="4")
    with (ROOT / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, order in enumerate(ORDERS):
            for arm in order:
                folder = output / f"pair{pair}-{arm}"
                folder.mkdir()
                cmd = [sys.executable, "-B", str(Path(__file__)), "--worker", str(folder), arm, str(pair)]
                with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                    rc, timed, health = execute(cmd, cwd=WORK, env=env, stdout=stdout, stderr=stderr, timeout=600)
                write(folder / "execution.json", dict(returncode=rc, timeout=timed, health=health))
                assert rc == 0 and not timed and not any(health[k] for k in HEALTH_FLAGS), folder
                print(folder.name, flush=True)


def analyze(output):
    assert read(output / "identities.json") == identities()
    reference = read(REFERENCE / "results.json")["raw"]
    samples = {name: {arm: [] for arm in ORDERS[0]} for name in PROMPTS}
    _, module, target, _, _ = paths(ROOT)
    for pair, order in enumerate(ORDERS):
        for arm in order:
            folder = output / f"pair{pair}-{arm}"
            cfg = read(folder / "configuration.json")
            args = cfg["argv"]
            suffix = ["--spec-type", "none"] if arm == "direct" else history_flags(arm)
            assert args[-len(suffix):] == suffix and args[0] == str(client_path(ROOT) / "llama-server")
            assert args[args.index("-m") + 1] == str(target) and cfg["order"] == pair
            assert cfg["environment"]["GGML_BACKEND_PATH"] == str(module)
            assert cfg["environment"]["MF_LLAMA_ADAPTIVE_DRAFT"] == "0"
            log = (folder / "server.stderr").read_text()
            assert re.findall(r"using device (\S+)", log) == ["MetaFlux0"]
            assert re.findall(r"offloaded (\d+/\d+) layers to GPU", log) == ["29/29"]
            assert "packed_weights=189 " in log and "loaded Vulkan backend" not in log
            execution = read(folder / "execution.json")
            assert execution["returncode"] == 0 and not execution["timeout"]
            assert not any(execution["health"][k] for k in HEALTH_FLAGS)
            telemetry = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
            for name in PROMPTS:
                key = f"pair0-control/{name}.json"
                assert sha(REFERENCE / key) == reference[key]
                ref = read(REFERENCE / key)
                entry = read(folder / f"{name}.json")
                response = entry["response"]
                assert entry["payload"] == ref["payload"]
                assert all(response[k] == ref["response"][k] for k in ("tokens", "content"))
                timing = response["timings"]
                assert timing["predicted_n"] == len(response["tokens"]) == TOKENS
                assert timing.get("cache_n", 0) == 0 and not response.get("truncated")
                begin, end = entry["started"], entry["ended"]
                power = integrate(telemetry, "power1_average", begin, end, 1e-6)
                busy = integrate(telemetry, "gpu_busy_percent", begin, end)
                samples[name][arm].append(dict(decode=timing["predicted_per_second"], wall=TOKENS / (end-begin),
                                               energy=power["integral"] / TOKENS, gpu_busy=busy["mean"],
                                               proposed=timing.get("draft_n", 0), accepted=timing.get("draft_n_accepted", 0)))
    summary = {}
    for name, groups in samples.items():
        summary[name] = {arm: dict(medians={k: median(row[k] for row in group)
                                            for k in ("decode", "wall", "energy", "gpu_busy")},
                                   paired={k: [row[k] / base[k] for row, base in zip(group, groups["direct"], strict=True)]
                                           for k in ("decode", "wall", "energy")})
                         for arm, group in groups.items()}
    return dict(samples=samples, summary=summary, raw={str(path.relative_to(output)): sha(path)
                for path in sorted(output.rglob("*")) if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--worker", nargs=3)
    actions.add_argument("--verify", action="store_true")
    actions.add_argument("--run", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.worker:
        folder, arm, pair = args.worker
        _, module, target, _, _ = paths(ROOT)
        worker(Path(folder), client_path(ROOT), module, target, "control" if arm == "direct" else "candidate",
               int(pair), candidate_flags=history_flags(arm))
        return
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "tmp/bench"):
        parser.error("choose a directory under tmp/bench")
    if args.run:
        run(output)
    result = analyze(output)
    path = output / "results.json"
    if args.verify:
        assert read(path) == result and sha(path) in REPORT.read_text()
        print(json.dumps({"repo_metadata": {"benchmark": dict(repo_status="passed", repo_passed=True,
                          measurement_only=True, result_sha256=sha(path), summary=result["summary"])}}))
    else:
        write(path, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
