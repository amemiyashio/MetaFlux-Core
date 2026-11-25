"""Compare ordinary single-stream decode with seven-token history drafts."""

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

from analyze import integrate, sha
from m8 import pairs
from rows8 import EXPECTED_TEXT, HEALTH_FLAGS, WORK, read, write

TOKENS = 128
DRAFT = ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4",
         "--spec-ngram-simple-size-m", "7"]
REPORT = "docs/performance/2026-11-18-gpu-ngram.md"
PROMPTS = {
    "explain": "Explain how rotary position embeddings work in a transformer.",
    "code": "Write a Python function that finds the shortest path in an unweighted directed graph. "
            "Use standard-library types, add type hints and a concise docstring, and output the code.",
    "copy": "Return these event lines verbatim and in the same order, without a code fence or commentary.\n"
            + "\n".join(f"2026-11-18 info service=worker checkout=ok batch={number:03d} region=test"
                        for number in range(1, 17)),
}


def request(port, path, payload=None, timeout=20):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST" if payload is not None else "GET", path,
                     json.dumps(payload) if payload is not None else None,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise RuntimeError((path, response.status, body[:500]))
        return json.loads(body)
    finally:
        conn.close()


def sensor_paths():
    for path in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        properties = dict(line.split() for line in path.read_text().splitlines())
        if properties.get("gfx_target_version") == "110003":
            device = Path("/sys/class/drm") / ("renderD" + properties["drm_render_minor"]) / "device"
            hwmon = next(p for p in device.glob("hwmon/hwmon*") if (p / "power1_average").is_file())
            return {"power1_average": hwmon / "power1_average", "power1_input": hwmon / "power1_input",
                    "gpu_busy_percent": device / "gpu_busy_percent", "freq1_input": hwmon / "freq1_input"}
    raise RuntimeError("gfx1103 PPT sensor was not found")


def worker(output, client, module, model, arm, order, *, candidate_flags=None):
    with socket.socket() as port_socket:
        port_socket.bind(("127.0.0.1", 0))
        port = port_socket.getsockname()[1]
    argv = [str(client / "llama-server"), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--device", "MetaFlux0", "-ngl", "99", "-t", "1", "-tb", "1", "--poll", "0",
            "--poll-batch", "0", "-c", "1024", "-np", "1", "-b", "512", "-ub", "128",
            "--no-repack", "--no-webui", "--kv-unified"]
    if arm == "candidate":
        argv += DRAFT if candidate_flags is None else candidate_flags
    else:
        argv += ["--spec-type", "none"]
    env = dict(os.environ, LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
               GGML_BACKEND_PATH=str(module), METAFLUX_CLIENT_DIR=str(client), MF_METAFLUX_GPU_COMPUTE="1",
               MF_METAFLUX_W4_ROWS8="1", MF_METAFLUX_W4_M1_FUSED_CAST="1",
               MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0", MF_ATTN_AUDIT="0")
    for name in ("MF_REPO_ROUTE_TRACE", "MF_REPO_MEMORY_TIMING", "MF_BACKEND_TRACE_OPS", "LD_PRELOAD"):
        env.pop(name, None)
    sensors = sensor_paths()
    write(output / "configuration.json", {
        "argv": argv, "mode": arm, "order": order,
        "environment": {k: v for k, v in env.items() if k.startswith("MF_") or k == "GGML_BACKEND_PATH"},
        "sensors": {k: str(v.resolve()) for k, v in sensors.items()},
    })
    stopped = threading.Event()
    sampling_error = []

    def sample():
        try:
            with (output / "telemetry.jsonl").open("x") as stream:
                while not stopped.is_set():
                    row = {"monotonic": time.monotonic()}
                    row.update({key: path.read_text().strip() for key, path in sensors.items()})
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    stopped.wait(0.1)
        except OSError as exc:
            sampling_error.append(str(exc))

    def completion(label, formatted, count):
        payload = dict(prompt=formatted, n_predict=count, temperature=0, seed=42, ignore_eos=True,
                       cache_prompt=False, stream=False, return_tokens=True, id_slot=0)
        begin = time.monotonic()
        response = request(port, "/completion", payload, timeout=300)
        end = time.monotonic()
        write(output / f"{label}.json", dict(payload=payload, response=response, started=begin, ended=end))
        timing = response["timings"]
        assert timing["predicted_n"] == count and timing.get("cache_n", 0) == 0 and not response.get("truncated")
        assert len(response["tokens"]) == count and all(isinstance(t, int) and t >= 0 for t in response["tokens"])
        assert 0 < timing["predicted_ms"] and timing["prompt_n"] + count <= 1024
        print(json.dumps(dict(prompt=label, decode=timing["predicted_per_second"],
                              draft=timing.get("draft_n", 0), accepted=timing.get("draft_n_accepted", 0))), flush=True)

    with (output / "server.stdout").open("x") as stdout, (output / "server.stderr").open("x") as stderr:
        proc = subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr)
        thread = threading.Thread(target=sample)
        thread.start()
        try:
            deadline = time.monotonic() + 240
            while True:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f"Server readiness failed (exit={proc.poll()})")
                try:
                    if request(port, "/health", timeout=2).get("status") == "ok":
                        break
                except (OSError, RuntimeError):
                    time.sleep(0.25)
            formatted = {name: request(port, "/apply-template", {
                "messages": [{"role": "user", "content": prompt}],
            })["prompt"] for name, prompt in PROMPTS.items()}
            completion("warmup", formatted["explain"], 32)
            labels = list(PROMPTS)
            for name in labels[order:] + labels[:order]:
                completion(name, formatted[name], TOKENS)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            stopped.set()
            thread.join()
        assert proc.returncode == 0 and not sampling_error, (proc.returncode, sampling_error)


def run(root, output):
    sys.path.insert(0, str(WORK / "adapters/ggml/tests"))
    from gpu_acceptance import execute

    output.mkdir(parents=True, exist_ok=False)
    client = root / "tmp/bench/20261109-system-baseline/inputs/client"
    model = root / "benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    original = root / "tmp/bench/20261118-gpu-m1-fused/v1/module.so"
    module = output / "module.so"
    shutil.copy2(original, module)
    assert sha(module) == "3161a15068629761bb4e924670841cb1ab41cf74ccff1d79d51050a36d8c0eff"
    inputs = [client / "llama-server", *sorted(client.glob("*.so*")), *sorted(model.parent.glob("*.gguf"))]
    write(output / "identities.json", {
        "source": sha(Path(__file__)), "module": sha(module), "inputs": {str(p): sha(p) for p in inputs},
        "client_revision": "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4",
    })
    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for pair, arm in pairs(3):
            folder = output / f"pair{pair}-{arm}"
            folder.mkdir()
            cmd = [sys.executable, "-B", str(Path(__file__)), "--worker", str(folder), str(client),
                   str(module), str(model), arm, str(pair)]
            print(f"Starting {folder.name}", flush=True)
            with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                rc, timed, health = execute(cmd, cwd=WORK, env=os.environ.copy(), stdout=stdout,
                                            stderr=stderr, timeout=600)
            write(folder / "execution.json", dict(argv=cmd, returncode=rc, timeout=timed, health=health))
            assert rc == 0 and not timed and not any(health[k] for k in HEALTH_FLAGS), folder
            print(f"Passed {folder.name}", flush=True)


def analyze(output):
    identity = read(output / "identities.json")
    assert sha(Path(__file__)) == identity["source"] and sha(output / "module.so") == identity["module"]
    for name, digest in identity["inputs"].items():
        assert sha(Path(name)) == digest, name
    metrics = {name: [] for name in PROMPTS}
    for pair in range(3):
        folders = [output / f"pair{pair}-{arm}" for arm in ("control", "candidate")]
        telemetry = []
        for arm, folder in zip(("control", "candidate"), folders):
            record = read(folder / "execution.json")
            assert record["returncode"] == 0 and not record["timeout"]
            assert not any(record["health"][key] for key in HEALTH_FLAGS)
            config = read(folder / "configuration.json")
            assert config["mode"] == arm and config["order"] == pair
            assert config["argv"][-len(DRAFT if arm == "candidate" else ["--spec-type", "none"]):] == (
                DRAFT if arm == "candidate" else ["--spec-type", "none"])
            telemetry.append([json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()])
        for name in PROMPTS:
            trials = [read(folder / f"{name}.json") for folder in folders]
            assert trials[0]["payload"] == trials[1]["payload"]
            a, b = [trial["response"] for trial in trials]
            assert len(a["tokens"]) == len(b["tokens"]) == TOKENS
            if name == "explain":
                assert hashlib.sha256(a["content"].encode()).hexdigest() == EXPECTED_TEXT
            matched = a["tokens"] == b["tokens"] and a["content"] == b["content"]
            prefix = next((i for i, (first, second) in enumerate(zip(a["tokens"], b["tokens"])) if first != second), TOKENS)
            records = []
            for trial, rows in zip(trials, telemetry):
                start, end = trial["started"], trial["ended"]
                timing = trial["response"]["timings"]
                assert timing["predicted_n"] == TOKENS and timing.get("cache_n", 0) == 0
                energy = integrate(rows, "power1_average", start, end, 1e-6)
                assert 0 < energy["minimum"] <= energy["maximum"] < 200
                records.append(dict(decode=timing["predicted_per_second"], wall= TOKENS / (end - start),
                                    joules_per_token=energy["integral"] / TOKENS,
                                    drafts=timing.get("draft_n", 0), accepted=timing.get("draft_n_accepted", 0)))
            assert records[0]["drafts"] == records[0]["accepted"] == 0
            assert 0 <= records[1]["accepted"] <= records[1]["drafts"]
            metrics[name].append(dict(control=records[0], candidate=records[1], exact=matched, common_prefix=prefix))
    summary = {}
    for name, trials in metrics.items():
        ratios = {key: [row["candidate"][key] / row["control"][key] for row in trials]
                  for key in ("decode", "wall", "joules_per_token")}
        summary[name] = dict(
            median={arm: {key: statistics.median(row[arm][key] for row in trials) for key in ratios}
                    for arm in ("control", "candidate")},
            paired=ratios, exact_pairs=sum(row["exact"] for row in trials),
            drafts=sum(row["candidate"]["drafts"] for row in trials),
            accepted=sum(row["candidate"]["accepted"] for row in trials),
        )
    breakthrough = all(summary[name]["exact_pairs"] == 3 and statistics.median(summary[name]["paired"]["decode"]) >= 1.25
                       for name in ("explain", "code"))
    return dict(summary=summary, trials=metrics, broader_breakthrough=breakthrough,
                raw={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*"))
                     if path.is_file() and path.name != "results.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", nargs=6)
    args = parser.parse_args()
    if args.worker:
        output, client, module, model, arm, order = args.worker
        worker(Path(output), Path(client), Path(module), Path(model), arm, int(order))
        return
    common = subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=WORK, text=True).strip()
    root = (WORK / common).resolve().parent
    output = (args.output or root / "tmp/bench/20261118-gpu-ngram/v1").resolve()
    if args.run:
        run(root, output)
    result = analyze(output)
    path = output / "results.json"
    if args.verify:
        assert read(path) == result and sha(path) in (WORK / REPORT).read_text()
        evidence = dict(repo_status="passed", repo_passed=True, repo_regression=False, measurement_only=True,
                        result_sha256=sha(path), evaluation=result["summary"],
                        broader_breakthrough=result["broader_breakthrough"])
        print(json.dumps({"repo_metadata": {"benchmark": evidence}}))
    else:
        write(path, result)
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
