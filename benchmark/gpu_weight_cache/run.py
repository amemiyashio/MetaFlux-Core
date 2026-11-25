"""Run serial, supervised placement experiments; preserve every attempt."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--module", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--case", nargs=4, type=int, metavar=("M", "N", "K", "WEIGHTS"))
    args = parser.parse_args()
    root = args.root.resolve()
    work = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(work / "adapters/ggml/tests"))
    from gpu_acceptance import execute
    client = root / "tmp/bench/20261109-system-baseline/inputs/client"
    env = dict(os.environ, MF_ATTN_AUDIT="0", MF_METAFLUX_GPU_COMPUTE="0",
               MF_METAFLUX_WEIGHTS="w4", MF_METAFLUX_ASYNC="0",
               LD_PRELOAD=str(client / "libggml-base.so"),
               LD_LIBRARY_PATH=str(client) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    hw = next(p for p in Path("/sys/class/hwmon").glob("*") if (p / "name").read_text().strip() == "amdgpu")
    dev = hw.resolve().parent.parent
    sensors = {k: hw / k for k in ("power1_average", "power1_input", "temp1_input", "freq1_input")}
    sensors["gpu_busy_percent"] = dev / "gpu_busy_percent"
    files = [args.probe, args.module, Path(__file__), Path(__file__).with_name("probe.c"),
             work / "adapters/ggml/tests/gpu_acceptance.py", client / "libggml-base.so"]
    identities = {str(p.resolve()): sha(p) for p in files}
    (output / "identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    (output / "configuration.json").write_text(json.dumps(dict(
        sensor_paths={k: str(p.resolve()) for k, p in sensors.items()},
        environment={k: env[k] for k in ("MF_ATTN_AUDIT", "MF_METAFLUX_GPU_COMPUTE",
                    "MF_METAFLUX_WEIGHTS", "MF_METAFLUX_ASYNC", "LD_PRELOAD", "LD_LIBRARY_PATH")},
        smoke=args.smoke, source_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip(),
        power_scope="amdgpu PPT SoC estimate, includes CPU; no idle subtraction",
        timing_scope="production GPU matmul path; setup and correctness outside timing"), indent=2) + "\n")
    cases = [(16, 512, 1024, 1)] if args.smoke else [
        (m, n, k, count) for m in (1, 16, 512)
        for n, k, count in ((512, 1024, 1), (512, 1024, 16), (3584, 18944, 1))]
    if args.case:
        cases = [tuple(args.case)]
    sequence = []
    # Alternate placement order; all math and inputs remain identical.
    for repeat in range(1 if args.smoke else 3):
        for m, n, k, count in cases:
            for placement in (("fine", "coarse") if repeat % 2 == 0 else ("coarse", "fine")):
                sequence.append((repeat, placement, m, n, k, count))
    (output / "sequence.json").write_text(json.dumps(sequence, indent=2) + "\n")
    with (root / ".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for i, (repeat, placement, m, n, k, count) in enumerate(sequence):
            folder = output / f"{i:02d}-{placement}-m{m}-n{n}-w{count}"
            folder.mkdir()
            stop = threading.Event()
            def monitor():
                with (folder / "telemetry.jsonl").open("x") as stream:
                    while not stop.is_set():
                        row = dict(monotonic=time.monotonic())
                        for key, path in sensors.items():
                            row[key] = path.read_text().strip()
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        stop.wait(0.1)
            thread = threading.Thread(target=monitor)
            thread.start()
            try:
                argv = [str(args.probe), str(args.module), placement, str(m), str(n), str(k),
                        str(count), "1" if args.smoke else "5"]
                with (folder / "stdout").open("x") as stdout, (folder / "stderr").open("x") as stderr:
                    rc, timed, health = execute(argv, cwd=work, env=env, stdout=stdout, stderr=stderr, timeout=120)
                (folder / "execution.json").write_text(json.dumps(dict(
                    argv=argv, returncode=rc, timeout=timed, health=health, repeat=repeat), indent=2) + "\n")
                assert rc == 0 and not timed, (folder, rc, timed)
                assert not any(health[key] for key in (
                    "repo_reset_flags_before", "repo_reset_flags_after", "repo_remaining_pids",
                    "repo_kfd_remaining_pids", "repo_unexpected_children")), health
            finally:
                stop.set()
                thread.join()
            print(f"{i+1}/{len(sequence)} {placement} M{m} N{n} K{k} weights={count} passed", flush=True)

if __name__ == "__main__":
    main()
