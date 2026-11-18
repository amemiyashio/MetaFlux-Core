"""Compare the two AMD AddU32 hosts and verify managed CUDA placement."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median, quantiles
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
BUILD = Path("tmp/build/amd-upper")
BENCH = BUILD / "benchmark/amdgpu_rdna3_kfd_direct/metaflux_amd_upper_pair"
PTX = Path("compiler/frontends/ptx/corpus/fixtures/positive-add-copy.ptx")
SHAPES = (63, 4095)
PAIRS = range(1, 21)
CALLS = 256


def run_capture(command, output, name, environment):
    with (output / f"{name}.csv").open("w") as stdout, (output / f"{name}.log").open("w") as stderr:
        subprocess.run(command, env=environment, stdout=stdout, stderr=stderr, check=True, timeout=90)


def read_pairs(path, candidate="session"):
    expected = {(elements, arm, pair) for elements in SHAPES for arm in ("native", candidate) for pair in PAIRS}
    groups = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = (int(row["elements"]), row["arm"], int(row["pair"]))
            calls, wall, cpu = (int(row[k]) for k in ("calls", "wall_ns", "cpu_ns"))
            if key not in expected or key in groups or calls != CALLS or min(wall, cpu) <= 0:
                raise ValueError(f"invalid measurement in {path}: {row}")
            groups[key] = {"wall": wall / calls, "cpu": cpu / calls}
            if candidate == "managed":
                enqueue = int(row["enqueue_ns"])
                if key[1] == "managed" and 0 < enqueue <= wall:
                    groups[key]["enqueue"] = enqueue / calls
                    groups[key]["remaining"] = (wall - enqueue) / calls
                elif key[1] != "native" or enqueue != 0:
                    raise ValueError(f"invalid enqueue timing in {path}: {row}")
    if groups.keys() != expected:
        raise ValueError(f"incomplete paired measurements in {path}")
    return groups


def summarize(runs, elements, clock, candidate="session"):
    native, upper_samples, deltas = [], [], []
    process_medians = []
    for run in runs:
        base = [run[elements, "native", pair][clock] for pair in PAIRS]
        upper = [run[elements, candidate, pair][clock] for pair in PAIRS]
        paired = [candidate - reference for reference, candidate in zip(base, upper, strict=True)]
        native.extend(base)
        upper_samples.extend(upper)
        deltas.extend(paired)
        process_medians.append(median(paired))
    deciles = quantiles(deltas, n=10, method="inclusive")
    return dict(pairs=len(deltas), native_ns=median(native), **{f"{candidate}_ns": median(upper_samples)},
                paired_delta_ns=median(deltas), paired_delta_p10_ns=deciles[0],
                paired_delta_p90_ns=deciles[-1], paired_delta_by_process_ns=process_medians)


def managed_environment(output, environment, tracing):
    provider = ROOT / BUILD / "adapters/cuda/driver"
    previous_library_path = environment.get("LD_LIBRARY_PATH")
    environment = dict(environment, METAFLUX_MODE="managed", METAFLUX_TRACE_EXECUTION="1" if tracing else "0",
                       METAFLUX_COMPILER_CACHE=str(output.resolve() / "compiler-cache"),
                       LD_LIBRARY_PATH=str(provider))
    if previous_library_path:
        environment["LD_LIBRARY_PATH"] += os.pathsep + previous_library_path
    return environment


@contextmanager
def socket_workspace():
    # Anchor the absolute socket path in the project checkout. Harness worktree
    # paths can exceed the AF_UNIX path length limit.
    git_dir = subprocess.check_output(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                      text=True).strip()
    socket_parent = Path(git_dir).parent / "tmp"
    socket_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ub-", dir=socket_parent) as directory:
        yield Path(directory)


def check_managed_cuda(output, environment):
    from run_cuda_acceptance import run_application

    with socket_workspace() as socket_directory:
        result = run_application(ROOT / BUILD / "services/metafluxd/metafluxd",
                                 ROOT / BUILD / "tests/metaflux_cuda_add_copy_acceptance",
                                 socket_directory, managed_environment(output, environment, True),
                                 "interpreter", "amd", True)
    for name, value in vars(result).items():
        (output / f"managed-{name}.log").write_text(str(value))
    trace = [line for line in result.daemon_stderr.splitlines() if "EXECUTION pid=" in line]
    # The fixture launches all 256 elements, then deliberately uses a one-thread grid.
    expected = ["MF_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION", "MF_CPU_EXECUTION"]
    if [line.split()[0] for line in trace] != expected or any(not line.endswith("status=complete") for line in trace):
        raise RuntimeError(f"unexpected CUDA/daemon backend placement: {trace}")
    return trace


def run_managed_pair(output, name, reverse, tracing, environment):
    from run_cuda_acceptance import stop_daemon, wait_for_socket

    env = managed_environment(output, environment, tracing)
    daemon_log = output / f"{name}-daemon.log"
    with socket_workspace() as socket_directory, daemon_log.open("w") as log:
        socket = socket_directory / "managed.sock"
        env.update(METAFLUX_SOCKET=str(socket), METAFLUX_CPU_EXECUTION_MODE="interpreter",
                   METAFLUX_CDEV_PATH=str(socket_directory / "absent-cdev"))
        daemon = subprocess.Popen([str(BUILD / "services/metafluxd/metafluxd"), "--socket", str(socket)],
                                  env=env, stdout=log, stderr=log)
        try:
            wait_for_socket(socket, daemon, 10)
            command = [str(BENCH), str(PTX), "--managed"] + (["--reverse"] if reverse else [])
            run_capture(command, output, name, env)
        finally:
            stop_daemon(daemon)
    if daemon.returncode:
        raise RuntimeError(f"metafluxd failed, see {daemon_log}")
    lines = daemon_log.read_text().splitlines()
    trace = [line for line in lines if "EXECUTION pid=" in line]
    expected = len(SHAPES) * (len(PAIRS) + 1) * CALLS if tracing else 0
    identities = {tuple(line.split()[1:4]) for line in trace}
    if len(trace) != expected or len(identities) != expected or any(
            not line.startswith("MF_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION ") or not line.endswith("status=complete")
            for line in trace):
        raise RuntimeError(f"expected {expected} unique AMD completions, found {len(trace)} in {daemon_log}")
    return read_pairs(output / f"{name}.csv", "managed"), len(trace)


def managed_results(output, environment):
    runs = {False: [], True: []}
    completions = []
    for trial in range(3):
        for tracing in (bool(trial % 2), not bool(trial % 2)):
            name = f"pair-{trial}-trace-{int(tracing)}"
            samples, count = run_managed_pair(output, name, bool(trial % 2), tracing, environment)
            runs[tracing].append(samples)
            if tracing:
                completions.append(count)
    steady = {}
    for tracing, trials in runs.items():
        by_shape = {}
        for elements in SHAPES:
            by_shape[elements] = {clock: summarize(trials, elements, clock, "managed") for clock in ("wall", "cpu")}
            for phase in ("enqueue", "remaining"):
                by_shape[elements][f"managed_{phase}_ns"] = median(
                    run[elements, "managed", pair][phase] for run in trials for pair in PAIRS)
        steady[f"trace_{int(tracing)}"] = by_shape
    return dict(steady=steady, traced_amd_completions=completions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="use a fresh repository-local evidence directory")
    action.add_argument("--check-managed", action="store_true", help="test and time the managed CUDA path")
    action.add_argument("--output", type=Path, help="new evidence directory under repository tmp/")
    parser.add_argument("--managed", action="store_true", help="record the managed CUDA comparison in --output")
    args = parser.parse_args()
    if args.managed and not args.output:
        parser.error("--managed requires --output")
    managed = args.check_managed or args.managed
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tests/compatibility"))
    scratch = ROOT / "tmp/bench"
    scratch.mkdir(parents=True, exist_ok=True)
    if args.output:
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / "tmp"):
            parser.error("output must be under repository tmp/")
        output.mkdir(parents=True)
    else:
        output = Path(tempfile.mkdtemp(prefix="amd-upper-", dir=scratch))

    subprocess.run(["cmake", "--preset", "dev", "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release",
                    "-DMETAFLUX_ENABLE_LTO=ON", "-DMETAFLUX_BUILD_BENCHMARKS=ON",
                    "-DMETAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION=ON",
                    "-DMETAFLUX_BUILD_CDEV_TRANSPORT=ON"], check=True)
    subprocess.run(["cmake", "--build", str(BUILD), "--parallel", "6", "--target",
                    "metaflux_amd_upper_pair", "metafluxd", "metaflux_cuda_add_copy_acceptance"], check=True)
    environment = dict(os.environ, METAFLUX_AMDGPU_NATIVE_EXECUTION="1")
    result = {
        "evidence": str(output),
        "ptx_sha256": hashlib.sha256(PTX.read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(BENCH.read_bytes()).hexdigest(),
    }
    if managed:
        result.update(managed_results(output, environment))
    else:
        runs = []
        for trial in range(3):
            command = [str(BENCH), str(PTX)] + (["--reverse"] if trial % 2 else [])
            name = f"pair-{trial}"
            run_capture(command, output, name, environment)
            runs.append(read_pairs(output / f"{name}.csv"))
        result.update(first_launches=[(output / f"pair-{trial}.log").read_text().splitlines() for trial in range(3)],
                      steady={elements: {clock: summarize(runs, elements, clock) for clock in ("wall", "cpu")}
                              for elements in SHAPES}, managed_trace=check_managed_cuda(output, environment))
    result_path = output / "result.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    if args.check or args.check_managed:
        evidence = dict(repo_status="passed", repo_passed=True, measurement_only=True,
                        evidence_path=str(result_path), result_sha256=hashlib.sha256(result_path.read_bytes()).hexdigest(),
                        steady=result["steady"])
        placement = "traced_amd_completions" if managed else "managed_trace"
        evidence[placement] = result[placement]
        sys.stdout.write(json.dumps({"repo_metadata": {"benchmark": evidence}}) + "\n")
    else:
        sys.stdout.write(result_path.read_text())


if __name__ == "__main__":
    main()
