"""Recompute placement comparisons from immutable raw outputs and sensor windows."""
import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def integrate(rows, key, start, end, scale=1.0):
    points = [(r["monotonic"], float(r[key]) * scale) for r in rows]
    assert points and all(math.isfinite(v) for _, v in points)
    times = [t for t, _ in points]
    assert all(b > a for a, b in zip(times, times[1:]))
    def at(t):
        i = bisect.bisect_left(times, t)
        if i == 0:
            assert points[0][0] - t < 0.25
            return points[0][1]
        if i == len(points):
            assert t - points[-1][0] < 0.25
            return points[-1][1]
        a, b = points[i-1], points[i]
        assert b[0] - a[0] < 0.5
        return a[1] + (b[1] - a[1]) * (t-a[0]) / (b[0]-a[0])
    window = [(start, at(start))] + [(t, v) for t, v in points if start < t < end] + [(end, at(end))]
    assert len(window) >= 20 and all(0 < b[0]-a[0] < 0.5 for a, b in zip(window, window[1:]))
    total = sum((b[0]-a[0]) * (a[1]+b[1]) * 0.5 for a, b in zip(window, window[1:]))
    return dict(integral=total, mean=total/(end-start), minimum=min(v for _, v in window),
                maximum=max(v for _, v in window), samples=len(window))

def analyze_model(out, work):
    identities=json.loads((out/"identities.json").read_text())
    for path,digest in identities.items():
        assert sha(Path(path))==digest,path
    assert sha(work/"benchmark/gpu_weight_cache/weight_shim.c")==identities[str(out/"weight_shim.c")]
    assert sha(work/"benchmark/gpu_weight_cache/run_model.py")==identities[str(out/"runner.py")]
    assert identities[str(out/"candidate.so")]=="d7c83fd345b35d389e7d6d49561997b3814d8832df73ed2e355142fab8601dfa"
    executions=json.loads((out/"executions.json").read_text())
    assert [(r["mode"],r["slots"]) for r in executions]==[("fine",1),("coarse",1),("coarse",16),("fine",16)]
    groups=[];variants=[]
    for ex in executions:
        assert ex["status"]=="passed" and ex["returncode"]==0 and not ex["timeout"]
        assert not any(ex["health"][key] for key in (
            "repo_reset_flags_before","repo_reset_flags_after","repo_remaining_pids",
            "repo_kfd_remaining_pids","repo_unexpected_children"))
        folder=out/ex["name"]/"requests"
        log=(folder/"resident-server.stderr").read_text()
        packs=re.findall(r"MF_CACHE_PACK weights=(\d+) bytes=(\d+) n=(\d+) k=(\d+)",log)
        backend_counts=re.findall(r"MetaFlux backend: packed_weights=(\d+)",log)
        assert backend_counts and int(backend_counts[-1])>100
        if ex["mode"]=="coarse":
            assert "MF_CACHE_INIT coarse_flags=4" in log and "MF_CACHE_FATAL" not in log
            assert packs and int(packs[-1][0])==len(packs) and int(packs[-1][1])>1_000_000_000
            assert int(backend_counts[-1])==len(packs)
            assert int(packs[-1][1])==sum(int(n)*int(k)*9//16 for _,_,n,k in packs)
            variants.append(dict(run=ex["name"],weights=len(packs),bytes=int(packs[-1][1])))
        else:
            assert not packs
        data=json.loads((folder/"resident-result.json").read_text())
        assert data["status"]=="passed"
        assert data["environment"]["MF_METAFLUX_GPU_COMPUTE"]=="1"
        assert data["argv"][data["argv"].index("-ngl")+1]=="99"
        measured=[g for g in data["groups"] if not g["warmup"]]
        assert len(measured)==3
        rows=[json.loads(line) for line in (folder/"resident-telemetry.jsonl").read_text().splitlines()]
        for group in measured:
            assert group["status"]=="passed" and len(group["requests"])==ex["slots"]
            tokens=0
            for request in group["requests"]:
                assert request["status"]=="passed" and request["timings"]["predicted_n"]==128
                assert not request["terminal"].get("truncated")
                assert hashlib.sha256(request["content"].encode()).hexdigest()=="1ce912421f0386b2daa13ee6131a18fba0d22c54fc7842ab567483b7e5419777"
                tokens+=128
            start,end=group["started"],group["ended"]
            sensors={key:integrate(rows,key,start,end,scale) for key,scale in (
                ("power1_average",1e-6),("power1_input",1e-6),("gpu_busy_percent",1),("freq1_input",1e-6),("temp1_input",1e-3))}
            assert sensors["power1_average"]["minimum"]>0
            used=[r for r in rows if start<=r["monotonic"]<=end and "process_cpu_ticks" in r]
            cpu=(used[-1]["process_cpu_ticks"]-used[0]["process_cpu_ticks"])/used[0]["clock_ticks"]/(used[-1]["monotonic"]-used[0]["monotonic"])
            groups.append(dict(run=ex["name"],mode=ex["mode"],slots=ex["slots"],tokens=tokens,
                duration=end-start,tps=tokens/(end-start),
                decode_tps=statistics.median(r["timings"]["predicted_per_second"] for r in group["requests"]),
                sensors=sensors,cpu_cores=cpu))
    summary=[]
    for slots in (1,16):
        placements={}
        for mode in ("fine","coarse"):
            gs=[g for g in groups if (g["mode"],g["slots"])==(mode,slots)]
            assert len(gs)==3
            energy=sum(g["sensors"]["power1_average"]["integral"] for g in gs)
            tokens=sum(g["tokens"] for g in gs)
            duration=sum(g["duration"] for g in gs)
            placements[mode]=dict(tps_median=statistics.median(g["tps"] for g in gs),
                tps_range=[min(g["tps"] for g in gs),max(g["tps"] for g in gs)],
                decode_tps_median=statistics.median(g["decode_tps"] for g in gs),
                soc_watts=energy/duration,joules_per_token=energy/tokens,tokens_per_joule=tokens/energy,
                gpu_busy=statistics.mean(g["sensors"]["gpu_busy_percent"]["mean"] for g in gs),
                cpu_cores=statistics.mean(g["cpu_cores"] for g in gs))
        summary.append(dict(slots=slots,placement=placements,
            speedup=placements["coarse"]["tps_median"]/placements["fine"]["tps_median"],
            efficiency_ratio=placements["coarse"]["tokens_per_joule"]/placements["fine"]["tokens_per_joule"]))
    raw={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    return dict(summary=summary,groups=groups,variants=variants,matched_requests=102,raw_sha256=raw,
                qualification="One fresh process per placement/concurrency, three request groups each; fixed prompt only, no new PPL/logit campaign or runtime promotion.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    work = Path(__file__).resolve().parents[2]
    common = Path(subprocess.check_output(["git", "rev-parse", "--git-common-dir"], cwd=work, text=True).strip())
    root = (work / common).resolve().parent
    out = args.output or root / "tmp/bench/20261110-gpu-cache/v2"
    identities = json.loads((out / "identities.json").read_text())
    for path, digest in identities.items():
        assert sha(Path(path)) == digest, path
    module = root / "tmp/bench/20261110-peak-energy/v2/candidate.so"
    assert identities[str(module)] == "d7c83fd345b35d389e7d6d49561997b3814d8832df73ed2e355142fab8601dfa"
    for name in ("probe.c", "run.py"):
        original = next(p for p in identities if p.endswith("/gpu_weight_cache/" + name))
        assert sha(Path(__file__).with_name(name)) == identities[original]
    sequence = json.loads((out / "sequence.json").read_text())
    assert len(sequence) == 54
    runs = []
    for i, (repeat, placement, m, n, k, count) in enumerate(sequence):
        folder = out / f"{i:02d}-{placement}-m{m}-n{n}-w{count}"
        ex = json.loads((folder / "execution.json").read_text())
        assert ex["returncode"] == 0 and not ex["timeout"] and ex["repeat"] == repeat
        assert not any(ex["health"][key] for key in (
            "repo_reset_flags_before", "repo_reset_flags_after", "repo_remaining_pids",
            "repo_kfd_remaining_pids", "repo_unexpected_children"))
        event = json.loads((folder / "stdout").read_text())
        assert event["passed"] and event["exact_parity"] and event["cpu_samples"] == 66 * count
        assert event["cpu_tolerance"] == 1e-4 and event["max_normalized_error"] <= 1e-4
        assert (event["placement"], event["m"], event["n"], event["k"], event["weight_count"]) == (placement, m, n, k, count)
        assert event["region_flags"] & (4 if placement == "coarse" else 2)
        assert event["weight_bytes"] == n*k//2 + n*k//32*2
        duration = event["end"] - event["start"]
        assert duration >= 5 and event["iterations"] > 0
        rows = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
        sensors = {key: integrate(rows, key, event["start"], event["end"], scale) for key, scale in (
            ("power1_average", 1e-6), ("power1_input", 1e-6), ("freq1_input", 1e-6),
            ("temp1_input", 1e-3), ("gpu_busy_percent", 1))}
        assert 0 < sensors["power1_average"]["minimum"] <= sensors["power1_average"]["maximum"] < 200
        operations = 2*m*n*k*event["iterations"]
        runs.append(dict(name=folder.name, repeat=repeat, measurement=event, sensors=sensors,
                         milliseconds=duration/event["iterations"]*1e3,
                         tflops=operations/duration/1e12,
                         gflops_per_joule=operations/sensors["power1_average"]["integral"]/1e9))
    comparisons = []
    for m in (1, 16, 512):
        for n, k, count in ((512, 1024, 1), (512, 1024, 16), (3584, 18944, 1)):
            pair = {}
            for placement in ("fine", "coarse"):
                rs = [r for r in runs if (r["measurement"]["m"], r["measurement"]["n"],
                    r["measurement"]["weight_count"], r["measurement"]["placement"]) == (m, n, count, placement)]
                assert len(rs) == 3 and sorted(r["repeat"] for r in rs) == [0, 1, 2]
                energy = sum(r["sensors"]["power1_average"]["integral"] for r in rs)
                duration = sum(r["measurement"]["end"]-r["measurement"]["start"] for r in rs)
                ops = sum(2*m*n*k*r["measurement"]["iterations"] for r in rs)
                pair[placement] = dict(milliseconds=statistics.median(r["milliseconds"] for r in rs),
                    tflops=statistics.median(r["tflops"] for r in rs),
                    tflops_range=[min(r["tflops"] for r in rs), max(r["tflops"] for r in rs)],
                    soc_watts=energy/duration, gflops_per_joule=ops/energy/1e9,
                    gpu_busy=statistics.mean(r["sensors"]["gpu_busy_percent"]["mean"] for r in rs))
            comparisons.append(dict(m=m, n=n, k=k, weight_count=count, weight_bytes=n*k*9//16,
                placement=pair, speedup=pair["coarse"]["tflops"]/pair["fine"]["tflops"],
                efficiency_ratio=pair["coarse"]["gflops_per_joule"]/pair["fine"]["gflops_per_joule"]))
    raw_hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p.name != "results.json"}
    retained = {}
    for folder in ("v1", "diagnostic"):
        for p in sorted((out.parent / folder).rglob("*")):
            if p.is_file():
                retained[str(p.relative_to(out.parent))] = sha(p)
    diagnostic = out.parent / "diagnostic/00-fine-m512-n512-w1"
    assert json.loads((diagnostic / "execution.json").read_text())["returncode"] == 1
    assert "actual=0.492188036 reference=0.4921875" in (diagnostic / "stderr").read_text()
    for source, folder in (("probe-v1.c", "v1"), ("probe-diagnostic.c", "diagnostic")):
        ids = json.loads((out.parent / folder / "identities.json").read_text())
        original = next(p for p in ids if p.endswith("/gpu_weight_cache/probe.c"))
        saved = root / ".agent/agent_tmp/gpu-cache" / source
        assert sha(saved) == ids[original]
        retained[str(saved)] = sha(saved)
    model=analyze_model(out.parent/"model-v1",work)
    result = dict(comparisons=comparisons, runs=runs, raw_sha256=raw_hashes,model=model,
                  retained_failed_attempt_sha256=retained,
                  analyzer_sha256=sha(Path(__file__)),
                  power_scope="Reported SoC PPT includes CPU; power1_input diagnostic only.",
                  inference_limit="Placement and reuse measured with fixed-prompt model A/B; no L2 hit counters or production qualification.")
    if args.verify:
        assert json.loads((out / "results.json").read_text()) == result
        assert (work / "docs/performance/2026-11-10-gpu-weight-cache.md").is_file()
        print(json.dumps({"repo_metadata": {"benchmark": {
            "repo_status": "passed", "repo_passed": True, "repo_regression": False,
            "measurement_only": True, "runtime_promoted": False, "gpu_weight_cache": result}}}))
    else:
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(dict(operator=comparisons,model=model["summary"],variants=model["variants"]), indent=2))

if __name__ == "__main__":
    main()
