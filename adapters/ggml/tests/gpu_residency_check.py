"""Validate raw quality, operator routing and real-request GPU measurements."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

GPU_QUALITY="gpu-quality-v8"
CONCURRENT_AUDIT="gpu-concurrent-audit-v8"
CPU_REFERENCE="cpu-reference-v5"
PARITY="affine-v7"
MATH_OPS={"ADD":140,"MUL":57,"MUL_MAT":197,"RMS_NORM":57,
          "ROPE":56,"GLU":28,"FLASH_ATTN_EXT":28,"SET_ROWS":56}
WEIGHT_PARTS=("attn_q","attn_k","attn_v","attn_output","ffn_gate","ffn_up","ffn_down")

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda:source.read(4*1024*1024),b""):h.update(data)
    return h.hexdigest()

def read(path):return json.loads(path.read_text())

def healthy(record):
    assert record["status"]=="passed" and record["returncode"]==0 and not record["timeout"]
    health=record["health"]
    assert not any(health[k] for k in ("repo_reset_flags_before","repo_reset_flags_after",
        "repo_remaining_pids","repo_kfd_remaining_pids","repo_unexpected_children"))
    assert health["repo_device"]=="/dev/dri/renderD128"

def quality(base):
    for name in (GPU_QUALITY,CPU_REFERENCE,PARITY,CONCURRENT_AUDIT):healthy(read(base.joinpath(name,"execution.json")))
    candidate=read(base.joinpath(GPU_QUALITY,"quality.json"))
    reference=read(base.joinpath(CPU_REFERENCE,"quality.json"))
    assert candidate["repo_predicted_tokens"]==reference["repo_predicted_tokens"]
    a,b=candidate["repo_nll"],reference["repo_nll"]
    assert len(a)==len(b)==17*511 and len(a)>=8192
    assert all(math.isfinite(x) and x>=0 for x in a+b)
    ratio=math.exp(statistics.mean(a)-statistics.mean(b))
    assert ratio<=1.01,("perplexity regression",ratio)
    expected={f"blk.{layer}.{part}.weight" for layer in range(28) for part in WEIGHT_PARTS}|{"output.weight"}
    weights=candidate["repo_weights"]
    assert set(weights)==expected
    assert all(v=={"gpu":68,"cpu":0} for v in weights.values())
    ops=candidate["repo_ops"]
    for name,count in MATH_OPS.items():assert ops[name]=={"gpu":count*68,"cpu":0},(name,ops[name])
    cpu_ops={name:value["cpu"] for name,value in ops.items() if value["cpu"]}
    assert cpu_ops=={"GET_ROWS":204},cpu_ops
    gathers=candidate["repo_cpu_gathers"]
    assert set(gathers)=={"embd <- token_embd.weight","node_945 <- node_944","node_946 <- l_out-26"}
    assert all(v["cpu"]==68 for v in gathers.values())
    assert sum(v["cpu"] for v in gathers.values())==204
    assert all(v["gpu"]==0 for v in gathers.values())
    # The unmodified client must confirm complete layer/weight placement.
    log=base.joinpath(GPU_QUALITY,"stderr").read_text()
    assert "offloaded 29/29 layers to GPU" in log
    assert "output.weight' (q6_K) cannot be used" not in log
    rows=[json.loads(line) for line in base.joinpath(PARITY,"stdout").read_text().splitlines() if line.startswith("{")]
    assert len(rows)==14 and all(row["passed"] for row in rows)
    assert rows[0]["case"]=="allocation-above-4GiB"
    assert rows[1]["case"]=="broadcast-rope-kv" and rows[1]["rope_max_error"]<=1e-4
    assert all(row["roundtrip_max"]==0 and row["worst_error"]<=1e-4 for row in rows[2:])
    concurrent=read(base.joinpath(CONCURRENT_AUDIT,"quality.json"))
    assert concurrent["repo_audit_sequences"]==4
    assert set(concurrent["repo_weights"])==expected
    assert all(v=={"gpu":5,"cpu":0} for v in concurrent["repo_weights"].values())
    for name,count in MATH_OPS.items():
        assert concurrent["repo_ops"][name]=={"gpu":count*5,"cpu":0},(name,concurrent["repo_ops"][name])
    assert {k:v["cpu"] for k,v in concurrent["repo_ops"].items() if v["cpu"]}=={"GET_ROWS":15}
    return dict(scored_tokens=len(a),cpu_perplexity=math.exp(statistics.mean(b)),
        gpu_perplexity=math.exp(statistics.mean(a)),perplexity_ratio=ratio,
        gpu_matrix_weights=len(weights),operator_counts=ops,cpu_gathers=gathers,
        parity_cases=len(rows),concurrent_route=concurrent["repo_ops"])

def observed_phases(folder,groups):
    samples=[json.loads(line) for line in folder.joinpath("resident-telemetry.jsonl").read_text().splitlines()]
    selected=[row for row in samples if any(g["started"]<=row["monotonic"]<=g["ended"] for g in groups)]
    busy=[float(row["gpu_busy_percent"]) for row in selected if row.get("gpu_busy_percent") is not None]
    assert busy
    cpu=[]
    for group in groups:
        rows=[row for row in selected if group["started"]<=row["monotonic"]<=group["ended"] and "process_cpu_ticks" in row]
        assert len(rows)>1
        first,last=rows[0],rows[-1]
        cpu.append((last["process_cpu_ticks"]-first["process_cpu_ticks"])/last["clock_ticks"]/(last["monotonic"]-first["monotonic"]))
    clocks=[float(row["freq1_input"])*1e-6 for row in selected if row.get("freq1_input") is not None]
    return dict(gpu_busy_mean_percent=statistics.mean(busy),gpu_busy_p95_percent=sorted(busy)[int(.95*(len(busy)-1))],
        cpu_process_cores_mean=statistics.mean(cpu),gpu_clock_mean_mhz=statistics.mean(clocks) if clocks else None,
        sample_count=len(selected))

def measurements(base):
    folder=base.joinpath("measurements")
    executions=read(folder.joinpath("executions.json"))
    names=["baseline-short","gpu-short","gpu-long","gpu-concurrent"]
    assert [x["name"] for x in executions]==names
    for execution in executions:healthy(execution)
    result={}
    for name in names:
        path=folder.joinpath(name);raw=read(path.joinpath("resident-result.json"))
        assert raw["status"]=="passed" and raw["server_returncode"]==0
        gpu=name.startswith("gpu-")
        assert raw["threads"]==(1 if gpu else 8) and raw["poll"]==(0 if gpu else 50)
        assert raw["environment"]["MF_METAFLUX_GPU_COMPUTE"]==("1" if gpu else "0")
        argv=raw["argv"];assert argv[argv.index("-ngl")+1]==("99" if gpu else "28")
        assert ("--kv-unified" in argv)==gpu
        assert raw["environment"]["MF_METAFLUX_ASYNC"]=="0"
        groups=[g for g in raw["groups"] if not g["warmup"]]
        assert len(groups)==3 and all(g["status"]=="passed" for g in groups)
        requests=[r for g in groups for r in g["requests"]]
        assert len(requests)==(12 if name=="gpu-concurrent" else 3)
        for request in requests:
            timing=request["timings"]
            assert request["status"]=="passed" and timing["predicted_n"]==128 and timing["cache_n"]==0
            assert timing["prompt_n"]==(512 if name=="gpu-long" else 40)
            assert request["payload"]["seed"]==42 and request["payload"]["temperature"]==0
            assert not request["terminal"]["truncated"] and request["content"]
            assert timing["predicted_per_second"]>0
        if name=="gpu-short":
            assert len({r["content"] for r in requests})==1,"single-stream generation changed across repeated identical requests"
        result[name]=dict(decode_tokens_per_second_median=statistics.median(r["timings"]["predicted_per_second"] for r in requests),
            request_aggregate_tokens_per_second_median=statistics.median(g["aggregate_tokens_per_second"] for g in groups),
            first_content_seconds_median=statistics.median(r["first_content_seconds"] for r in requests),
            observations=observed_phases(path,groups))
    result["single_stream_speedup"]=result["gpu-short"]["decode_tokens_per_second_median"]/result["baseline-short"]["decode_tokens_per_second_median"]
    assert result["single_stream_speedup"]>=1,"GPU route regressed against the retained actual serving baseline"
    assert result["gpu-short"]["observations"]["cpu_process_cores_mean"]<result["baseline-short"]["observations"]["cpu_process_cores_mean"]
    return result

def verify_inputs(base,root):
    identity=read(base.joinpath(GPU_QUALITY,"identities.json"))
    covered={item["path"] for item in identity["source_files"]}
    for item in identity["source_files"]:assert sha(root.joinpath(item["path"]))==item["sha256"],item["path"]
    changed=subprocess.check_output(["git","diff",identity["revision"],"--name-only"],cwd=root,text=True).splitlines()
    untracked=subprocess.check_output(["git","ls-files","--others","--exclude-standard"],cwd=root,text=True).splitlines()
    exempt={"adapters/ggml/tests/gpu_residency_check.py","docs/performance/2026-11-09-gpu-residency.md"}
    assert all(p in covered or p in exempt or p.startswith(".agent/") for p in set(changed+untracked))
    for name in (GPU_QUALITY,PARITY,CONCURRENT_AUDIT):
        ids=read(base.joinpath(name,"identities.json"))
        for path,digest in ids["binaries"].items():assert sha(Path(path))==digest,path
    assert sha(base.joinpath(GPU_QUALITY,"libggml-metaflux.so"))==sha(base.joinpath(PARITY,"libggml-metaflux.so"))
    assert sha(base.joinpath(GPU_QUALITY,"libggml-metaflux.so"))==sha(base.joinpath("measurements","candidate.so"))
    for item in read(base.joinpath("measurements","identities.json"))["files"]:
        assert sha(Path(item["path"]))==item["sha256"],item["path"]
    # The model oracle is a real process on identical tokens/corpus/model, not a
    # reusable reference inferred only from its filename.
    ref=read(base.joinpath(CPU_REFERENCE,"execution.json"))
    cand=read(base.joinpath(GPU_QUALITY,"execution.json"))
    assert ref["argv"][1:4]==cand["argv"][1:4]
    assert ref["argv"][-1]=="cpu" and cand["argv"][-1]=="metaflux"
    ref_ids=read(base.joinpath(CPU_REFERENCE,"identities.json"))
    probe_sha=next(value for key,value in ref_ids["binaries"].items() if key.endswith("/metaflux_gpu_residency"))
    assert sha(base.joinpath(CPU_REFERENCE,"metaflux_gpu_residency"))==probe_sha

def validate(base,root):
    verify_inputs(base,root)
    return dict(quality=quality(base),performance=measurements(base))

if __name__=="__main__":
    base=Path(sys.argv[1]).resolve()
    root=Path(__file__).resolve().parents[3]
    results=validate(base,root)
    print(json.dumps({"repo_metadata":{"benchmark":{"repo_status":"passed","repo_passed":True,
        "repo_regression":False,"gpu_residency":results},"hardware":{
        "target":"gfx1103","metric_scope":"actual model requests; host-visible GPU busy and process CPU observations",
        "peak_utilization_claim":False}}},ensure_ascii=False))
