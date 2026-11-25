"""Validate frozen small-batch GPU measurements against the accepted GPU route."""
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from gpu_residency_check import MATH_OPS, WEIGHT_PARTS, healthy, observed_phases, read, sha

def validate(base,root):
    data=base.joinpath("v4")
    ids=read(data.joinpath("identities.json"))
    covered={row["path"] for row in ids["source_files"]}
    for row in ids["source_files"]:
        assert sha(root.joinpath(row["path"]))==row["sha256"],row["path"]
        assert sha(data.joinpath("source",row["path"]))==row["sha256"]
    changed=subprocess.check_output(["git","diff",ids["revision"],"--name-only"],cwd=root,text=True).splitlines()
    untracked=subprocess.check_output(["git","ls-files","--others","--exclude-standard"],cwd=root,text=True).splitlines()
    exempt={"adapters/ggml/tests/gpu_batch_check.py","docs/performance/2026-11-10-gpu-batch.md"}
    assert all(p in covered or p in exempt or p.startswith(".agent/") for p in set(changed+untracked))
    for row in ids["files"]:assert sha(Path(row["path"]))==row["sha256"],row["path"]
    assert sha(data.joinpath("baseline.so"))=="4a9760d4aa1f14020bd81d7e644a33e025e3b0d02d36b8fba9b9d3c41e3eb74d"
    executions=read(data.joinpath("executions.json"))
    expected=["parity","affine-parity","baseline-audit","candidate-audit","candidate-audit-repeat1","candidate-audit-repeat2","quality"]
    for workload in ("short","concurrent"):
        for pair in range(3):
            expected.extend(f"{workload}-{pair}-{route}" for route in
                (("baseline","candidate") if pair%2==0 else ("candidate","baseline")))
    expected.extend(("stability-baseline","stability-candidate"))
    assert [r["name"] for r in executions]==expected
    for record in executions:
        healthy(record)
        assert record==read(data.joinpath(record["name"],"execution.json"))
    rows=[json.loads(line) for line in data.joinpath("parity/stdout").read_text().splitlines() if line.startswith("{")]
    exact=[r for r in rows if r["repo_kind"]=="batch-serial-parity"]
    assert len(exact)==10 and all(r["exact"] for r in exact)
    assert {(r["m"],r["n"],r["k"]) for r in exact}=={
        *((m,256,512) for m in (2,3,4,5,8,15)),(4,256,1024),(4,8320,1024),(2,8320,256),(3,32896,256)}
    assert "OVERALL RESULT: PASS" in data.joinpath("parity/stdout").read_text()
    affine=[json.loads(line) for line in data.joinpath("affine-parity/stdout").read_text().splitlines() if line.startswith("{")]
    norm=[r for r in affine if r.get("case")=="rmsnorm-repeated"]
    assert len(norm)==12 and all(r["passed"] and r["iterations"]==1000 for r in norm)
    assert {(r["hidden"],r["rows"]) for r in norm}=={(h,m) for h in (256,3584,18944) for m in (1,5,40,129)}
    assert all(r["passed"] for r in affine)
    quality=read(data.joinpath("quality/quality.json"))
    baseline=read(data.joinpath("baseline-audit/quality.json"))
    concurrent=read(data.joinpath("candidate-audit/quality.json"))
    weights={f"blk.{i}.{p}.weight" for i in range(28) for p in WEIGHT_PARTS}|{"output.weight"}
    for name,result,batches in (("quality",quality,68),("baseline-audit",baseline,5),("candidate-audit",concurrent,5)):
        assert set(result["repo_weights"])==weights
        assert all(v=={"gpu":batches,"cpu":0} for v in result["repo_weights"].values())
        for op,count in MATH_OPS.items():assert result["repo_ops"][op]=={"gpu":count*batches,"cpu":0}
        assert {k:v["cpu"] for k,v in result["repo_ops"].items() if v["cpu"]}=={"GET_ROWS":3*batches}
        assert "offloaded 29/29 layers to GPU" in data.joinpath(name,"stderr").read_text()
    assert baseline["repo_nll"]==concurrent["repo_nll"]
    logits=data.joinpath("baseline-audit/logits.f32")
    assert logits.stat().st_size==4*152064*4
    assert sha(logits)==sha(data.joinpath("candidate-audit/logits.f32"))
    for name in ("candidate-audit-repeat1","candidate-audit-repeat2"):
        assert read(data.joinpath(name,"quality.json"))==concurrent
        assert sha(logits)==sha(data.joinpath(name,"logits.f32"))
    oracle=base.parent.joinpath("20261109-gpu-resident/cpu-reference-v5")
    reference=read(oracle.joinpath("quality.json"));record=read(oracle.joinpath("execution.json"))
    healthy(record);assert record["argv"][-1]=="cpu"
    quality_execution=next(r for r in executions if r["name"]=="quality")
    for old,new in zip(record["argv"][1:4],quality_execution["argv"][1:4]):
        assert sha(Path(old))==sha(Path(new))
    a,b=quality["repo_nll"],reference["repo_nll"]
    assert len(a)==len(b)==8687 and quality["repo_predicted_tokens"]==reference["repo_predicted_tokens"]
    assert all(math.isfinite(x) and x>=0 for x in a+b)
    ppl_ratio=math.exp(statistics.mean(a)-statistics.mean(b))
    assert ppl_ratio<=1.01
    results={};texts={}
    for workload in ("concurrent","short"):
        pairs=[];routes={name:[] for name in ("baseline","candidate")}
        request_rates={name:[] for name in routes}
        for pair in range(3):
            rates={}
            for route in routes:
                path=data.joinpath(f"{workload}-{pair}-{route}","requests")
                result=read(path.joinpath("resident-result.json"))
                assert result["status"]=="passed" and result["server_returncode"]==0
                assert result["threads"]==1 and result["poll"]==0
                assert result["environment"]["MF_METAFLUX_GPU_COMPUTE"]=="1"
                assert result["environment"]["MF_METAFLUX_ASYNC"]=="0"
                assert "--kv-unified" in result["argv"]
                assert result["argv"][result["argv"].index("-ngl")+1]=="99"
                groups=[g for g in result["groups"] if not g["warmup"]]
                assert len(groups)==(1 if workload=="concurrent" else 3) and all(g["status"]=="passed" for g in groups)
                requests=[r for g in groups for r in g["requests"]]
                assert len(requests)==(4 if workload=="concurrent" else 3)
                for request in requests:
                    t=request["timings"]
                    assert request["status"]=="passed" and t["predicted_n"]==128 and t["cache_n"]==0 and t["prompt_n"]==40
                    assert request["payload"]["seed"]==42 and request["payload"]["temperature"]==0
                    assert not request["terminal"]["truncated"] and request["content"]
                    assert math.isfinite(t["predicted_per_second"]) and t["predicted_per_second"]>0
                texts[workload,pair,route]=[r["content"] for r in requests]
                request_rates[route].extend(r["timings"]["predicted_per_second"] for r in requests)
                rate=groups[0]["aggregate_tokens_per_second"] if workload=="concurrent" else statistics.median(r["timings"]["predicted_per_second"] for r in requests)
                assert math.isfinite(rate) and rate>0
                rates[route]=rate
                routes[route].append(dict(rate=rate,first_content_seconds=statistics.median(r["first_content_seconds"] for r in requests),
                    observations=observed_phases(path,groups)))
            assert texts[workload,pair,"baseline"]==texts[workload,pair,"candidate"],("generated text changed",workload,pair)
            pairs.append(rates["candidate"]/rates["baseline"])
        results[workload]=dict(routes=routes,paired_ratios=pairs,paired_ratio_median=statistics.median(pairs),
            medians={r:statistics.median(x["rate"] for x in samples) for r,samples in routes.items()},
            all_request_decode_rates=request_rates,
            all_request_decode_median_ratio=statistics.median(request_rates["candidate"])/statistics.median(request_rates["baseline"]))
    expected_text=texts["short",0,"baseline"][0]
    for values in texts.values():assert all(text==expected_text for text in values)
    for route in ("baseline","candidate"):
        result=read(data.joinpath("stability-"+route,"requests/resident-result.json"))
        assert result["status"]=="passed" and result["server_returncode"]==0
        assert result["threads"]==1 and result["poll"]==0 and result["slots"]==1
        assert result["environment"]["MF_METAFLUX_GPU_COMPUTE"]=="1"
        assert result["environment"]["MF_METAFLUX_ASYNC"]=="0" and "--kv-unified" in result["argv"]
        groups=[g for g in result["groups"] if not g["warmup"]]
        assert len(groups)==16
        for group in groups:
            assert group["status"]=="passed" and len(group["requests"])==1
            request=group["requests"][0];timing=request["timings"]
            assert request["status"]=="passed" and request["content"]==expected_text
            assert timing["predicted_n"]==128 and timing["prompt_n"]==40 and timing["cache_n"]==0
            assert request["payload"]["temperature"]==0 and request["payload"]["seed"]==42
            assert not request["terminal"]["truncated"]
    assert results["concurrent"]["paired_ratio_median"]>=1.03,results["concurrent"]
    assert results["short"]["paired_ratio_median"]>=.99,results["short"]
    return dict(quality=dict(scored_tokens=8687,perplexity_ratio=ppl_ratio,concurrent_logits_exact=True,
        concurrent_logits=4*152064,serial_parity_cases=len(exact),norm_dispatches=12000,
        additional_stability_requests_per_route=16),performance=results)

if __name__=="__main__":
    result=validate(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parents[3])
    print(json.dumps({"repo_metadata":{"benchmark":{"repo_status":"passed","repo_passed":True,
        "repo_regression":False,"gpu_batch":result}}}))
