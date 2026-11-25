"""Fresh model A/B: identical delivered binary with optional weight interposer."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shim",type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve();work=Path(__file__).resolve().parents[2]
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(work/"adapters/ggml/tests"))
    from gpu_acceptance import execute
    client=root/"tmp/bench/20261109-system-baseline/inputs/client"
    model=root/"benchmark/models/qwen2.5-7b/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    for name,source in [
        ("candidate.so",root/"tmp/bench/20261110-peak-energy/v2/candidate.so"),
        ("weight-shim.so",args.shim),
        ("weight_shim.c",Path(__file__).with_name("weight_shim.c")),
        ("runner.py",Path(__file__)),
        ("utilization_benchmark.py",work/"adapters/ggml/tests/utilization_benchmark.py"),
        ("serving_corpus.txt",work/"adapters/ggml/tests/serving_corpus.txt")]:
        shutil.copy2(source,out/name)
    files=[p for p in out.iterdir() if p.is_file()]+[client/"llama-server",*sorted(client.glob("*.so*")),
           *sorted(model.parent.glob("*.gguf")),work/"adapters/ggml/tests/gpu_acceptance.py"]
    (out/"identities.json").write_text(json.dumps({str(p):sha(p) for p in files},indent=2)+"\n")
    records=[]
    with (root/".agent/agent_tmp/locks/gpu-gfx1103.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for index,(mode,slots) in enumerate((("fine",1),("coarse",1),("coarse",16),("fine",16))):
            name=f"run{index}-{mode}-c{slots}";folder=out/name;folder.mkdir()
            env=dict(os.environ,MF_ATTN_AUDIT="0",MF_METAFLUX_GPU_COMPUTE="1",
                     MF_METAFLUX_WEIGHTS="w4",MF_METAFLUX_ASYNC="0",
                     LD_LIBRARY_PATH=str(client)+os.pathsep+os.environ.get("LD_LIBRARY_PATH",""))
            env.pop("LD_PRELOAD",None);env.pop("MF_CACHE_MODULE",None)
            if mode=="coarse":
                env["LD_PRELOAD"]=str(out/"weight-shim.so")
                env["MF_CACHE_MODULE"]=str(out/"candidate.so")
            argv=[sys.executable,"-B",str(out/"utilization_benchmark.py"),"--output",str(folder/"requests"),
                  "--client-dir",str(client),"--module",str(out/"candidate.so"),"--model",str(model),
                  "--corpus",str(out/"serving_corpus.txt"),"--threads","1","--poll","0",
                  "--slots",str(slots),"--repetitions","3","--workload",
                  "short" if slots==1 else "concurrent","--gpu-compute"]
            print(json.dumps(dict(started=name)),flush=True)
            started=time.monotonic()
            with (folder/"stdout").open("x") as stdout,(folder/"stderr").open("x") as stderr:
                rc,timed,health=execute(argv,cwd=work,env=env,stdout=stdout,stderr=stderr,timeout=900)
            good=not any(health[k] for k in ("repo_reset_flags_before","repo_reset_flags_after",
                "repo_remaining_pids","repo_kfd_remaining_pids","repo_unexpected_children"))
            record=dict(name=name,mode=mode,slots=slots,argv=argv,returncode=rc,timeout=timed,health=health,
                environment={k:v for k,v in env.items() if k.startswith("MF_") or k=="LD_PRELOAD"},
                wall_seconds=time.monotonic()-started,status="passed" if rc==0 and not timed and good else "failed")
            records.append(record)
            (folder/"execution.json").write_text(json.dumps(record,indent=2)+"\n")
            (out/"executions.json").write_text(json.dumps(records,indent=2)+"\n")
            assert record["status"]=="passed",name
            data=json.loads((folder/"requests/resident-result.json").read_text())
            for group in data["groups"]:
                if group["warmup"]:continue
                for request in group["requests"]:
                    assert hashlib.sha256(request["content"].encode()).hexdigest()=="1ce912421f0386b2daa13ee6131a18fba0d22c54fc7842ab567483b7e5419777",name
            log=(folder/"requests/resident-server.stderr").read_text()
            packs=re.findall(r"MF_CACHE_PACK weights=(\d+) bytes=(\d+) n=(\d+) k=(\d+)",log)
            if mode=="coarse":
                assert "MF_CACHE_INIT coarse_flags=4" in log and "MF_CACHE_FATAL" not in log
                assert packs and int(packs[-1][0])>100 and int(packs[-1][1])>1_000_000_000
            else:
                assert not packs
            print(json.dumps(dict(finished=name,status=record["status"],seconds=record["wall_seconds"])),flush=True)

if __name__=="__main__":
    main()
