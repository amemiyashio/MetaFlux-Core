"""Compare the retained route with GPU-owned computation using real server requests."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from gpu_acceptance import execute

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as source:
        for data in iter(lambda:source.read(4*1024*1024),b""):h.update(data)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("output","client-dir","module","baseline-module","model","corpus","lock"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    worker=Path(__file__).with_name("utilization_benchmark.py").resolve()
    inputs=[args.model,args.corpus,worker,Path(__file__).resolve(),
        *sorted(args.client_dir.glob("*.so*")),args.client_dir.joinpath("llama-server")]
    for path in sorted(args.model.parent.glob("*.gguf")):
        if path not in inputs:inputs.append(path)
    for name,path in (("candidate.so",args.module),("baseline.so",args.baseline_module)):
        shutil.copy2(path,out.joinpath(name));inputs.append(out.joinpath(name))
    out.joinpath("identities.json").write_text(json.dumps({
        "files":[{"path":str(p.resolve()),"sha256":digest(p),"bytes":p.stat().st_size} for p in inputs]},
        indent=2)+"\n")
    records=[]
    configurations=[("baseline-short",False,"short",1),("gpu-short",True,"short",1),
        ("gpu-long",True,"long",1),("gpu-concurrent",True,"concurrent",4)]
    with args.lock.open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name,gpu,workload,slots in configurations:
            argv=[sys.executable,"-B",str(worker),"--output",str(out.joinpath(name)),
                "--client-dir",str(args.client_dir.resolve()),"--module",str(out.joinpath("candidate.so" if gpu else "baseline.so")),
                "--model",str(args.model.resolve()),"--corpus",str(args.corpus.resolve()),
                "--threads","1" if gpu else "8","--poll","0" if gpu else "50",
                "--slots",str(slots),"--repetitions","3","--workload",workload]
            if gpu:argv.append("--gpu-compute")
            print(json.dumps({"started":name}),flush=True)
            with out.joinpath(name+".stdout").open("x") as stdout,out.joinpath(name+".stderr").open("x") as stderr:
                started=time.monotonic()
                rc,timed,health=execute(argv,cwd=Path.cwd(),env=dict(os.environ),stdout=stdout,stderr=stderr,timeout=1200)
            healthy=not any(health[key] for key in ("repo_reset_flags_before","repo_reset_flags_after",
                "repo_remaining_pids","repo_kfd_remaining_pids","repo_unexpected_children"))
            record=dict(name=name,argv=argv,returncode=rc,timeout=timed,health=health,
                wall_seconds=time.monotonic()-started,status="passed" if rc==0 and not timed and healthy else "failed")
            records.append(record)
            out.joinpath("executions.json").write_text(json.dumps(records,indent=2)+"\n")
            print(json.dumps(record),flush=True)
            if record["status"]!="passed":return 1
    return 0

if __name__=="__main__":sys.exit(main())
