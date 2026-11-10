"""Run one resident configuration; compare configurations with the same model, prompt and cache policy."""
import concurrent.futures,http.client,json,os,re,signal,socket,subprocess,sys,threading,time
from pathlib import Path

import argparse
parser=argparse.ArgumentParser(description="Resident MetaFlux thread/poll and concurrency benchmark with SSE and hardware observations.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--client-dir", type=Path, required=True)
parser.add_argument("--module", type=Path, required=True)
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("--corpus", type=Path, required=True)
parser.add_argument("--threads", type=int, choices=[1,2,4,8], default=8)
parser.add_argument("--poll", type=int, choices=[0,50], default=50)
parser.add_argument("--slots", type=int, choices=[1,4,8,16], default=1)
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--workload", choices=["short","long","concurrent"], default="short")
parser.add_argument("--gpu-compute", action="store_true",
    help="Use precision-preserving first/output projections and offload all layers; requires one CPU worker and poll=0.")
args=parser.parse_args()
if args.gpu_compute and (args.threads!=1 or args.poll!=0):
 parser.error("GPU-compute measurements require --threads 1 --poll 0")
if args.repetitions < 1 or (args.workload=="concurrent" and args.slots==1):parser.error("invalid workload/repetition settings")
context_size=min(1024*args.slots,4096) if args.gpu_compute else 1024*args.slots
if args.workload=="long" and context_size//args.slots<512+128:
 parser.error("the long workload needs at least 640 context tokens per slot")
OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=False)
backend="metaflux";slots=args.slots;name="resident"
client=args.client_dir.resolve();module=args.module.resolve();model=args.model.resolve()
probe=False
env=dict(os.environ,LD_LIBRARY_PATH=str(client)+os.pathsep+os.environ.get('LD_LIBRARY_PATH',''),METAFLUX_CLIENT_DIR=str(client),MF_METAFLUX_WEIGHTS='w4',MF_METAFLUX_ASYNC='0',GGML_BACKEND_PATH=str(module if backend=='metaflux' else client/'libggml-cpu.so'))
for k in ['MF_REPO_ROUTE_TRACE','MF_REPO_MEMORY_TIMING','MF_METAFLUX_ONLY']:env.pop(k,None)
env['MF_METAFLUX_GPU_COMPUTE']='1' if args.gpu_compute else '0'
if probe:env['MF_BACKEND_TRACE_OPS']='0'
with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
argv=[str(client/'llama-server'),'-m',str(model),'--host','127.0.0.1','--port',str(port),'--device','MetaFlux0' if backend=='metaflux' else 'none','-ngl',('99' if args.gpu_compute else '28') if backend=='metaflux' else '0','-t',str(args.threads),'-tb',str(args.threads),'--poll',str(args.poll),'--poll-batch',str(args.poll),'-c',str(context_size),'-np',str(slots),'-b','512','-ub','128','--no-repack','--no-webui']
if args.gpu_compute:argv.append('--kv-unified')
result=dict(name=name,backend=backend,slots=slots,threads=args.threads,poll=args.poll,argv=argv,environment={k:env[k] for k in ['GGML_BACKEND_PATH','LD_LIBRARY_PATH','MF_METAFLUX_WEIGHTS','MF_METAFLUX_ASYNC','MF_METAFLUX_GPU_COMPUTE']},groups=[])
phase='startup';stop=threading.Event();proc=None
def save():
 (OUT/(name+'-result.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
def mark(p):
 global phase
 phase=p;print(json.dumps(dict(phase=p,server=name,time=time.monotonic())),flush=True)
def device():
 for p in Path('/sys/class/kfd/kfd/topology/nodes').glob('*/properties'):
  props=dict(line.split() for line in p.read_text().splitlines())
  if props.get('gfx_target_version')=='110003':return Path('/sys/class/drm')/('renderD'+props['drm_render_minor'])/'device'
 return None
dev=device();sensors={}
if dev:
 for key in ['gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk']:
  if (dev/key).exists():sensors[key]=dev/key
 for p in dev.glob('hwmon/hwmon*/*'):
  if p.name in ['power1_input','power1_average','temp1_input','freq1_input','freq2_input','power1_cap']:sensors[p.name]=p
result['sensors']={k:str(v) for k,v in sensors.items()}
def monitor():
 with (OUT/(name+'-telemetry.jsonl')).open('x') as f:
  while not stop.is_set():
   row=dict(monotonic=time.monotonic(),phase=phase)
   for k,p in sensors.items():
    try:row[k]=p.read_text().strip()
    except OSError:row[k]=None
   if proc:
    try:
     s=(Path('/proc')/str(proc.pid)/'stat').read_text().rsplit(')',1)[1].split()
     row['process_cpu_ticks']=int(s[11])+int(s[12]);row['clock_ticks']=os.sysconf('SC_CLK_TCK')
    except (OSError,ValueError):pass
   f.write(json.dumps(row)+'\n');f.flush();stop.wait(.1)
def json_request(path,data=None):
 conn=http.client.HTTPConnection('127.0.0.1',port,timeout=15)
 try:
  conn.request('GET' if data is None else 'POST',path,body=None if data is None else json.dumps(data),headers={'Content-Type':'application/json'})
  response=conn.getresponse();body=response.read()
  if response.status!=200:raise RuntimeError((response.status,body[:500].decode(errors='replace')))
  return json.loads(body)
 finally:conn.close()
def request(label,index,prompt,count,barrier):
 payload=dict(prompt=prompt,n_predict=count,temperature=0,seed=42,ignore_eos=True,cache_prompt=False,stream=True,return_tokens=True,id_slot=index)
 conn=http.client.HTTPConnection('127.0.0.1',port,timeout=600)
 barrier.wait();start=time.monotonic();first=None;final=None;text=[];events=0
 record=dict(label=label,index=index,start=start,payload=payload)
 try:
  conn.request('POST','/completion',body=json.dumps(payload),headers={'Content-Type':'application/json'})
  resp=conn.getresponse()
  if resp.status!=200:raise RuntimeError((resp.status,resp.read()[:1000].decode(errors='replace')))
  with (OUT/f'{name}-{label}-{index}-events.jsonl').open('x') as f:
   while True:
    line=resp.readline()
    if not line:break
    if not line.startswith(b'data:'):continue
    data=line[5:].strip()
    if data==b'[DONE]':break
    event=json.loads(data);now=time.monotonic();events+=1
    f.write(json.dumps(dict(received=now,event=event),ensure_ascii=False)+'\n')
    if event.get('content'):
     if first is None:first=now
     text.append(event['content'])
    if event.get('stop'):final=event
  if not final or not final.get('timings'):raise RuntimeError('Missing terminal timing event')
  record.update(status='passed',first_content_seconds=None if first is None else first-start,elapsed_seconds=time.monotonic()-start,timings=final['timings'],terminal=final,content=''.join(text),events=events)
  if final['timings'].get('predicted_n')!=count or final.get('truncated') or final['timings'].get('cache_n',0)!=0:
   record['status']='failed';record['reason']='Token count, truncation or cache reuse mismatch'
 except Exception as ex:record.update(status='failed',error=repr(ex),elapsed_seconds=time.monotonic()-start)
 finally:conn.close()
 return record
def group(label,prompt,count=128,concurrency=1,warmup=False):
 mark(label);barrier=threading.Barrier(concurrency+1)
 with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
  tasks=[pool.submit(request,label,i,prompt,count,barrier) for i in range(concurrency)]
  started=time.monotonic();barrier.wait();requests=[f.result() for f in tasks];elapsed=time.monotonic()-started
 item=dict(label=label,concurrency=concurrency,warmup=warmup,started=started,ended=time.monotonic(),wall_seconds=elapsed,requests=requests,status='passed' if all(r['status']=='passed' for r in requests) else 'failed')
 item['aggregate_tokens_per_second']=sum(r.get('timings',{}).get('predicted_n',0) for r in requests)/elapsed
 result['groups'].append(item);save();print(json.dumps(dict(done=label,status=item['status'],aggregate_tps=item['aggregate_tokens_per_second'])),flush=True)
 if item['status']!='passed' and os.environ.get('MF_BENCH_CONTINUE_REQUEST_ERRORS')!='1':raise RuntimeError('Request group failed: '+label)

thread=threading.Thread(target=monitor,daemon=True)
started=time.monotonic()
try:
 with (OUT/(name+'-server.stdout')).open('x') as stdout,(OUT/(name+'-server.stderr')).open('x') as stderr:
  proc=subprocess.Popen(argv,env=env,stdout=stdout,stderr=stderr);thread.start()
  while True:
   if proc.poll() is not None:raise RuntimeError('Server exited before ready: '+str(proc.returncode))
   try:
    json_request('/health');break
   except (OSError,RuntimeError):
    if time.monotonic()-started>240:raise RuntimeError('Server readiness timeout')
    time.sleep(.25)
  result['startup_seconds']=time.monotonic()-started
  mark('ready');save()
  prompt=json_request('/apply-template',dict(messages=[dict(role='user',content='Explain how rotary position embeddings work in a transformer.')]))['prompt']
  result['formatted_prompt']=prompt
  corpus=args.corpus.read_text()
  tokens=json_request('/tokenize',dict(content=corpus,add_special=True,parse_special=True))['tokens']
  assert len(tokens)>=8704
  token_path=OUT/'fixed-tokens.txt'
  token_text=''.join(str(t)+'\n' for t in tokens[:8704])
  if token_path.exists():assert token_path.read_text()==token_text
  else:token_path.write_text(token_text)
  group('warmup',prompt,64,1,True)
  for r in range(args.repetitions):
   if args.workload=="long":group(f'prompt512-{r}',tokens[:512])
   elif args.workload=="concurrent":group(f'concurrency{slots}-{r}',prompt,128,slots)
   else:group(f'short-{r}',prompt)
  result['status']='passed' if all(g['status']=='passed' for g in result['groups']) else 'failed'
except Exception as ex:
 result.update(status='failed',error=repr(ex));print(json.dumps(dict(error=repr(ex))),flush=True)
finally:
 mark('shutdown')
 if proc and proc.poll() is None:
  proc.terminate()
  try:proc.wait(timeout=15)
  except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=10)
 if proc:result['server_returncode']=proc.returncode
 stop.set()
 if thread.is_alive():thread.join(timeout=2)
 result['total_seconds']=time.monotonic()-started;save()
sys.exit(0 if result.get('status')=='passed' else 1)
