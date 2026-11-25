"""Validate GPU midsize W4 dispatch, numerical parity and matched concurrency measurements."""
import json
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import sys
from gpu_residency_check import MATH_OPS,WEIGHT_PARTS,healthy,observed_phases,read,sha

def validate(base,root):
    data=base/'v2';ids=read(data/'identities.json')
    covered={r['path'] for r in ids['source_files']}
    for row in ids['source_files']:
        assert sha(root/row['path'])==row['sha256']==sha(data/'source'/row['path']),row['path']
    changed=subprocess.check_output(['git','diff',ids['revision'],'--name-only'],cwd=root,text=True).splitlines()
    changed+=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=root,text=True).splitlines()
    exempt={'adapters/ggml/tests/gpu_midsize_check.py','docs/performance/2026-11-10-gpu-midsize.md'}
    assert all(p in covered or p in exempt or p.startswith('.agent/') for p in changed)
    for row in ids['files']:assert sha(Path(row['path']))==row['sha256'],row['path']
    assert sha(data/'baseline.so')=='315b485c71e406f1f200c9572613ebafbe0a919c5712f36a96b26e1734a59f1d'
    control=read(data/'control/identities.json')
    assert control['revision']==ids['revision']
    assert control['baseline_module_sha256']==sha(data/'baseline.so')
    assert control['candidate_module_sha256']==sha(data/'candidate.so')
    for r in control['source_files']:
        p=data/'control/source'/r['path'];assert sha(p)==r['sha256']
        if r['path'].endswith('/matmul.c'):
            assert p.read_bytes()==subprocess.check_output(['git','show',ids['revision']+':'+r['path']],cwd=root)
        else:assert p.read_bytes()==(root/r['path']).read_bytes()
    def stress(folder):
        rows=[json.loads(x) for x in (folder/'stdout').read_text().splitlines() if x.startswith('{')]
        assert len(rows)==64 and all(r['passed'] and r['iterations']==200 for r in rows)
        assert {(r['masked'],r['keys'],r['queries']) for r in rows}=={
            (masked,k,q) for masked in (False,True) for k in (64,128,192,256,320,512,1024,4096) for q in (1,4,40,128)}
        return rows
    before=data/'diagnostic/attention-before-expanded';after=data/'diagnostic/attention-after-replay'
    varied=data/'diagnostic/attention-before-varying-values'
    for folder in (before,varied,after):
        for name,digest in read(folder/'identities.json').items():assert sha(folder/name)==digest
    failure=read(before/'execution.json')
    assert failure['returncode']==1 and not failure['timeout'] and failure['status']=='failed'
    assert not any(failure['health'][k] for k in ('repo_reset_flags_before','repo_reset_flags_after','repo_remaining_pids','repo_kfd_remaining_pids','repo_unexpected_children'))
    assert 'iteration=66 index=140928 got=-nan want=-1' in (before/'stderr').read_text()
    assert sha(before/'module.so')=='e70265b60b128a60d283a726275b565156043af55a59f46ed0d6c21c4f02a604'
    assert sha(before/'probe')==sha(after/'probe') and sha(before/'test_affine_route.c')==sha(after/'test_affine_route.c')
    assert sha(after/'module.so')==sha(data/'candidate.so')
    assert sha(after/'native.cl')==sha(root/'compute/targets/amd/rdna3/kernels/native.cl')
    healthy(read(after/'execution.json'));stress(after)
    varied_failure=read(varied/'execution.json')
    assert varied_failure['returncode']==1 and not varied_failure['timeout']
    assert not any(varied_failure['health'][k] for k in ('repo_reset_flags_before','repo_reset_flags_after','repo_remaining_pids','repo_kfd_remaining_pids','repo_unexpected_children'))
    assert 'iteration=35 index=152960 got=-nan want=0.0576171875' in (varied/'stderr').read_text()
    assert sha(varied/'module.so')==sha(before/'module.so')
    assert sha(varied/'probe')==sha(data/'metaflux_ggml_affine_parity')
    assert sha(varied/'test_affine_route.c')==sha(root/'adapters/ggml/tests/test_affine_route.c')
    expected=['shapes-baseline','shapes-candidate','parity','attention-baseline','affine-parity']
    expected += [f'logits-{s}-{r}' for s in (4,8) for r in ('baseline','candidate')]
    expected += ['logits-16-serial']+[f'logits-16-candidate-{i}' for i in range(3)]+['quality']
    for slots in (1,4,8,16):
        for pair in range(3):
            expected += [f'c{slots}-{pair}-{r}' for r in (('baseline','candidate') if pair%2==0 else ('candidate','baseline'))]
    expected += ['stability-baseline','stability-candidate']
    executions=read(data/'executions.json');assert [r['name'] for r in executions]==expected
    for record in executions:
        healthy(record);assert record==read(data/record['name']/'execution.json')
        assert record['environment']['MF_METAFLUX_ASYNC']=='0'
    shapes={}
    for variant in ('baseline','candidate'):
        rows=[json.loads(x) for x in (data/('shapes-'+variant)/'stdout').read_text().splitlines() if x.startswith('{')]
        assert len(rows)==12 and all(r['repo_kind']=='shape-benchmark' and r['passed'] for r in rows)
        assert {(r['m'],r['n'],r['k']) for r in rows}=={(m,n,k) for m in (16,31,32) for n,k in ((512,3584),(3584,3584),(18944,3584),(3584,18944))}
        for r in rows:assert len(r['seconds'])==11 and all(math.isfinite(t) and t>0 for t in r['seconds'])
        shapes[variant]=[dict(m=r['m'],n=r['n'],k=r['k'],median_seconds=statistics.median(r['seconds'])) for r in rows]
    parity=[json.loads(x) for x in (data/'parity/stdout').read_text().splitlines() if x.startswith('{')]
    exact=[r for r in parity if r['repo_kind']=='batch-serial-parity']
    assert len(exact)==18 and all(r['exact'] for r in exact)
    assert {(r['m'],r['n'],r['k']) for r in exact}=={
        *((m,256,512) for m in (2,3,4,5,8,15,16,17,31)),
        (4,256,1024),(4,8320,1024),(2,8320,256),(3,32896,256),
        (16,256,1024),(17,8320,1024),(16,8320,256),(31,32896,256)}
    assert 'OVERALL RESULT: PASS' in (data/'parity/stdout').read_text()
    affine=[json.loads(x) for x in (data/'affine-parity/stdout').read_text().splitlines() if x.startswith('{')]
    assert len(affine)==90 and all(r['passed'] for r in affine)
    attention=[r for r in affine if r.get('case')=='attention-repeated']
    assert attention==stress(data/'attention-baseline')
    norm=[r for r in affine if r.get('case')=='rmsnorm-repeated']
    assert len(norm)==12 and all(r['iterations']==1000 for r in norm)
    assert {(r['hidden'],r['rows']) for r in norm}=={(h,m) for h in (256,3584,18944) for m in (1,5,40,129)}
    weights={f'blk.{i}.{p}.weight' for i in range(28) for p in WEIGHT_PARTS}|{'output.weight'}
    def route(name,batches):
        result=read(data/name/'quality.json')
        assert set(result['repo_weights'])==weights
        assert all(v=={'gpu':batches,'cpu':0} for v in result['repo_weights'].values())
        for op,n in MATH_OPS.items():assert result['repo_ops'][op]=={'gpu':n*batches,'cpu':0},(name,op)
        assert {k:v['cpu'] for k,v in result['repo_ops'].items() if v['cpu']}=={'GET_ROWS':3*batches}
        assert 'offloaded 29/29 layers to GPU' in (data/name/'stderr').read_text()
        return result
    for sequences in (4,8):
        b=route(f'logits-{sequences}-baseline',5);c=route(f'logits-{sequences}-candidate',5)
        assert b==c and b['repo_audit_sequences']==sequences
        assert len(b['repo_nll'])==512-sequences
        bp=data/f'logits-{sequences}-baseline/logits.f32';cp=data/f'logits-{sequences}-candidate/logits.f32'
        assert bp.stat().st_size==sequences*152064*4 and sha(bp)==sha(cp)
    serial=route('logits-16-serial',20)
    assert serial['repo_audit_sequences']==16 and serial['repo_audit_serial']
    assert len(serial['repo_nll'])==496
    serial_logits=data/'logits-16-serial/logits.f32'
    assert serial_logits.stat().st_size==16*152064*4
    first=None
    for i in range(3):
        name=f'logits-16-candidate-{i}';candidate=route(name,5)
        assert candidate['repo_audit_sequences']==16 and not candidate['repo_audit_serial']
        assert candidate['repo_nll']==serial['repo_nll'] and candidate['repo_predicted_tokens']==serial['repo_predicted_tokens']
        assert sha(data/name/'logits.f32')==sha(serial_logits)
        if first is None:first=candidate
        else:assert candidate==first
    quality=route('quality',68)
    oracle=base.parent/'20261109-gpu-resident/cpu-reference-v5'
    reference=read(oracle/'quality.json');old=read(oracle/'execution.json');healthy(old)
    new=next(r for r in executions if r['name']=='quality')
    assert old['argv'][-1]=='cpu'
    for a,b in zip(old['argv'][1:4],new['argv'][1:4]):assert sha(Path(a))==sha(Path(b))
    a,b=quality['repo_nll'],reference['repo_nll']
    assert len(a)==len(b)==8687 and quality['repo_predicted_tokens']==reference['repo_predicted_tokens']
    assert all(math.isfinite(x) and x>=0 for x in a+b)
    ppl=math.exp(statistics.mean(a)-statistics.mean(b));assert ppl<=1.01,ppl
    results={};scored=0
    for slots in (1,4,8,16):
        samples={r:[] for r in ('baseline','candidate')};ratios=[]
        all_rates={r:[] for r in samples};texts={}
        for pair in range(3):
            for variant in samples:
                folder=data/f'c{slots}-{pair}-{variant}'/'requests';raw=read(folder/'resident-result.json')
                assert raw['status']=='passed' and raw['server_returncode']==0
                assert raw['threads']==1 and raw['poll']==0 and raw['slots']==slots
                assert raw['environment']['MF_METAFLUX_GPU_COMPUTE']=='1' and raw['environment']['MF_METAFLUX_ASYNC']=='0'
                assert raw['environment']['GGML_BACKEND_PATH']==str(data/(variant+'.so'))
                assert '--kv-unified' in raw['argv'] and raw['argv'][raw['argv'].index('-ngl')+1]=='99'
                assert int(raw['argv'][raw['argv'].index('-c')+1])==min(1024*slots,4096)
                groups=[g for g in raw['groups'] if not g['warmup']]
                assert len(groups)==(3 if slots==1 else 1) and all(g['status']=='passed' and g['concurrency']==slots for g in groups)
                requests=[r for g in groups for r in g['requests']];assert len(requests)==(3 if slots==1 else slots)
                scored+=len(requests)
                for request in requests:
                    t=request['timings'];p=request['payload']
                    assert request['status']=='passed' and t['predicted_n']==128 and t['prompt_n']==40 and t['cache_n']==0
                    assert p['seed']==42 and p['temperature']==0 and not request['terminal']['truncated'] and request['content']
                    assert hashlib.sha256(request['content'].encode()).hexdigest()=='1ce912421f0386b2daa13ee6131a18fba0d22c54fc7842ab567483b7e5419777'
                    assert math.isfinite(t['predicted_per_second']) and t['predicted_per_second']>0
                texts[variant]=[r['content'] for r in requests]
                all_rates[variant].extend(r['timings']['predicted_per_second'] for r in requests)
                rate=statistics.median(r['timings']['predicted_per_second'] for r in requests) if slots==1 else groups[0]['aggregate_tokens_per_second']
                assert math.isfinite(rate) and rate>0
                samples[variant].append(dict(rate=rate,first_content_seconds=statistics.median(r['first_content_seconds'] for r in requests),observations=observed_phases(folder,groups)))
            assert texts['baseline']==texts['candidate'],('generated text changed',slots,pair)
            ratios.append(samples['candidate'][-1]['rate']/samples['baseline'][-1]['rate'])
        results[slots]=dict(routes=samples,paired_ratios=ratios,paired_ratio_median=statistics.median(ratios),
            medians={r:statistics.median(x['rate'] for x in v) for r,v in samples.items()},
            all_request_decode_rates=all_rates)
    assert all(results[s]['paired_ratio_median']>=.99 for s in (1,4,8)),{
        s:results[s]['paired_ratios'] for s in (1,4,8)}
    assert results[16]['paired_ratio_median']>=1.03,results[16]['paired_ratios']
    stable=0
    for variant in ('baseline','candidate'):
        folder=data/('stability-'+variant)/'requests';raw=read(folder/'resident-result.json')
        assert raw['status']=='passed' and raw['server_returncode']==0 and raw['slots']==4
        assert raw['threads']==1 and raw['poll']==0
        assert raw['environment']['GGML_BACKEND_PATH']==str(data/(variant+'.so'))
        groups=[g for g in raw['groups'] if not g['warmup']]
        assert len(groups)==8 and all(g['status']=='passed' and len(g['requests'])==4 for g in groups)
        for g in groups:
            for request in g['requests']:
                assert request['status']=='passed' and request['timings']['predicted_n']==128 and request['timings']['prompt_n']==40
                assert request['payload']['temperature']==0 and request['payload']['seed']==42 and not request['terminal']['truncated']
                assert hashlib.sha256(request['content'].encode()).hexdigest()=='1ce912421f0386b2daa13ee6131a18fba0d22c54fc7842ab567483b7e5419777'
                stable+=1
    return dict(quality=dict(scored_tokens=8687,perplexity_ratio=ppl,exact_logits_sequences=[4,8],serial_reference_sequences=16,serial_reference_repeats=3,operator_serial_cases=18,core_math_gpu=True),
        matched_text_requests=scored,stability_text_requests=stable,attention_replay_dispatches=12800,
        attention_control_dispatches=25600,shape_measurements=shapes,performance=results)

if __name__=='__main__':
    result=validate(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parents[3])
    print(json.dumps({'repo_metadata':{'benchmark':{'repo_status':'passed','repo_passed':True,'repo_regression':False,'gpu_midsize':result}}}))
