"""Validate GPU attention host-work removal and matched concurrency measurements."""
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from gpu_residency_check import MATH_OPS,WEIGHT_PARTS,healthy,observed_phases,read,sha

def validate(base,root):
    data=base/'v1';ids=read(data/'identities.json')
    covered={r['path'] for r in ids['source_files']}
    for row in ids['source_files']:
        assert sha(root/row['path'])==row['sha256']==sha(data/'source'/row['path']),row['path']
    changed=subprocess.check_output(['git','diff',ids['revision'],'--name-only'],cwd=root,text=True).splitlines()
    changed+=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=root,text=True).splitlines()
    exempt={'adapters/ggml/tests/gpu_saturation_check.py','docs/performance/2026-11-10-gpu-saturation.md'}
    assert all(p in covered or p in exempt or p.startswith('.agent/') for p in changed)
    for row in ids['files']:assert sha(Path(row['path']))==row['sha256'],row['path']
    assert sha(data/'baseline.so')=='bf4ab9853fb2b4c173080785dff8409e07bd2fe32417700666a899e1dedaa214'
    expected=['audit-unset','audit-zero','audit-budget','parity','affine-parity']
    expected += [f'logits-{s}-{r}' for s in (4,8,16) for r in ('baseline','candidate')]
    expected += ['quality']
    for slots in (1,4,8,16):
        for pair in range(3):
            expected += [f'c{slots}-{pair}-{r}' for r in (('baseline','candidate') if pair%2==0 else ('candidate','baseline'))]
    executions=read(data/'executions.json');assert [r['name'] for r in executions]==expected
    for record in executions:
        healthy(record);assert record==read(data/record['name']/'execution.json')
        assert record['environment']['MF_METAFLUX_ASYNC']=='0'
    before=read(base/'audit-before/results.json');after=read(base/'audit-after/results.json')
    assert [r['case'] for r in before]==[r['case'] for r in after]==['unset','zero','budget']
    assert all(r['returncode']==-11 for r in before) and all(r['returncode']==0 for r in after)
    for case in ('unset','zero','budget'):
        assert f'attention audit {case}: PASS' in (data/('audit-'+case)/'stdout').read_text()
    assert 'OVERALL RESULT: PASS' in (data/'parity/stdout').read_text()
    affine=[json.loads(x) for x in (data/'affine-parity/stdout').read_text().splitlines() if x.startswith('{')]
    assert len(affine)==26 and all(r['passed'] for r in affine)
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
    for sequences in (4,8,16):
        b=route(f'logits-{sequences}-baseline',5);c=route(f'logits-{sequences}-candidate',5)
        assert b==c and b['repo_audit_sequences']==sequences
        assert len(b['repo_nll'])==512-sequences
        bp=data/f'logits-{sequences}-baseline/logits.f32';cp=data/f'logits-{sequences}-candidate/logits.f32'
        assert bp.stat().st_size==sequences*152064*4 and sha(bp)==sha(cp)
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
    assert results[1]['paired_ratio_median']>=.99 and results[4]['paired_ratio_median']>=.99
    assert max(results[s]['paired_ratio_median'] for s in (4,8,16))>=1.03
    return dict(quality=dict(scored_tokens=8687,perplexity_ratio=ppl,exact_logits_sequences=[4,8,16],core_math_gpu=True),
        matched_text_requests=scored,performance=results)

if __name__=='__main__':
    result=validate(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parents[3])
    print(json.dumps({'repo_metadata':{'benchmark':{'repo_status':'passed','repo_passed':True,'repo_regression':False,'gpu_saturation':result}}}))
