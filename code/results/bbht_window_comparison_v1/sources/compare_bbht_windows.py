"""Expected BBHT calls on saved OPF traces, including finite stopping costs.

No QPU or amplitude simulation is performed here. For each remaining mark
count, compute the exact expectation over the controller's random choices.
The saved classical trace is input to resource analysis only, never an oracle.
Both schedules use the same cap, failure budget and measure/verify/exclude
policy. Production classifier and reports are not modified.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from qopf.grover import GroverEnumerator, SearchConfig
from experiments.estimate_coordinate_scale import CountResourceKernel


def windows(n, growth, policy):
    space=1<<max(1,(n-1).bit_length())
    cap=math.sqrt(space) if policy=='real' else math.ceil(math.sqrt(space))
    m=1.0 if policy=='real' else 1
    result=[]
    while m<cap:
        result.append(math.ceil(m))
        m=min(cap,growth*m) if policy=='real' else min(cap,max(m+1,math.ceil(growth*m)))
    return result,math.ceil(cap)


def success_probabilities(space, width):
    r=np.arange(space+1,dtype=float)
    theta=np.arcsin(np.sqrt(r/space))
    result=np.zeros(space+1)
    if space>1:
        result[1:-1]=.5-np.sin(4*width*theta[1:-1])/(4*width*np.sin(2*theta[1:-1]))
    result[-1]=1.
    return np.clip(result,0.,1.)


def expectation(n,growth,policy,delta=1e-3):
    space=1<<max(1,(n-1).bit_length())
    reps=GroverEnumerator(n,SearchConfig(failure_probability=delta)).repetitions
    ws,cap=windows(n,growth,policy)
    reach=np.ones(space+1);calls=np.zeros(space+1);attempts=np.zeros(space+1)
    for w in ws:
        calls+=reach*(w-1)/2
        attempts+=reach
        reach*=1-success_probabilities(space,w)
    p=success_probabilities(space,cap)
    with np.errstate(divide='ignore',invalid='ignore'):
        cap_fail=np.exp(reps*np.log1p(-p))
        cap_trials=-np.expm1(reps*np.log1p(-p))/p
    cap_trials[0]=reps
    calls+=reach*cap_trials*(cap-1)/2
    attempts+=reach*cap_trials
    premature=reach*cap_fail;premature[0]=0. # empty termination is correct
    # Enumeration cost F(k)=search(k)+(1-fail(k))*F(k-1).
    total=np.zeros(n+1);total_attempts=np.zeros(n+1);empty=np.zeros(n+1);failure=np.zeros(n+1)
    total[0]=calls[0];total_attempts[0]=attempts[0];empty[0]=calls[0]
    for k in range(1,n+1):
        survive=1-premature[k]
        total[k]=calls[k]+survive*total[k-1]
        total_attempts[k]=attempts[k]+survive*total_attempts[k-1]
        empty[k]=survive*empty[k-1]
        failure[k]=premature[k]+survive*failure[k-1]
    return dict(calls=total,attempts=total_attempts,empty=empty,failure=failure,
                search_calls=calls,search_attempts=attempts,search_failure=premature,
                repetitions=reps,cap=cap,precap_widths=ws)


def load_histograms(roots):
    hist=defaultdict(Counter);summaries={};sources=[]
    for root in roots:
        with (root/'runs.csv').open() as f:
            for row in csv.DictReader(f):
                key=(row['family'],int(row['n']),int(row['seed']))
                if key in summaries:raise ValueError(f'Duplicate trace {key}')
                summaries[key]=row
        paths=[root/'steps.csv'] if (root/'steps.csv').exists() else sorted((root/'runs').glob('*/steps.csv'))
        for path in paths:
            sha=hashlib.sha256();sha.update(path.read_bytes());sources.append({'path':str(path),'sha256':sha.hexdigest()})
            with path.open() as f:
                reader=csv.reader(f);header=next(reader);ids=[header.index(v) for v in ['family','n','seed','improvements']]
                for row in reader:
                    family,n,seed,k=(row[i] for i in ids);hist[(family,int(n),int(seed))][int(k)]+=1
    assert hist.keys()==summaries.keys()
    for key,h in hist.items():
        assert sum(h.values())==key[1]
        assert sum(k*v for k,v in h.items())==int(summaries[key]['total_improvements'])
        bq=sum(v*math.sqrt(key[1]*(k+1)) for k,v in h.items())
        assert math.isclose(bq,float(summaries[key]['query_proxy']),rel_tol=1e-12)
    return hist,summaries,sources


class RealWindowEnumerator(GroverEnumerator):
    """Original real growth, retaining the production global stopping budget."""
    def _search(self,kernel):
        if self.counters.searches>=self.search_budget:raise RuntimeError('Budget exhausted')
        self.counters.searches+=1;kernel.counters.searches+=1
        window=1.;maximum=math.sqrt(kernel.space);failed=0
        while True:
            j=int(self.rng.integers(math.ceil(window)))
            t=kernel.measure(j,self.rng)
            if kernel.verify(t):return t
            if window==maximum:
                failed+=1;kernel.counters.capped_window_failures+=1
                if failed>=self.repetitions:
                    kernel.counters.termination_returns+=1;return None
            window=min(maximum,self.config.growth*window)


def validate(trials):
    # Averaging identity checked against every j, independent of recurrence.
    max_error=0.
    for space in [4,16,128]:
        theta=np.arcsin(np.sqrt(np.arange(space+1)/space))
        for w in [1,2,3,math.ceil(math.sqrt(space))]:
            brute=np.mean(np.sin((2*np.arange(w)[:,None]+1)*theta[None,:])**2,axis=0)
            error=float(np.max(np.abs(brute-success_probabilities(space,w))))
            max_error=max(max_error,error)
    assert max_error<1e-12
    rows=[]
    for policy in ['integer','real']:
        for n,k in [(16,0),(16,1),(16,9),(128,1),(128,9)]:
            model=expectation(n,8/7,policy);values=[];checks=[];failures=0
            cls=GroverEnumerator if policy=='integer' else RealWindowEnumerator
            for seed in range(trials):
                controller=cls(n,SearchConfig(seed=seed))
                kernel=CountResourceKernel(n,k)
                found=controller.enumerate_kernel(kernel)
                failures+=len(found)!=k
                values.append(kernel.counters.phase_oracle_calls);checks.append(kernel.counters.measurements)
            for field,data,expected in [('phase_calls',values,model['calls'][k]),('attempts',checks,model['attempts'][k])]:
                mean=float(np.mean(data));sem=float(np.std(data,ddof=1)/math.sqrt(trials))
                assert abs(mean-expected)<6*sem+1e-9,(policy,n,k,field,mean,expected,sem)
                rows.append(dict(policy=policy,n=n,k=k,metric=field,expected=float(expected),sample_mean=mean,standard_error=sem,trials=trials,incomplete_enumerations=failures))
    return {'averaging_identity_max_absolute_error':max_error,'controller_monte_carlo':rows}


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',nargs='+',type=Path,default=[Path('results/baseline'),Path('results/scale_10000'),Path('results/scale_100000')])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--validation-trials',type=int,default=2000)
    args=parser.parse_args();out=args.output
    if out.exists() and any(out.iterdir()):parser.error('Choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    validation=validate(args.validation_trials);(out/'validation.json').write_text(json.dumps(validation,indent=2))
    print('Validated analytical expectations against both controllers',flush=True)
    hist,summaries,sources=load_histograms(args.inputs)
    rows=[];searchrows=[];configs=[('integer',8/7),('real',8/7),('integer',6/5),('real',6/5)]
    for n in sorted({k[1] for k in hist}):
        for policy,growth in configs:
            e=expectation(n,growth,policy)
            for key,h in hist.items():
                if key[1]!=n:continue
                ks=np.array(list(h),dtype=int);counts=np.array(list(h.values()))
                calls=float(counts@e['calls'][ks]);checks=float(counts@e['attempts'][ks]);empty=float(counts@e['empty'][ks])
                rows.append(dict(family=key[0],n=n,data_seed=key[2],policy=policy,growth=growth,
                    expected_phase_calls=calls,expected_attempts=checks,expected_phase_plus_checks=calls+checks,
                    expected_empty_phase_calls=empty,empty_fraction=empty/calls,
                    global_premature_failure_union_bound=float(counts@e['failure'][ks]),
                    classical_positions=n*n,query_proxy=float(summaries[key]['query_proxy']),
                    updates=int(summaries[key]['total_improvements']),cap=e['cap'],repetitions=e['repetitions']))
            for k in sorted({0,1,4,9,16,min(64,n),n//10,n//2,n-3}):
                searchrows.append(dict(n=n,k=k,policy=policy,growth=growth,expected_phase_calls=float(e['calls'][k]),expected_attempts=float(e['attempts'][k]),search_only_phase_calls=float(e['search_calls'][k])))
        print(f'Completed N={n}, {len(rows)} trace/configuration expectations',flush=True)
    write_csv(out/'runs.csv',rows);write_csv(out/'enumeration_grid.csv',searchrows)
    grouped=defaultdict(list)
    for r in rows:grouped[(r['family'],r['n'],r['policy'],r['growth'])].append(r)
    agg=[]
    fields=['expected_phase_calls','expected_attempts','expected_phase_plus_checks','expected_empty_phase_calls','empty_fraction','global_premature_failure_union_bound','query_proxy','updates']
    for key,group in sorted(grouped.items()):
        r=dict(family=key[0],n=key[1],policy=key[2],growth=key[3],data_seeds=len(group))
        for field in fields:
            a=np.array([x[field] for x in group]);r[field+'_mean']=float(a.mean());r[field+'_sample_sd']=float(a.std(ddof=1))
        r['classical_to_phase_ratio']=key[1]**2/r['expected_phase_calls_mean'];agg.append(r)
    write_csv(out/'aggregate.csv',agg)
    fits=[]
    for family in sorted({r['family'] for r in rows}):
        for policy,growth in configs:
            g=[r for r in agg if r['family']==family and r['policy']==policy and r['growth']==growth]
            for lower in [128,2048,10000]:
                a=[r for r in g if r['n']>=lower];x=np.log([r['n'] for r in a])
                fit=dict(family=family,policy=policy,growth=growth,min_n=lower,max_n=max(r['n'] for r in a),sizes=len(a))
                for field in ['expected_phase_calls','expected_phase_plus_checks','query_proxy']:
                    fit[field+'_exponent']=float(np.polyfit(x,np.log([r[field+'_mean'] for r in a]),1)[0])
                fits.append(fit)
    write_csv(out/'fits.csv',fits)
    meta=dict(inputs=[str(x) for x in args.inputs],trace_files=sources,profiles=len(hist),data_seeds=10,
              delta=1e-3,configs=configs,expectation_method='finite-window recurrence using ideal averaged Grover probabilities; all random outcomes integrated',
              full_large_qopf_training=False,qrams_physical=False,production_code_changed=False,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.perf_counter()-start)
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    # Analysis prose and plotting are generated separately from these saved tables.
    print(json.dumps({'elapsed_seconds':meta['elapsed_seconds'],'profiles':len(hist),'output':str(out)}),flush=True)

if __name__=='__main__':main()
