"""Validate the completed million-point campaign and extend scaling evidence.

Classical GPU profiles are observed; phase calls remain ideal-controller
expectations. No new training, quantum circuits, or hardware timings inferred.
"""
from pathlib import Path
from collections import defaultdict
import argparse,csv,hashlib,json,math
import numpy as np
from .opf_profile import make_dataset


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,default=Path('results/one_million_30'));p.add_argument('--output',type=Path,default=Path('results/scaling_to_1000000'));a=p.parse_args()
    if a.output.exists():p.error('Choose a fresh output directory')
    a.output.mkdir(parents=True)
    status=json.loads((a.campaign/'campaign_status.json').read_text());assert status['complete']
    meta=json.loads((a.campaign/'metadata.json').read_text());assert meta['configuration']['n']==1000000
    assert meta['configuration']['failure_probability']==1e-3
    assert meta['configuration']['numpy']==np.__version__
    assert set(meta['configuration']['seeds'])==set(range(10))
    for f,h in meta['configuration']['source_sha256'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,(f,'changed source')
    input_rows=list(csv.DictReader((a.campaign/'runs.csv').open()));assert len(input_rows)==60
    keys={(r['family'],int(r['seed']),r['growth']) for r in input_rows};assert len(keys)==60
    checks=[];new=[]
    for folder in sorted((a.campaign/'runs').iterdir()):
        s=json.loads((folder/'summary.json').read_text());n=s['n'];assert s['complete'] and n==1000000
        trace=np.load(folder/'trace.npy',mmap_mode='r');assert trace.shape==(n,2)
        np.testing.assert_array_equal(np.sort(trace[:,0]),np.arange(n));ks=trace[:,1];assert ks.min()>=0 and ks.max()<n
        assert int(ks.sum())==s['total_improvements']
        proxy=float(np.sqrt(float(n)*(ks+1)).sum());assert math.isclose(proxy,s['query_proxy'],rel_tol=1e-12)
        points,truth,roots=make_dataset(n,s['family'],s['seed']);np.testing.assert_array_equal(roots,s['prototypes'])
        rank=np.empty(n,dtype=np.int64);rank[trace[:,0]]=np.arange(n)
        with np.load(folder/'forest.npz') as f:
            cost=f['costs'];pred=f['predecessors'];label=f['labels'];counts=f['update_counts']
            assert all(x.shape==(n,) for x in [cost,pred,label,counts]);assert np.isfinite(cost).all();assert int(counts.sum())==s['total_improvements']
            mask=pred>=0;assert mask.sum()==n-len(roots)
            np.testing.assert_array_equal(np.flatnonzero(~mask),np.sort(roots));assert (pred[mask]<n).all()
            assert (rank[pred[mask]]<rank[mask]).all()
            np.testing.assert_array_equal(label[mask],label[pred[mask]])
            np.testing.assert_array_equal(label[roots],truth[roots]);assert (cost[roots]==0).all()
            d=points[mask]-points[pred[mask]];weights=d[:,0]*d[:,0]+d[:,1]*d[:,1]
            np.testing.assert_array_equal(cost[mask],np.maximum(cost[pred[mask]],weights))
        checks.append({'family':s['family'],'seed':s['seed'],'n':n,'rounds':len(trace),'source_permutation':True,'proxy_and_updates_match':True,'predecessors_follow_source_order':True,'labels_follow_predecessors':True,'exact_edge_cost_identity':True,'summary_sha256':hashlib.sha256((folder/'summary.json').read_bytes()).hexdigest()})
        for q in s['bbht']:
            growth=6/5 if q['growth']=='6/5' else 8/7
            r=next(x for x in input_rows if x['family']==s['family'] and int(x['seed'])==s['seed'] and x['growth']==q['growth'])
            assert float(r['expected_phase_calls'])==q['phase_calls'];assert float(r['expected_candidate_checks'])==q['candidate_checks']
            phase=q['phase_calls'];new.append(dict(family=s['family'],n=n,data_seed=s['seed'],policy='integer',growth=growth,expected_phase_calls=phase,expected_attempts=q['candidate_checks'],expected_phase_plus_checks=q['phase_plus_checks'],expected_empty_phase_calls=q['empty_phase_fraction']*phase,empty_fraction=q['empty_phase_fraction'],query_proxy=proxy,updates=s['total_improvements']))
        print('validated',s['family'],s['seed'],flush=True)
    assert len(checks)==30
    old=[]
    for r in csv.DictReader(open('results/bbht_window_comparison_v1/runs.csv')):
        if r['policy']=='integer':
            old.append({k:(r[k] if k in ['family','policy'] else int(r[k]) if k in ['n','data_seed','updates'] else float(r[k])) for k in new[0]})
    rows=old+new;assert len(rows)==480;write_csv(a.output/'runs.csv',rows)
    groups=defaultdict(list)
    for r in rows:groups[(r['family'],r['n'],r['growth'])].append(r)
    aggregate=[]
    fields=['expected_phase_calls','expected_attempts','expected_phase_plus_checks','expected_empty_phase_calls','empty_fraction','query_proxy','updates']
    for (family,n,growth),group in sorted(groups.items()):
        assert len(group)==10 and {x['data_seed'] for x in group}==set(range(10))
        r=dict(family=family,n=n,policy='integer',growth=growth,data_seeds=len(group))
        for field in fields:
            x=np.array([r[field] for r in group]);r[field+'_mean']=float(x.mean());r[field+'_sample_sd']=float(x.std(ddof=1))
        r['classical_to_phase_ratio']=n*n/r['expected_phase_calls_mean'];r['classical_to_total_ratio']=n*n/r['expected_phase_plus_checks_mean'];aggregate.append(r)
    write_csv(a.output/'aggregate.csv',aggregate)
    fits=[]
    for family in sorted({r['family'] for r in rows}):
        for growth in [8/7,6/5]:
            for upper in [100000,1000000]:
                g=[r for r in aggregate if r['family']==family and r['growth']==growth and r['n']<=upper]
                x=np.log([r['n'] for r in g]);r=dict(family=family,growth=growth,min_n=min(v['n'] for v in g),max_n=upper,sizes=len(g))
                for field in ['expected_phase_calls','expected_phase_plus_checks','query_proxy','updates']:
                    r[field+'_exponent']=float(np.polyfit(x,np.log([v[field+'_mean'] for v in g]),1)[0])
                fits.append(r)
    write_csv(a.output/'fits.csv',fits)
    validation={'campaign_complete':True,'structural_checks':checks,'not_independent_cpu_retraining_at_million':True,'observed_classical_profiles':240,'expected_counts_not_measured_circuits':True,'historical_sizes':[128,256,512,1024,2048,10000,100000],'new_size':1000000,'growths':[8/7,6/5],'failure_probability':.001,'campaign_elapsed_seconds':status['invocation_seconds'],'source_configuration':meta}
    (a.output/'validation.json').write_text(json.dumps(validation,indent=2));print(a.output)
if __name__=='__main__':main()
