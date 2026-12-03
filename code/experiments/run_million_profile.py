"""Run full GPU-assisted classical conquest profiles and report each duration.

This records actual k_s profiles, then computes expected BBHT query counts.
No quantum circuit is built. Completed runs are resumed/skipped atomically;
an interrupted individual run restarts from its beginning, not a mid-run state.
"""
from __future__ import annotations
import argparse,csv,fcntl,hashlib,json,math,os,platform,sys,time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from .opf_profile import make_dataset,FAMILIES
from .gpu_profile_feasibility import gpu_run
from .million_expectations import expectation
ROOT=Path(__file__).resolve().parents[1]


def atomic_json(path,data):
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def duration(seconds):
    h,rem=divmod(int(seconds),3600);m,s=divmod(rem,60)
    return f'{h:02}:{m:02}:{s:02}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples',type=int,default=1000000)
    p.add_argument('--families',nargs='+',choices=FAMILIES,default=list(FAMILIES))
    p.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
    p.add_argument('--output',type=Path,default=ROOT/'results/million_gpu_campaign_v1')
    p.add_argument('--progress-seconds',type=float,default=60.)
    p.add_argument('--failure-probability',type=float,default=1e-3)
    a=p.parse_args()
    if a.samples<6 or len(set(a.seeds))!=len(a.seeds) or min(a.seeds)<0 or len(set(a.families))!=len(a.families):p.error('Use N>=6, unique families and unique nonnegative seeds')
    if not 0<a.failure_probability<1 or a.progress_seconds<=0:p.error('Invalid error budget/progress interval')
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.campaign.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:p.error('Another process is using this output folder')
    log=(out/'run.log').open('a',buffering=1)
    def say(message):
        line=f'[{datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%d %H:%M:%S")}] {message}'
        print(line,flush=True);log.write(line+'\n')
    # Import and initialize CUDA here so failed setups cannot look like complete runs.
    import cupy as cp
    props=cp.cuda.runtime.getDeviceProperties(0);name=props['name'];name=name.decode() if isinstance(name,bytes) else str(name)
    source_names=['experiments/run_million_profile.py','experiments/gpu_profile_feasibility.py','experiments/opf_gpu_queue.cpp','experiments/opf_profile.py','experiments/million_expectations.py']
    hashes={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in source_names}
    signature={'n':a.samples,'families':a.families,'seeds':a.seeds,'failure_probability':a.failure_probability,'numpy':np.__version__,'source_sha256':hashes}
    meta=out/'metadata.json'
    if meta.exists():
        old=json.loads(meta.read_text())
        if old['configuration']!=signature:p.error('Configuration/source versions differ. Use the original command or a new output directory.')
    else:
        atomic_json(meta,{'configuration':signature,'python':sys.version,'cupy':cp.__version__,'platform':platform.platform(),'gpu':name,'cuda_driver_version':cp.cuda.runtime.driverGetVersion(),'cuda_runtime_version':cp.cuda.runtime.runtimeGetVersion(),'distance':'float64 squared Euclidean, FMA disabled','prototypes':'one supplied prototype per class; no MST','quantum_circuits_executed':False,'resume':'completed runs only; interrupted run starts over'})
    def refresh_table():
        rows=[]
        for f in sorted((out/'runs').glob('*/summary.json')):
            r=json.loads(f.read_text())
            for q in r['bbht']:
                rows.append({'family':r['family'],'n':r['n'],'seed':r['seed'],'fit_seconds':r['fit_seconds'],'execution_seconds':r['execution_seconds'],'growth':q['growth'],'classical_positions':r['classical_positions'],'total_improvements':r['total_improvements'],'query_proxy':r['query_proxy'],'expected_phase_calls':q['phase_calls'],'expected_candidate_checks':q['candidate_checks'],'expected_empty_phase_fraction':q['empty_phase_fraction']})
        if rows:
            tmp=out/'runs.csv.tmp'
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            os.replace(tmp,out/'runs.csv')
    total=len(a.families)*len(a.seeds);start_campaign=time.perf_counter();completed=skipped=0
    say(f'GPU: {name}; N={a.samples:,}; campaign={total} executions. Full classical profiling; BBHT counts are expectations.')
    try:
        for family in a.families:
            for seed in a.seeds:
                number=completed+skipped+1;run=out/'runs'/f'{family}_n{a.samples}_seed{seed}';run.mkdir(parents=True,exist_ok=True)
                if (run/'summary.json').exists():
                    r=json.loads((run/'summary.json').read_text());skipped+=1
                    say(f'[{number}/{total}] ALREADY COMPLETE: {family}, seed={seed}; previous time={duration(r["execution_seconds"])}');continue
                say(f'[{number}/{total}] START: {family}, seed={seed}')
                start=time.perf_counter();last_print=[start]
                atomic_json(run/'status.json',{'status':'running','family':family,'n':a.samples,'seed':seed,'pid':os.getpid()})
                points,truth,roots=make_dataset(a.samples,family,seed)
                def progress(done,n,seconds):
                    now=time.perf_counter()
                    if now-last_print[0]>=a.progress_seconds:
                        say(f'[{number}/{total}] {family}, seed={seed}: {done:,}/{n:,} rounds ({100*done/n:.1f}%), conquest={duration(seconds)}')
                        atomic_json(run/'status.json',{'status':'running','family':family,'n':n,'seed':seed,'pid':os.getpid(),'rounds':done,'fit_seconds':seconds})
                        last_print[0]=now
                arrays,trace,stats=gpu_run(points,truth,roots,progress=progress,verbose=False)
                if len(trace)!=a.samples or not np.isfinite(arrays['costs']).all() or (arrays['labels']<0).any():raise RuntimeError('Incomplete conquest')
                steps=np.array(trace,dtype=np.int64);ks=steps[:,1]
                assert int(ks.sum())==int(arrays['update_counts'].sum())
                # Write the result before query analysis. Summary is the completion marker.
                with (run/'forest.npz.tmp').open('wb') as f:np.savez_compressed(f,**arrays,prototypes=roots)
                os.replace(run/'forest.npz.tmp',run/'forest.npz')
                with (run/'trace.npy.tmp').open('wb') as f:np.save(f,steps,allow_pickle=False)
                os.replace(run/'trace.npy.tmp',run/'trace.npy')
                histogram=np.bincount(ks,minlength=a.samples+1)
                np.savetxt(run/'improvements_histogram.csv',np.column_stack((np.flatnonzero(histogram),histogram[histogram>0])),delimiter=',',header='improvements,rounds',comments='',fmt='%d')
                say(f'[{number}/{total}] CONQUEST FINISHED: {family}, seed={seed}; time={duration(stats["round_seconds"])} ({stats["round_seconds"]:.2f} s). Calculating BBHT expectations...')
                estimates=[]
                for label,growth in [('6/5',6/5),('8/7',8/7)]:
                    e=expectation(a.samples,growth,'integer',a.failure_probability)
                    phase=float(histogram@e['calls']);checks=float(histogram@e['attempts'])
                    estimates.append({'growth':label,'phase_calls':phase,'candidate_checks':checks,'phase_plus_checks':phase+checks,'empty_phase_fraction':float(histogram@e['empty'])/phase,'premature_failure_union_bound':float(histogram@e['failure'])})
                    del e
                result={'complete':True,'family':family,'n':a.samples,'seed':seed,'prototypes':roots.tolist(),'sources_processed':len(trace),'total_improvements':int(ks.sum()),'query_proxy':float(np.sqrt(float(a.samples)*(ks+1)).sum()),'classical_positions':a.samples*a.samples,'fit_seconds':stats['round_seconds'],'execution_seconds':time.perf_counter()-start,'statistics':stats,'bbht':estimates,'trace_columns':['source','improvements'],'quantum_circuits_executed':False}
                atomic_json(run/'summary.json',result);atomic_json(run/'status.json',{'status':'complete','rounds':len(trace),'execution_seconds':result['execution_seconds']});refresh_table();completed+=1
                say(f'[{number}/{total}] COMPLETE: {family}, seed={seed}; total time={duration(result["execution_seconds"])} ({result["execution_seconds"]:.2f} s); improvements={result["total_improvements"]:,}')
                del points,truth,arrays,steps,trace,histogram
        refresh_table();say(f'CAMPAIGN FINISHED: {completed} new, {skipped} already complete; this invocation={duration(time.perf_counter()-start_campaign)}')
        atomic_json(out/'campaign_status.json',{'complete':True,'new_runs':completed,'skipped_runs':skipped,'invocation_seconds':time.perf_counter()-start_campaign})
    except KeyboardInterrupt:
        say('INTERRUPTED. Completed runs are preserved. Rerun the same command; the current unfinished run starts over.')
        atomic_json(out/'campaign_status.json',{'complete':False,'reason':'interrupted','new_runs':completed,'skipped_runs':skipped});return 130
    except Exception as exc:
        say(f'ERROR: {type(exc).__name__}: {exc}. Completed runs are preserved.');raise
    finally:log.close();lock.close()
    return 0

if __name__=='__main__':raise SystemExit(main())
