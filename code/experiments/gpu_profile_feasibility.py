"""Feasibility of exact classical OPF trace generation, not quantum execution.

Isolated CPU indexed-heap and GPU-scan prototypes. Preserve float64 distances,
strict comparisons, renewed FIFO tickets and ascending targets. GPU timings
include compaction and host transfers; no N-by-N matrix is created.
"""
from __future__ import annotations
import argparse,ctypes,csv,hashlib,json,math,os,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from .opf_profile import make_dataset
from .native_profile import profile_native
ROOT=Path(__file__).resolve().parents[1]
KERNEL=r'''
extern "C" __global__ void conquer(const double* xs,const double* ys,double* costs,
 unsigned char* flags,const long long n,const double sx,const double sy,const double cs) {
 const long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=n)return;
 const double c=costs[t];bool improve=false;
 if(c>cs) {
  const double dx=xs[t]-sx;const double dy=ys[t]-sy;
  const double d=dx*dx+dy*dy;const double value=d>cs?d:cs;
  improve=value<c;if(improve)costs[t]=value;
 }
 flags[t]=(unsigned char)improve;
}
'''


def binaries():
    b=ROOT/'build';b.mkdir(exist_ok=True)
    for source,target,extra in [('opf_indexed.cpp','opf_indexed',[]),('opf_gpu_queue.cpp','opf_gpu_queue.so',['-shared','-fPIC'])]:
        p=ROOT/'experiments'/source;q=b/target
        if not q.exists() or q.stat().st_mtime<p.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off',*extra,str(p),'-o',str(q)],check=True)
    return b/'opf_indexed',b/'opf_gpu_queue.so'


def cpu_run(x,y,roots,limit=None):
    binary,_=binaries()
    # Keep the existing validated binary protocol; limit affects only the pilot.
    if limit is None:return profile_native(x,y,roots,binary=binary)
    # profile_native takes a single executable; a short wrapper adds the limit.
    with tempfile.TemporaryDirectory() as temp:
        wrapper=Path(temp)/'run';wrapper.write_text(f'#!/bin/sh\nexec "{binary}" {int(limit)}\n');wrapper.chmod(0o700)
        return profile_native(x,y,roots,binary=wrapper)


def gpu_run(x,y,roots,limit=None,*,progress=None,verbose=True):
    # RawKernel pointers are double*: enforce float64 even for integer inputs.
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not len(x) or x.shape[1]!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty two-dimensional points')
    y=np.asarray(y);roots=np.asarray(roots,dtype=np.int64)
    if y.shape!=(len(x),) or roots.ndim!=1 or not len(roots) or len(set(roots))!=len(roots) or np.any(roots<0) or np.any(roots>=len(x)):
        raise ValueError('Invalid labels or prototypes')
    import cupy as cp
    _,binary=binaries();lib=ctypes.CDLL(str(binary));n=len(x)
    I=ctypes.POINTER(ctypes.c_int64);D=ctypes.POINTER(ctypes.c_double)
    lib.qp_destroy.restype=None
    lib.qp_init.argtypes=[ctypes.c_uint64,I,I,ctypes.c_uint64];lib.qp_init.restype=None
    lib.qp_source.argtypes=[D];lib.qp_source.restype=ctypes.c_int64
    lib.qp_updates.argtypes=[ctypes.c_int64,I,D,ctypes.c_uint64];lib.qp_updates.restype=None
    for name,ctype in [('qp_costs',D),('qp_pred',I),('qp_labels',I),('qp_counts',I)]:getattr(lib,name).restype=ctype
    truth=np.ascontiguousarray(y,dtype=np.int64);roots=np.ascontiguousarray(roots,dtype=np.int64)
    t0=time.perf_counter();lib.qp_init(n,truth.ctypes.data_as(I),roots.ctypes.data_as(I),len(roots))
    xs=cp.asarray(x[:,0].copy());ys=cp.asarray(x[:,1].copy());cost=cp.full(n,cp.inf,dtype=cp.float64);cost[cp.asarray(roots)]=0
    flags=cp.empty(n,dtype=cp.uint8)
    kernel=cp.RawKernel(KERNEL,'conquer',options=('--fmad=false',))
    # Compile without mutating costs; compilation excluded from round timings.
    kernel.compile();cp.cuda.Stream.null.synchronize();setup=time.perf_counter()-t0
    trace=[];scan=0.;compact=0.;transfer=0.;queue=0.;segments=[];last_mark=0.;start=time.perf_counter()
    try:
        for step in range(n if limit is None else min(limit,n)):
            cs=ctypes.c_double();t=time.perf_counter();source=int(lib.qp_source(ctypes.byref(cs)));queue+=time.perf_counter()-t
            if source<0:break
            t=time.perf_counter();kernel(((n+255)//256,),(256,),(xs,ys,cost,flags,np.int64(n),np.float64(x[source,0]),np.float64(x[source,1]),np.float64(cs.value)));cp.cuda.Stream.null.synchronize();scan+=time.perf_counter()-t
            t=time.perf_counter();idx=cp.flatnonzero(flags);values=cost[idx];cp.cuda.Stream.null.synchronize();compact+=time.perf_counter()-t
            t=time.perf_counter();targets=cp.asnumpy(idx);new=cp.asnumpy(values);transfer+=time.perf_counter()-t
            t=time.perf_counter();lib.qp_updates(source,targets.ctypes.data_as(I),new.ctypes.data_as(D),len(targets));queue+=time.perf_counter()-t
            trace.append((source,len(targets)))
            if (step+1)%1024==0:
                now=time.perf_counter()-start
                segments.append({'sources':step+1,'elapsed_seconds':now,'last_1024_seconds':now-last_mark})
                last_mark=now
                if progress is not None:progress(step+1,n,now)
                if verbose and n>=1000000:print(f'GPU sources {step+1}/{n}',flush=True)
        elapsed=time.perf_counter()-start
        arrays={key:np.ctypeslib.as_array(getattr(lib,fn)(),shape=(n,)).copy() for key,fn in [('costs','qp_costs'),('predecessors','qp_pred'),('labels','qp_labels'),('update_counts','qp_counts')]}
        stats=dict(n=n,sources=len(trace),segments=segments,setup_seconds=setup,round_seconds=elapsed,scan_seconds=scan,compact_seconds=compact,transfer_seconds=transfer,queue_seconds=queue,improvements=sum(k for _,k in trace),device_pool_peak_or_reserved_bytes=cp.get_default_memory_pool().total_bytes())
        import resource
        free,total=cp.cuda.runtime.memGetInfo()
        stats['device_memory_in_use_bytes_including_context']=total-free
        stats['host_process_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        return arrays,trace,stats
    finally:
        lib.qp_destroy()
        del xs,ys,cost,flags
        cp.get_default_memory_pool().free_all_blocks()


def match(cpu,arrays,trace):
    for key in ['costs','predecessors','labels','update_counts']:np.testing.assert_array_equal(getattr(cpu,key),arrays[key])
    assert trace==[(r['source'],r['improvements']) for r in cpu.steps]


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--output',type=Path,required=True);pa.add_argument('--gpu',action='store_true');pa.add_argument('--large',action='store_true')
    args=pa.parse_args();out=args.output
    if out.exists() and any(out.iterdir()):pa.error('Choose a fresh directory')
    out.mkdir(parents=True,exist_ok=True);results=[];checks=[]
    def save():
        (out/'measurements.json').write_text(json.dumps({'checks':checks,'runs':results},indent=2))
    # Compare indexed queue with original lazy C++ reference on full trajectories.
    for n in [128,1024,10000]:
        for family in ['separated','overlapping','elongated']:
            x,y,p=make_dataset(n,family,0);old=profile_native(x,y,p);new=cpu_run(x,y,p)
            for key in ['costs','predecessors','labels','update_counts']:np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
            assert [(r['source'],r['improvements']) for r in old.steps]==[(r['source'],r['improvements']) for r in new.steps]
            if args.gpu:
                arr,tr,st=gpu_run(x,y,p);match(new,arr,tr)
                results.append(dict(family=family,kind='full_gpu',**st))
            checks.append(dict(n=n,family=family,indexed_exact=True,gpu_exact=args.gpu));save();print('validated',n,family,flush=True)
    if args.large:
        for n,limit in [(100000,None),(1000000,256),(10000000,256)]:
            x,y,p=make_dataset(n,'overlapping',0);t=time.perf_counter();cpu=cpu_run(x,y,p,limit);wall=time.perf_counter()-t
            results.append(dict(n=n,family='overlapping',kind='full_cpu_indexed' if limit is None else 'prefix_cpu_indexed',sources=len(cpu.steps),round_seconds=cpu.summary['total_profile_seconds'],wall_seconds=wall,improvements=cpu.summary['total_improvements'],scan_seconds=cpu.summary['distance_seconds']))
            if args.gpu:
                arrays,tr,st=gpu_run(x,y,p,limit);match(cpu,arrays,tr);results.append(dict(family='overlapping',kind='full_gpu' if limit is None else 'prefix_gpu',**st))
            save();print('measured',n,limit,flush=True)
            del cpu,x,y
    meta={'gpu_enabled':args.gpu,'quantum_circuits_executed':False,'purpose':'exact classical trajectory generation feasibility','float64':True,'fma_disabled':True,'trace_equality':'costs, predecessors, labels, per-node counts, source order and per-source improvements','prefix_sizes':[1000000,10000000], 'full_pilot_size':100000,'source_sha256':{f:hashlib.sha256((ROOT/'experiments'/f).read_bytes()).hexdigest() for f in ['gpu_profile_feasibility.py','opf_indexed.cpp','opf_gpu_queue.cpp']}}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2));print(out,flush=True)

if __name__=='__main__':main()
