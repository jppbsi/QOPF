"""Measure large joint-state oracle costs and estimate (not execute) training.

The quantum kernel is really executed at the requested sample counts. Full
large QOPF training is NOT executed: classical OPF traces supply update counts
for a separate BBHT resource model. No resource-model shortcut is used by the
actual QOPF classifier. Times are CPU estimates, not QPU projections.
"""
import argparse
import json
import math
from pathlib import Path
import platform
import time
import numpy as np
from qopf import OPFClassifier,SearchConfig
from qopf.grover import GroverEnumerator,SearchCounters
from qopf.sparse_qram import SparseLayout,IdealMemory,SparseQRAMKernel
from qopf.native_distance import native_distance_backend

class CountResourceKernel:
    """Exact ideal Grover success distribution, used ONLY to count resources.

    The profile supplies k to this diagnostic kernel, never to the controller.
    Given uniform preparation and r marks, success after j iterations is
    sin²((2j+1)arcsin(sqrt(r/L))). Verified hits are interchangeable for query
    counting; failed address identities have no effect on controller windows.
    """
    def __init__(self,n,k):
        self.n=n;self.index_qubits=max(1,(n-1).bit_length());self.space=1<<self.index_qubits
        self.remaining=k;self.counters=SearchCounters()
    def measure(self,iterations,rng):
        self.counters.phase_oracle_calls+=iterations;self.counters.diffusion_steps+=iterations
        self.counters.state_preparations+=1;self.counters.measurements+=1
        probability=math.sin((2*iterations+1)*math.asin(math.sqrt(self.remaining/self.space)))**2 if self.remaining else 0.
        return self.remaining if rng.random()<probability else 0
    def verify(self,t):
        self.counters.candidate_predicate_checks+=1
        return t>0
    def exclude(self,t):
        assert t==self.remaining;self.remaining-=1;self.counters.found_flag_writes+=1


def empty_search_expected_queries(n,config):
    space=1<<max(1,(n-1).bit_length());maximum=math.ceil(math.sqrt(space))
    r=GroverEnumerator(n,config).repetitions
    window=1;expectation=0.
    while window<maximum:
        expectation+=(window-1)/2
        window=min(maximum,max(window+1,math.ceil(config.growth*window)))
    return expectation+r*(maximum-1)/2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sizes',type=int,nargs='+',default=[1000,5000,10000])
    parser.add_argument('--features',type=int,default=20)
    parser.add_argument('--bits',type=int,default=7)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if (args.output/'measurements.json').exists():parser.error('Choose a fresh measurement output')
    args.output.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026);levels=(1<<args.bits)-1
    centers=rng.uniform(.15*levels,.85*levels,(5,args.features))
    outputs=[]
    with native_distance_backend(args.output/'native_build'):
        for n in args.sizes:
            labels=np.arange(n)%5
            X=np.clip(np.rint(centers[labels]+rng.normal(0,.10*levels,(n,args.features))),0,levels)
            # This classical run supplies the trajectory for resource projection only.
            started=time.perf_counter()
            reference=OPFClassifier(conquest='classical',decimals=0).fit(X,labels)
            classical_seconds=time.perf_counter()-started
            encoded=reference.X_encoded_
            bound=sum((int(b)-int(a))**2 for a,b in zip(encoded.min(0),encoded.max(0)))
            p=(bound+1).bit_length();b=int(encoded.max()).bit_length()
            layout=SparseLayout.make(n,p,dimension=args.features,coordinate_bits=b)
            costs=np.full(n,(1<<p)-1,dtype=np.int64);costs[reference.prototypes_]=0
            per_source=[]
            for source in np.linspace(0,n-1,3,dtype=int):
                costs[source]=0
                kernel=SparseQRAMKernel(IdealMemory(layout,costs.copy(),points=encoded),int(source))
                kernel.state_after(1) # compile native program and warm caches outside timings
                timings=[]
                for _ in range(5):
                    started=time.perf_counter();kernel.state_after(3)
                    timings.append((time.perf_counter()-started)/3)
                per_source.append({'source':int(source),'forward_distance_gates':len(kernel.distance_ops),
                                   'iteration_seconds':timings,'median_seconds':float(np.median(timings))})
            row={'n_train':n,'features':args.features,'coordinate_bits':b,'value_bits':p,
                 'logical_qubits':layout.num_qubits,'padded_addresses':1<<layout.index_bits,
                 'classical_complete_fit_seconds':classical_seconds,'prototype_count':len(reference.prototypes_),
                 'total_improvements':int(reference.model_.update_counts_.sum()),
                 'ideal_query_proxy':sum(math.sqrt(n*(len(t['updated'])+1)) for t in reference.model_.trace_),
                 'per_source':per_source,
                 'iteration_seconds_min_source':min(x['median_seconds'] for x in per_source),
                 'iteration_seconds_mean_source':float(np.mean([x['median_seconds'] for x in per_source])),
                 'iteration_seconds_max_source':max(x['median_seconds'] for x in per_source),
                 'empty_search_expected_phase_calls_all_sources':n*empty_search_expected_queries(n,SearchConfig()),
                 'resource_simulations':[]}
            print(json.dumps({k:v for k,v in row.items() if k not in ['per_source','resource_simulations']}),flush=True)
            # Three Monte Carlo controller resource estimates on the measured classical trace.
            for seed in [0,1,2]:
                controller=GroverEnumerator(n,SearchConfig(seed=seed,max_index_qubits=16))
                for i,step in enumerate(reference.model_.trace_):
                    count=len(step['updated']);kernel=CountResourceKernel(n,count)
                    found=controller.enumerate_kernel(kernel,source=i)
                    assert len(found)==count,'Resource model stopped prematurely; record failure instead of using estimate'
                result={'seed':seed,**controller.counters.as_dict()};row['resource_simulations'].append(result)
                print(json.dumps({'n_train':n,'resource_seed':seed,'projected_phase_calls':result['phase_oracle_calls']}),flush=True)
            queries=np.mean([r['phase_oracle_calls'] for r in row['resource_simulations']])
            row['estimated_phase_calls_mean']=float(queries)
            row['estimated_simulation_seconds_min_source']=float(queries*row['iteration_seconds_min_source'])
            row['estimated_simulation_seconds_mean_source']=float(queries*row['iteration_seconds_mean_source'])
            row['estimated_simulation_seconds_max_source']=float(queries*row['iteration_seconds_max_source'])
            row['estimate_note']='Iteration time × projected calls, plus measured classical fit. Excludes some controller/state-preparation overhead. Not a full quantum-kernel training run.'
            outputs.append(row)
            (args.output/'measurements.json').write_text(json.dumps(outputs,indent=2))
    (args.output/'metadata.json').write_text(json.dumps({'python':platform.python_version(),'numpy':np.__version__,
        'data_seed':2026,'classes':5,'bits_requested':args.bits,'full_large_qopf_training_executed':False,
        'native_backend':True,'hardware_qram':False,'gpu_used':False,'resource_model':'actual BBHT controller, analytic ideal Grover success probabilities, classical update-count profiles'},indent=2))

if __name__=='__main__':main()
