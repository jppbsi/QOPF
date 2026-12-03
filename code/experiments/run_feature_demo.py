"""Demonstração completa de conquista a partir de características inteiras.

QROM carrega características e custos, nunca W ou a resposta de melhoria.
O cálculo de distância usa portas reversíveis. Aer simula todos os qubits;
a execução esparsa das mesmas portas serve como verificação independente.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
import time

import numpy as np
from qiskit import QuantumCircuit, qpy, transpile

from experiments.feature_resources import distance_circuit
from experiments.opf_profile import profile_opf
from qopf.grover import GroverEnumerator, SearchConfig, SearchCounters
from qopf.reversible import (
    ReversibleCircuit, constant_less_register, register_less_register, load_words,
)


@dataclass(frozen=True)
class Layout:
    index: tuple
    features: tuple
    cost: tuple
    distance: tuple
    compare_work: tuple
    flags: tuple
    num_qubits: int
    coordinate_bits: int
    value_bits: int


def make_layout(points):
    n,d=points.shape
    q=max(1,(n-1).bit_length())
    b=max(1,int(points.max()).bit_length())
    bound=int(np.sum((points.max(0)-points.min(0))**2))
    p=max(1,(bound+1).bit_length())
    offset=q
    def allocate(length):
        nonlocal offset
        word=tuple(range(offset,offset+length));offset+=length;return word
    features=tuple(allocate(b) for _ in range(d))
    cost,distance,work=(allocate(p) for _ in range(3))
    flags=allocate(4)
    return Layout(tuple(range(q)),features,cost,distance,work,flags,offset,b,p)


def build_feature_oracle(points,costs,source,seen,layout):
    r=layout
    infinity=(1 << r.value_bits)-1
    valid,visited,source_lt,distance_lt=r.flags
    feature_width=points.shape[1]*r.coordinate_bits
    records=[]
    for t,point in enumerate(points):
        record=sum(int(v) << (j*r.coordinate_bits) for j,v in enumerate(point))
        c=infinity if np.isinf(costs[t]) else int(costs[t])
        record |= c << feature_width
        record |= 1 << (feature_width+r.value_bits)
        record |= int(t in seen) << (feature_width+r.value_bits+1)
        records.append(record)
    read=ReversibleCircuit(r.num_qubits,name='read_features_and_costs')
    targets=[q for word in r.features for q in word]+list(r.cost)+[valid,visited]
    load_words(read,r.index,records,targets)
    distance=distance_circuit(r.num_qubits,r.features,r.distance,points[source])
    compare=ReversibleCircuit(r.num_qubits,name='test_cost_improvement')
    constant_less_register(compare,int(costs[source]),r.cost,source_lt)
    register_less_register(compare,r.distance,r.cost,distance_lt,r.compare_work)
    phase=ReversibleCircuit(r.num_qubits,name='mark_improvement')
    phase.x(visited);phase.phase([valid,visited,source_lt,distance_lt]);phase.x(visited)
    full=ReversibleCircuit(r.num_qubits,name=f'feature_OPF_source_{source}')
    for block in (read,distance,compare,phase,compare.inverse(),distance.inverse(),read.inverse()):full.extend(block)
    return full,{'read_and_inverse':2*len(read.gates),'distance_and_inverse':2*len(distance.gates),
                 'comparison_and_phase':2*len(compare.gates)+len(phase.gates),'oracle':len(full.gates)}


class FeatureKernel:
    def __init__(self,points,costs,source,*,backend='aer',device='CPU',threads=1):
        self.points=points;self.costs=costs.copy();self.source=source
        self.n=len(points);self.layout=make_layout(points)
        self.index_qubits=len(self.layout.index)
        self.space=1 << len(self.layout.index)
        self.seen=set();self.counters=SearchCounters()
        self.backend=backend;self.device=device
        self.cache={};self.compilations=0;self.actual_simulations=0;self.cache_hits=0
        self.simulation_seconds=0.;self.compilation_seconds=0.
        self.sparse_cross_checks=0
        self.aer=None
        if backend=='aer':
            from qiskit_aer import AerSimulator
            self.aer=AerSimulator(method='statevector',device=device,precision='double',
                                  max_parallel_threads=threads,max_parallel_experiments=1,max_parallel_shots=1)
            if device not in self.aer.available_devices():
                raise RuntimeError(f'Aer devices: {self.aer.available_devices()}; requested {device}. GPU requires a GPU-enabled Aer build.')
        self._compile()

    def _compile(self):
        self.program,self.gates=build_feature_oracle(self.points,self.costs,self.source,self.seen,self.layout)
        self.cache={};self.compilations+=1

    def circuit(self,iterations,*,save=True):
        r=self.layout
        qc=QuantumCircuit(r.num_qubits,name=f'feature_search_s{self.source}_j{iterations}')
        qc.h(r.index)
        oracle=self.program.to_qiskit().to_gate()
        for _ in range(iterations):
            qc.append(oracle,range(r.num_qubits))
            qc.h(r.index);qc.x(r.index)
            if len(r.index)==1:qc.z(r.index[0])
            else:
                qc.h(r.index[-1]);qc.mcx(list(r.index[:-1]),r.index[-1]);qc.h(r.index[-1])
            qc.x(r.index);qc.h(r.index)
            qc.global_phase+=np.pi
        if save:
            qc.save_probabilities(list(r.index),label='index_probabilities')
            qc.save_probabilities_dict(list(range(len(r.index),r.num_qubits)),label='work_probabilities')
        return qc

    def sparse_probabilities(self,iterations):
        state={t:1/np.sqrt(self.space) for t in range(self.space)}
        for _ in range(iterations):
            state=self.program.apply(state)
            assert all(t<self.space for t in state),'Data or work registers did not return to zero'
            mean=sum(state.values())/self.space
            state={t:2*mean-state.get(t,0.) for t in range(self.space)}
        return np.array([abs(state.get(t,0.))**2 for t in range(self.space)])

    def probabilities(self,iterations):
        if iterations in self.cache:
            self.cache_hits+=1
            return self.cache[iterations]
        expected=self.sparse_probabilities(iterations)
        if self.aer is None:
            values=expected
        else:
            before=time.perf_counter()
            circuit=transpile(self.circuit(iterations),self.aer,optimization_level=1)
            self.compilation_seconds+=time.perf_counter()-before
            before=time.perf_counter()
            result=self.aer.run(circuit,shots=1).result()
            if not result.success:raise RuntimeError(result.status)
            data=result.data(0)
            values=np.asarray(data['index_probabilities'])
            work=data['work_probabilities']
            zero=sum(float(v) for k,v in work.items() if (int(k,0) if isinstance(k,str) else int(k))==0)
            assert abs(zero-1)<1e-9,zero
            np.testing.assert_allclose(values,expected,atol=1e-9)
            self.sparse_cross_checks+=1
            self.simulation_seconds+=time.perf_counter()-before
        self.actual_simulations+=1
        self.cache[iterations]=values/values.sum()
        return self.cache[iterations]

    def measure(self,iterations,rng):
        probabilities=self.probabilities(iterations)
        self.counters.state_preparations+=1
        self.counters.phase_oracle_calls+=iterations
        self.counters.diffusion_steps+=iterations
        self.counters.measurements+=1
        return int(rng.choice(self.space,p=probabilities))

    def verify(self,t):
        self.counters.candidate_predicate_checks+=1
        if not 0<=t<self.n or t in self.seen:return False
        distance=int(np.sum((self.points[self.source]-self.points[t])**2))
        return max(self.costs[self.source],distance)<self.costs[t]

    def exclude(self,t):
        self.seen.add(t);self.counters.found_flag_writes+=1;self._compile()


def dataset(name):
    if name=='four':return np.array([[0],[1],[2],[3]]),np.array([0,0,1,1]),[0,3]
    if name=='eight':
        return np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]]),np.array([0]*4+[1]*4),[0,7]
    x=np.array([(a,b) for a in range(4) for b in range(4)])
    return x,(x.sum(1)>3).astype(int),[0,15]


def train(points,truth,roots,args):
    n=len(points);costs=np.full(n,np.inf);pred=np.full(n,-1);labels=np.full(n,-1)
    queue=[];ticket=0;done=set();trace=[];kernels=[]
    for root in roots:
        costs[root]=0;labels[root]=truth[root];heapq.heappush(queue,(0,ticket,root));ticket+=1
    enumeration=GroverEnumerator(n,SearchConfig(seed=args.seed,failure_probability=args.failure_probability))
    started=time.perf_counter()
    while queue:
        cs,_,s=heapq.heappop(queue)
        if s in done or cs!=costs[s]:continue
        done.add(s)
        kernel=FeatureKernel(points,costs,s,backend=args.backend,device=args.device,threads=args.threads)
        targets=sorted(enumeration.enumerate_kernel(kernel,source=s))
        for t in targets:
            value=max(cs,int(np.sum((points[s]-points[t])**2)))
            assert value<costs[t]
            costs[t]=value;pred[t]=s;labels[t]=labels[s]
            heapq.heappush(queue,(value,ticket,t));ticket+=1
        trace.append({'source':s,'updated':targets,'costs':costs.tolist(),'predecessors':pred.tolist(),'labels':labels.tolist(),
                      'qubits':kernel.layout.num_qubits,'last_oracle_gates':kernel.gates,
                      'search':enumeration.batches[-1]})
        kernels.append(kernel)
    seconds=time.perf_counter()-started
    reference=profile_opf(points,truth,roots)
    np.testing.assert_array_equal(costs,reference.costs)
    np.testing.assert_array_equal(pred,reference.predecessors)
    np.testing.assert_array_equal(labels,reference.labels)
    assert [r['source'] for r in trace]==[r['source'] for r in reference.steps]
    assert [len(r['updated']) for r in trace]==[r['improvements'] for r in reference.steps]
    r=make_layout(points)
    stats={'case':args.case,'backend':args.backend,'device':args.device,'seed':args.seed,
           'n':n,'dimension':points.shape[1],'coordinate_bits':r.coordinate_bits,'cost_distance_bits':r.value_bits,
           'qubits':r.num_qubits,'dense_statevector_bytes':16*(1 << r.num_qubits),
           'training_wall_seconds':seconds,'sources_processed':len(trace),'updates':sum(len(t['updated']) for t in trace),
           'costs':costs.tolist(),'predecessors':pred.tolist(),'labels':labels.tolist(),
           'distinct_simulated_circuits':sum(k.actual_simulations for k in kernels),
           'cached_probability_uses':sum(k.cache_hits for k in kernels),
           'aer_execution_seconds':sum(k.simulation_seconds for k in kernels),
           'aer_transpilation_seconds':sum(k.compilation_seconds for k in kernels),
           'sparse_vs_aer_cross_checks':sum(k.sparse_cross_checks for k in kernels),
           'oracle_compilations':sum(k.compilations for k in kernels),
           'no_precomputed_weight_matrix':True,'no_precomputed_marked_mask':True,
           'classical_reference_match':True,'failure_probability':args.failure_probability,
           'cache_note':'Identical noiseless circuits are simulated once; logical oracle-call counters include every adaptive attempt.',
           **enumeration.counters.as_dict()}
    return stats,trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['four','eight','grid16'],default='four')
    parser.add_argument('--backend',choices=['aer','sparse'],default='aer')
    parser.add_argument('--device',choices=['CPU','GPU'],default='CPU')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--failure-probability',type=float,default=1e-3)
    parser.add_argument('--output',type=Path,default=Path('results/feature_demo_v1'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    points,truth,roots=dataset(args.case)
    stats,trace=train(points,truth,roots,args)
    (args.output/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    (args.output/'trace.json').write_text(json.dumps(trace,indent=2)+'\n')
    np.savetxt(args.output/'features.csv',points,fmt='%d',delimiter=',')
    if args.case=='four':
        # Rodada em que s=3 conquista apenas t=2: 1/4 -> 1 -> 1/4.
        kernel=FeatureKernel(points,np.array([0,1,4,0.]),3,backend=args.backend,device=args.device,threads=args.threads)
        data=[]
        for j in (0,1,2):
            values=kernel.probabilities(j)
            np.testing.assert_allclose(values[2],[.25,1,.25][j],atol=1e-9)
            data.extend({'grover_iterations':j,'target':t,'probability':float(p)} for t,p in enumerate(values))
        with (args.output/'grover_probabilities.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
        with (args.output/'one_grover_iteration.qpy').open('wb') as stream:qpy.dump(kernel.circuit(1,save=False),stream)
    print(json.dumps(stats,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
