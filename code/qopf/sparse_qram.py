"""Joint-register sparse simulation with an explicit ideal QRAM operation.

The oracle loads coordinates and executes reversible squared-distance gates.
QRAM reads are abstract XOR permutations, not synthesized QROM gates.
No distance matrix or marked-target table is constructed for conquest.
"""
from dataclasses import asdict, dataclass
import heapq
import json
import math
from pathlib import Path
import time

import numpy as np

from .feature_arithmetic import squared_distance
from .grover import GroverEnumerator, SearchConfig, SearchCounters
from .reversible import ReversibleCircuit, constant_less_register, register_less_register
from .prototypes import select_mst_prototypes


@dataclass(frozen=True)
class SparseLayout:
    """Little-endian register offsets for index, payload, work and four flags.

    For q index bits, p value bits and d coordinates of b bits, width is
    q+db+3p+4. Memory cells,
    routing and error correction are excluded. Integer basis labels encode
    all registers; their storage type is uint64 through width 63, otherwise
    Python integers. This is a simulator representation, not data compression
    of an arbitrary quantum state.
    """
    index_bits: int
    value_bits: int
    coordinate_bits: int
    feature_offsets: tuple
    cost: int
    distance: int
    work: int
    valid: int
    seen: int
    source_less: int
    distance_less: int
    num_qubits: int

    @classmethod
    def make(cls, n, p, *, dimension=0, coordinate_bits=0):
        q=max(1,(n-1).bit_length())
        offsets=tuple(q+j*coordinate_bits for j in range(dimension))
        cost=q+dimension*coordinate_bits
        flags=cost+3*p
        return cls(q,p,coordinate_bits,offsets,cost,cost+p,cost+2*p,
                   flags,flags+1,flags+2,flags+3,flags+4)

    @property
    def dtype(self):
        return np.uint64 if self.num_qubits<=63 else object

    def word(self, basis, offset, width=None):
        return (basis >> offset) & ((1 << (width or self.value_bits))-1)

    def xor(self, basis, values, offset):
        basis ^= np.asarray(values,dtype=self.dtype) << offset


class IdealMemory:
    """Persistent classical contents with coherent, reversible XOR reads.

    Simulation visits every stored branch; one invocation is one QRAM query
    in the ideal access model. This is not an efficient physical QRAM.
    """
    def __init__(self, layout, costs, *, points):
        self.layout=layout
        self.costs=costs
        self.points=points
        self.n=len(costs)
        self.seen=np.zeros(self.n,dtype=bool)
        self.read_calls=0
        self.branch_reads=0
        self.cost_writes=0
        self.seen_writes=0

    def read(self, basis, source):
        """Apply |t,z> -> |t,z XOR M_s[t]> in place to joint basis labels.

        Payload contains current costs, valid/seen flags and raw features. Padded addresses have zero payload. Contents must
        remain unchanged between read and inverse read: the same XOR then
        clears the loaded data. No improvement decision is stored here.
        read_calls counts ideal queries; branch_reads counts actual classical
        simulation work and must not be interpreted as quantum queries.
        """
        r=self.layout
        addresses=(basis & ((1 << r.index_bits)-1)).astype(np.intp)
        valid=addresses<self.n
        safe=np.minimum(addresses,self.n-1)
        r.xor(basis,np.where(valid,self.costs[safe],0),r.cost)
        for j,offset in enumerate(r.feature_offsets):
            r.xor(basis,np.where(valid,self.points[safe,j],0),offset)
        r.xor(basis,valid,r.valid)
        r.xor(basis,valid & self.seen[safe],r.seen)
        self.read_calls+=1
        self.branch_reads+=len(basis)

    def mark_seen(self,t):
        self.seen[t]=True;self.seen_writes+=1

    def finish_round(self,found):
        # Reset only measured indices, not the entire N-element array.
        for t in found:self.seen[t]=False;self.seen_writes+=1


class SparseQRAMKernel:
    """One frozen-source search oracle and its Grover measurement interface.

    The source and its cost are classical. Features/costs are loaded, the
    distance and comparison flags are computed, a phase is applied, and all
    work is reversed before diffusion. Each index therefore retains one
    basis label and one amplitude; no dense 2**num_qubits vector is needed.
    Only measure/verify/exclude communicate results to GroverEnumerator.
    """
    def __init__(self,memory,source):
        self.memory=memory;self.layout=memory.layout;self.source=int(source)
        self.n=memory.n;self.index_qubits=self.layout.index_bits
        self.space=1 << self.index_qubits
        self.indices=np.arange(self.space,dtype=self.layout.dtype)
        self.source_cost=int(memory.costs[source])
        self.counters=SearchCounters()
        self.cleanup_checks=0
        r=self.layout
        self.distance_program=None
        self.distance_ops=[]
        if memory.points is not None:
            words=[tuple(range(offset,offset+r.coordinate_bits)) for offset in r.feature_offsets]
            self.distance_program=squared_distance(r.num_qubits,words,tuple(range(r.distance,r.distance+r.value_bits)),memory.points[source])
            self.distance_ops=[(sum(1 << q for q in g.controls),g.target) for g in self.distance_program.gates]

    def compare(self,basis):
        """Vectorized execution of the reversible equality/comparison circuit.

        Work bits are toggled and restored. The comparison flags are XORed,
        so the complete block is its own inverse, also on dirty registers.
        """
        r=self.layout;p=r.value_bits;mask=(1 << p)-1
        left=r.word(basis,r.distance);right=r.word(basis,r.cost)
        r.xor(basis,self.source_cost<right,r.source_less)
        equal=(left ^ right) ^ mask
        r.xor(basis,equal,r.work)
        scratch=r.word(basis,r.work)
        parity=np.zeros(len(basis),dtype=bool)
        for bit in range(p):
            higher=(scratch >> (bit+1))==((1 << (p-bit-1))-1)
            term=(((left >> bit)&1)==0) & (((right >> bit)&1)==1) & higher
            parity ^= term
        r.xor(basis,parity,r.distance_less)
        r.xor(basis,equal,r.work)

    def distance(self,basis,*,inverse=False):
        ops=reversed(self.distance_ops) if inverse else self.distance_ops
        for controls,target in ops:
            active=(basis & controls)==controls
            self.layout.xor(basis,active,target)

    def phase(self,basis,amplitudes):
        r=self.layout
        flag=lambda offset: ((basis >> offset)&1)==1
        # Only four computed flag bits control this operation. This is not a
        # host table of improvements constructed to prepare the oracle.
        active=flag(r.valid) & ~flag(r.seen) & flag(r.source_less) & flag(r.distance_less)
        amplitudes[active]*=-1

    def apply_oracle(self,basis,amplitudes):
        """Read, compute, phase-mark, uncompute and inverse-read in place.

        One phase oracle uses two ideal memory reads. Distance gates execute
        in both directions; comparison scratch is restored. Costs are not
        updated by this unitary: measured targets are updated by fit later.
        """
        self.memory.read(basis,self.source)
        self.distance(basis)
        self.compare(basis)
        self.phase(basis,amplitudes)
        self.compare(basis)
        self.distance(basis,inverse=True)
        self.memory.read(basis,self.source)

    def state_after(self,iterations):
        if not isinstance(iterations,(int,np.integer)) or iterations<0:raise ValueError('Invalid iteration count')
        basis=self.indices.copy()
        amplitudes=np.full(self.space,1/math.sqrt(self.space),dtype=np.complex128)
        self.counters.state_preparations+=1
        for _ in range(iterations):
            self.apply_oracle(basis,amplitudes)
            if not np.array_equal(basis,self.indices):
                raise RuntimeError('Oracle left nonzero data/work registers')
            self.cleanup_checks+=1
            self.counters.phase_oracle_calls+=1
            amplitudes=2*amplitudes.mean()-amplitudes
            self.counters.diffusion_steps+=1
        return basis,amplitudes

    def measure(self,iterations,rng):
        _,amplitudes=self.state_after(iterations)
        probabilities=np.abs(amplitudes)**2
        probabilities/=probabilities.sum()
        self.counters.measurements+=1
        return int(rng.choice(self.space,p=probabilities))

    def verify(self,t):
        """Classically validate one measured address, charged separately.

        This rejects padded/duplicate addresses and computes just one target
        distance when required. It is not an all-target completeness scan.
        """
        self.counters.candidate_predicate_checks+=1
        if not 0<=t<self.n or self.memory.seen[t]:return False
        weight=int(np.sum((self.memory.points[self.source]-self.memory.points[t])**2))
        return max(self.source_cost,weight)<int(self.memory.costs[t])

    def exclude(self,t):
        if not 0<=t<self.n or self.memory.seen[t]:raise ValueError('Invalid duplicate result')
        self.memory.mark_seen(t);self.counters.found_flag_writes+=1

    def to_qiskit(self,iterations=1,*,measure=True):
        """Specification only: QRAM instructions intentionally have no definition."""
        from qiskit import QuantumCircuit
        from qiskit.circuit import Gate
        r=self.layout;p=r.value_bits
        qc=QuantumCircuit(r.num_qubits,r.index_bits if measure else 0)
        interface=list(range(r.index_bits))
        for offset in r.feature_offsets:interface+=list(range(offset,offset+r.coordinate_bits))
        interface+=list(range(r.cost,r.cost+p))
        interface += [r.valid,r.seen]
        read=Gate('IDEAL_QRAM_XOR_READ',len(interface),[])
        compare=ReversibleCircuit(r.num_qubits,name='compare_costs')
        constant_less_register(compare,self.source_cost,tuple(range(r.cost,r.cost+p)),r.source_less)
        register_less_register(compare,tuple(range(r.distance,r.distance+p)),tuple(range(r.cost,r.cost+p)),r.distance_less,tuple(range(r.work,r.work+p)))
        phase=ReversibleCircuit(r.num_qubits)
        phase.x(r.seen);phase.phase([r.valid,r.seen,r.source_less,r.distance_less]);phase.x(r.seen)
        qc.h(range(r.index_bits))
        for _ in range(iterations):
            qc.append(read,interface)
            if self.distance_program:qc.compose(self.distance_program.to_qiskit(),inplace=True)
            qc.compose(compare.to_qiskit(),inplace=True)
            qc.compose(phase.to_qiskit(),inplace=True)
            qc.compose(compare.inverse().to_qiskit(),inplace=True)
            if self.distance_program:qc.compose(self.distance_program.inverse().to_qiskit(),inplace=True)
            qc.append(read,interface)
            index=list(range(r.index_bits))
            qc.h(index);qc.x(index)
            if r.index_bits==1:qc.z(index[0])
            else:qc.h(index[-1]);qc.mcx(index[:-1],index[-1]);qc.h(index[-1])
            qc.x(index);qc.h(index);qc.global_phase+=math.pi
        if measure:qc.measure(range(r.index_bits),range(r.index_bits))
        qc.metadata={'memory':'abstract ideal QRAM, not hardware implementation','source':self.source}
        return qc


def _integer_points(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or not len(x) or not x.shape[1] or not np.isfinite(x).all() or np.any(x<0) or np.any(x!=np.floor(x)):
        raise ValueError('Provide finite, nonnegative integer features; encode decimal precision explicitly')
    if x.max()>=(1 << 30):raise ValueError('Coordinates exceed supported integer range')
    return x.astype(np.int64)


class SparseQRAMQOPF:
    """Hybrid conquest with simulated joint registers and ideal QRAM.

    No dense 2^Q state, distance matrix or improvement table is allocated.
    This simulator does not implement physical QRAM or claim runtime gain.

    Inputs are nonnegative integer coordinates, unlike the raw-feature
    OPFClassifier wrapper. value_bits optionally fixes p (1..30); otherwise
    p is chosen to fit the dataset distance bound and a distinct infinity
    sentinel 2**p-1. max_index_qubits in SearchConfig bounds simulation size.
    Automatically select classical MST prototypes unless supplied explicitly.
    Read statistics_ to distinguish actual controller calls from query_proxy.
    """
    def __init__(self,*,search=None,value_bits=None):
        if value_bits is not None and (not isinstance(value_bits,int) or not 1<=value_bits<=30):raise ValueError('Invalid value_bits')
        self.search=search or SearchConfig();self.value_bits=value_bits
        self._fitted=False

    def fit(self,X,y,*,prototypes=None):
        """Fit integer X and labels y; optionally supply prototype row indices.

        The oracle reads coordinates and executes reversible distance gates. We
        freeze costs within each enumeration, sort measured targets and then
        apply strict improvements in ascending order to preserve FIFO ties.
        A probabilistic omission may escape structural checks; use reference
        comparison for validation. Returns self, not a success certificate.
        """
        self._fitted=False
        points=_integer_points(X)
        bound=sum((int(b)-int(a))**2 for a,b in zip(points.min(0),points.max(0)))
        if bound>=(1 << 30)-1:raise ValueError('Distances exceed supported 30-bit precision')
        self._fit(points,y,prototypes,bound)
        return self

    def _fit(self,points,y,prototypes,bound):
        n=len(points)
        truth=np.asarray(y)
        if truth.shape!=(n,) or truth.dtype.kind not in 'biufUS':raise ValueError('Invalid labels')
        if truth.dtype.kind=='f' and not np.isfinite(truth).all():raise ValueError('Invalid labels')
        classes,codes=np.unique(truth,return_inverse=True)
        if prototypes is None:
            prototypes,selection=select_mst_prototypes(points,truth)
        else:
            selection={'method':'supplied','seconds':0.}
        roots=list(prototypes)
        if not roots or any(not isinstance(t,(int,np.integer)) or not 0<=t<n for t in roots) or len(set(roots))!=len(roots):raise ValueError('Invalid prototypes')
        roots=[int(t) for t in roots]
        if set(codes[roots])!=set(range(len(classes))):raise ValueError('Every class needs a prototype')
        q=max(1,(n-1).bit_length())
        if q>self.search.max_index_qubits:raise ValueError('Index exceeds configured simulation limit')
        p=self.value_bits or max(1,(bound+1).bit_length())
        if p>30 or bound>=(1 << p)-1:raise ValueError('Precision does not leave a distinct infinity code')
        infinity=(1 << p)-1
        dimension=points.shape[1]
        b=max(1,int(points.max()).bit_length())
        r=SparseLayout.make(n,p,dimension=dimension,coordinate_bits=b)
        costs=np.full(n,infinity,dtype=np.int64);pred=np.full(n,-1,dtype=int);assigned=np.full(n,-1,dtype=int)
        memory=IdealMemory(r,costs,points=points)
        queue=[];ticket=0;done=set();updates=np.zeros(n,dtype=int)
        for s in roots:
            costs[s]=0;assigned[s]=codes[s];heapq.heappush(queue,(0,ticket,s));ticket+=1
        enumeration=GroverEnumerator(n,self.search)
        trace=[];cleanup=0;gate_count=0
        started=time.perf_counter()
        while queue:
            cs,_,s=heapq.heappop(queue)
            if s in done or cs!=costs[s]:continue
            done.add(s)
            kernel=SparseQRAMKernel(memory,s)
            found=sorted(enumeration.enumerate_kernel(kernel,source=s))
            for t in found:
                w=int(np.sum((points[s]-points[t])**2))
                value=max(cs,w)
                if not value<costs[t]:raise RuntimeError('Invalid measured improvement')
                costs[t]=value;pred[t]=s;assigned[t]=assigned[s];updates[t]+=1
                memory.cost_writes+=1;heapq.heappush(queue,(value,ticket,t));ticket+=1
            memory.finish_round(found)
            cleanup+=kernel.cleanup_checks
            gate_count+=2*len(kernel.distance_ops)*kernel.counters.phase_oracle_calls
            trace.append({'source':s,'source_cost_squared':int(cs),'updated':found,'search':enumeration.batches[-1]})
        seconds=time.perf_counter()-started
        if len(done)!=n or np.any(costs==infinity) or np.any(assigned<0):raise RuntimeError('Incomplete probabilistic conquest')
        self.X_=points.copy()
        self.classes_=classes;self.labels_=classes[assigned];self.costs_=costs.copy()
        self.predecessors_=pred;self.update_counts_=updates;self.prototypes_=np.array(roots)
        self.processing_order_=np.array([t['source'] for t in trace]);self.trace_=trace
        self.layout_=r;self.value_bits_=p;self._memory=memory;self._fitted=True
        self.prototype_selection_=selection
        space=1 << r.index_bits
        self.statistics_={
            'backend':'sparse_joint_registers_ideal_qram',
            'n':n,'dimension':dimension,'logical_qubits':r.num_qubits,'index_qubits':r.index_bits,
            'coordinate_bits':r.coordinate_bits,'value_bits':p,'stored_basis_slots':space,
            'dense_statevector_bytes_avoided':16*(1 << r.num_qubits),
            'compact_basis_and_amplitudes_bytes':space*24 if r.dtype is np.uint64 else None,
            'compact_memory_note':'24 bytes per slot only for uint64 labels; arbitrary-precision Python labels have additional size-dependent storage; excludes inputs and temporaries',
            'basis_storage':'uint64' if r.dtype is np.uint64 else 'Python arbitrary-precision integers',
            'weight_matrix_entries':0,
            'weight_matrix_bytes':0,
            'weight_precompute_seconds':0.,
            'input_feature_bytes':int(points.nbytes) if points is not None else 0,
            'ideal_memory_initial_input_values':n*dimension,
            'ideal_memory_initial_cost_values':n,
            'qram_storage_and_routing_included_in_qubit_count':False,
            'training_simulation_seconds':seconds,'sources_processed':len(trace),
            'prototype_selection':selection,
            'total_improvements':int(updates.sum()),'query_proxy':sum(math.sqrt(n*(len(t['updated'])+1)) for t in trace),
            'qram_read_calls':memory.read_calls,'simulator_qram_branch_reads':memory.branch_reads,
            'qram_cost_updates':memory.cost_writes,'qram_found_flag_writes_including_reset':memory.seen_writes,
            'oracle_cleanup_checks':cleanup,'distance_gate_applications':gate_count,
            'precomputed_marked_entries':0,'configured_failure_probability':self.search.failure_probability,
            'resource_model':'QRAM calls abstract; classical simulation costs are reported, not quantum runtime',
            **enumeration.counters.as_dict(),
        }

    def predict(self,X):
        """Classical minimax prediction, one distance vector at a time."""
        if not self._fitted:raise RuntimeError('Fit first')
        x=_integer_points(X)
        if x.shape[1]!=self.X_.shape[1]:raise ValueError('Feature dimension mismatch')
        order=self.processing_order_
        labels=[]
        for point in x:
            distance=np.sum((self.X_-point)**2,axis=1)
            best=order[np.argmin(np.maximum(distance[order],self.costs_[order]))]
            labels.append(self.labels_[best])
        return np.asarray(labels,dtype=self.labels_.dtype)

    def save(self,path,*,overwrite=False):
        if not self._fitted:raise RuntimeError('Fit first')
        path=Path(path)
        if path.suffix!='.npz':raise ValueError('Use .npz')
        if path.exists() and not overwrite:raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        meta={'format_version':1,'search':asdict(self.search),
              'layout':asdict(self.layout_),'statistics':self.statistics_,'trace':self.trace_}
        arrays={k:getattr(self,k+'_') for k in ['classes','labels','costs','predecessors','update_counts','prototypes','processing_order']}
        if self.X_ is not None:arrays['X']=self.X_
        np.savez_compressed(path,metadata=np.array(json.dumps(meta)),**arrays)
        return path

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            meta=json.loads(str(data['metadata']))
            if meta['format_version']!=1:raise ValueError('Unsupported model version')
            if 'X' not in data or not meta['layout']['feature_offsets']:
                raise ValueError('Saved model must contain coordinates and their registers')
            model=cls(search=SearchConfig(**meta['search']),value_bits=meta['layout']['value_bits'])
            for key in ['classes','labels','costs','predecessors','update_counts','prototypes','processing_order']:
                setattr(model,key+'_',data[key].copy())
            model.X_=data['X'].copy() if 'X' in data else None
            model.layout_=SparseLayout(**{**meta['layout'],'feature_offsets':tuple(meta['layout']['feature_offsets'])})
            model.value_bits_=model.layout_.value_bits
            model.statistics_=meta['statistics'];model.trace_=meta['trace'];model._fitted=True
            model.prototype_selection_=model.statistics_.get('prototype_selection',{'method':'supplied'})
        return model
