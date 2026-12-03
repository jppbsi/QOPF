"""Executable hybrid QOPF: Grover enumeration, sorted updates, classical predict."""
from dataclasses import asdict
import heapq
import json
import math
import operator
from pathlib import Path
import time

import numpy as np

from .grover import GroverEnumerator,SearchConfig
from .oracle import ConquestOracle


class IncompleteConquestError(RuntimeError):
    """A failed probabilistic enumeration left unreachable training samples."""


def _points(values):
    array=np.asarray(values,dtype=float)
    if array.ndim!=2 or not len(array) or not array.shape[1] or not np.isfinite(array).all():
        raise ValueError("X must be a nonempty finite matrix with at least one feature")
    return array


class QOPFClassifier:
    """Quantum-search conquest with supplied prototypes and ideal phase oracles.

    mode='quantum' numerically executes Grover phase/diffusion and measurements.
    mode='classical' enumerates by a vectorized full scan for comparison.
    Prediction is classical minimax OPF; quantum MST is outside this class.
    """
    def __init__(self,*,mode="quantum",search=None):
        if mode not in ("quantum","classical"):
            raise ValueError("mode must be 'quantum' or 'classical'")
        self.mode=mode
        self.search=search or SearchConfig()
        self._fitted=False

    def fit(self,X,y,*,prototypes):
        self._fitted=False
        points=_points(X).copy()
        truth=np.asarray(y)
        if truth.ndim!=1 or len(truth)!=len(points) or truth.dtype.kind not in "biufUS":
            raise ValueError("y must contain one numeric or string label per sample")
        if truth.dtype.kind in "fc" and not np.isfinite(truth).all():
            raise ValueError("Labels must be finite")
        classes,codes=np.unique(truth,return_inverse=True)
        try:
            roots=[operator.index(p) for p in prototypes]
        except TypeError as exc:
            raise ValueError("prototypes must contain integer training indices") from exc
        n=len(points)
        if not roots or len(set(roots))!=len(roots) or min(roots)<0 or max(roots)>=n:
            raise ValueError("Provide unique, valid prototype indices")
        if set(codes[roots])!=set(range(len(classes))):
            raise ValueError("Provide at least one prototype for every training class")
        if self.mode=="quantum" and (n-1).bit_length()>self.search.max_index_qubits:
            raise ValueError("Dataset exceeds the configured index-statevector simulation limit")
        enumerator=GroverEnumerator(n,self.search) if self.mode=="quantum" else None
        costs=np.full(n,np.inf)
        predecessors=np.full(n,-1,dtype=int)
        assigned=np.full(n,-1,dtype=int)
        updates=np.zeros(n,dtype=int)
        versions=np.zeros(n,dtype=int)
        settled=np.zeros(n,dtype=bool)
        queue=[]
        ticket=0
        for root in roots:
            costs[root]=0.
            assigned[root]=codes[root]
            heapq.heappush(queue,(0.,ticket,root,0))
            ticket+=1
        trace=[]
        stale=0
        started=time.perf_counter()
        while queue:
            cs,_,s,version=heapq.heappop(queue)
            if settled[s] or versions[s]!=version:
                stale+=1
                continue
            settled[s]=True
            oracle=ConquestOracle(points,costs,s)
            if enumerator is None:
                discovered=np.flatnonzero(oracle.simulator_table()).tolist()
                search_record={}
            else:
                discovered=enumerator(oracle)
                search_record=enumerator.batches[-1]
            sorting_started=time.perf_counter()
            targets=sorted(discovered)
            sorting_seconds=time.perf_counter()-sorting_started
            if len(set(targets))!=len(targets):
                raise RuntimeError("The enumerator returned duplicate indices")
            values=[oracle.verified_cost(t) for t in targets]
            finite=int(np.isfinite(costs[targets]).sum())
            for t,value in zip(targets,values):
                costs[t]=value
                predecessors[t]=s
                assigned[t]=assigned[s]
                updates[t]+=1
                versions[t]+=1
                heapq.heappush(queue,(value,ticket,t,int(versions[t])))
                ticket+=1
            k=len(targets)
            trace.append(dict(step=len(trace),source=s,source_cost_squared=cs,
                              improvements=k,first_discoveries=k-finite,decrease_keys=finite,
                              update_order=targets,sort_items=k,sort_seconds=sorting_seconds,
                              host_table_positions=oracle.host_table_positions,
                              host_table_distances=oracle.host_table_distances,
                              output_cost_evaluations=oracle.output_cost_evaluations,
                              query_proxy=math.sqrt(n*(k+1)),search=search_record))
        elapsed=time.perf_counter()-started
        counters=enumerator.counters.as_dict() if enumerator else {}
        statistics=dict(
            mode=self.mode,n=n,dimension=points.shape[1],prototypes=len(roots),
            sources_processed=len(trace),total_improvements=int(updates.sum()),
            query_proxy=sum(s["query_proxy"] for s in trace),
            phase_oracle_calls=counters.get("phase_oracle_calls",0),
            candidate_predicate_checks=counters.get("candidate_predicate_checks",0),
            output_cost_evaluations=sum(s["output_cost_evaluations"] for s in trace),
            host_table_positions=sum(s["host_table_positions"] for s in trace),
            host_table_distances=sum(s["host_table_distances"] for s in trace),
            classical_predicate_positions=n*len(trace) if enumerator is None else 0,
            sort_items=sum(s["sort_items"] for s in trace),
            sort_seconds=sum(s["sort_seconds"] for s in trace),
            queue_pushes=ticket,stale_heap_pops=stale,
            simulated_training_seconds=elapsed,
            configured_failure_probability=self.search.failure_probability if enumerator else 0.,
            searches=counters.get("searches",0),measurements=counters.get("measurements",0),
            state_preparations=counters.get("state_preparations",0),
            diffusion_steps=counters.get("diffusion_steps",0),
            found_flag_writes=counters.get("found_flag_writes",0),
            termination_returns=counters.get("termination_returns",0),
            simulation_backend="index_statevector_ideal_phase_oracle" if enumerator else "classical_scan",
        )
        self.statistics_=statistics
        self.trace_=trace
        if not np.isfinite(costs).all() or np.any(assigned<0):
            raise IncompleteConquestError("Enumeration terminated before reaching every node; "
                                          "retry with another seed or a smaller failure_probability")
        self.X_=points
        self.classes_=classes
        self.labels_=classes[assigned]
        self.costs_=costs
        self.predecessors_=predecessors
        self.update_counts_=updates
        self.prototypes_=np.asarray(roots,dtype=int)
        self.processing_order_=np.array([s["source"] for s in trace],dtype=int)
        self._fitted=True
        return self

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Call fit successfully or load a saved model before prediction")

    def predict(self,X):
        self._check_fitted()
        points=_points(X)
        if points.shape[1]!=self.X_.shape[1]:
            raise ValueError("Prediction features must match the training dimension")
        order=self.processing_order_
        result=[]
        for point in points:
            delta=self.X_[order]-point
            distances=np.einsum("ij,ij->i",delta,delta)
            candidates=np.maximum(self.costs_[order],distances)
            result.append(self.labels_[order[int(np.argmin(candidates))]])
        return np.asarray(result,dtype=self.classes_.dtype)

    def score(self,X,y):
        expected=np.asarray(y)
        predicted=self.predict(X)
        if expected.shape!=predicted.shape:
            raise ValueError("y must match the prediction count")
        return float(np.mean(predicted==expected))

    def save(self,path,*,overwrite=False):
        self._check_fitted()
        path=Path(path)
        if path.suffix!=".npz": raise ValueError("Use an .npz model filename")
        if path.exists() and not overwrite: raise FileExistsError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        config=asdict(self.search)
        config["seed"]=int(config["seed"])
        config["max_index_qubits"]=int(config["max_index_qubits"])
        np.savez_compressed(path,format_version=np.array(1),X=self.X_,classes=self.classes_,
                            labels=self.labels_,costs=self.costs_,predecessors=self.predecessors_,
                            updates=self.update_counts_,prototypes=self.prototypes_,order=self.processing_order_,
                            metadata=np.array(json.dumps(dict(mode=self.mode,search=config,
                                                              statistics=self.statistics_,trace=self.trace_))))
        return path

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            if int(data["format_version"])!=1: raise ValueError("Unsupported model format")
            metadata=json.loads(str(data["metadata"]))
            result=cls(mode=metadata["mode"],search=SearchConfig(**metadata["search"]))
            for field,key in (("X_","X"),("classes_","classes"),("labels_","labels"),
                              ("costs_","costs"),("predecessors_","predecessors"),
                              ("update_counts_","updates"),("prototypes_","prototypes"),
                              ("processing_order_","order")):
                setattr(result,field,data[key].copy())
            result.statistics_=metadata["statistics"]
            result.trace_=metadata["trace"]
            result._fitted=True
            return result
