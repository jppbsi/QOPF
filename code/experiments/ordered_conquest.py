"""Batch updates in canonical index order after enumerating improvements.

This is classical control code for a future quantum enumerator. The supplied
test enumerators scan classically and deliberately scramble the discovery
order; they are not Grover and their predicate calls are counted as classical.
The reference and native benchmark files remain unchanged for provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import operator
import time
from typing import Callable, Iterable

import numpy as np


def canonical_indices(found: Iterable[int], n: int) -> list[int]:
    """Consume the entire enumeration, reject invalid results, then sort by ID."""
    indices=[]
    for item in found:
        if isinstance(item,(bool,np.bool_)):
            raise ValueError("A node index cannot be boolean")
        try:
            index=operator.index(item)
        except TypeError as exc:
            raise ValueError("Node indices must be integers") from exc
        if index<0 or index>=n:
            raise ValueError(f"Node index {index} is outside [0, {n})")
        indices.append(index)
    indices.sort()
    if any(a==b for a,b in zip(indices,indices[1:])):
        raise ValueError("The enumerator returned a node more than once")
    return indices


class ImprovementOracle:
    """Classical predicate interface for one source and a stable cost map.

    The controller does not update C, P, L or Q until the iterator is exhausted
    and every returned result has been validated. No full-table snapshot is
    copied. The enumerator must return all marked indices exactly once, with
    its own success/error contract; completeness cannot be verified cheaply.
    """
    def __init__(self,points,costs,source):
        self._points=points
        self._costs=costs
        self.source=source
        self.n=len(costs)
        self.source_cost=float(costs[source])
        self.enumeration_queries=0
        self.verification_queries=0
        self.enumeration_distances=0
        self.verification_distances=0

    def _evaluate(self,t,verification=False):
        try:
            t=operator.index(t)
        except TypeError as exc:
            raise ValueError("Node indices must be integers") from exc
        if not 0<=t<self.n:
            raise ValueError("Invalid node index")
        if verification: self.verification_queries+=1
        else: self.enumeration_queries+=1
        if t==self.source or self._costs[t]<=self.source_cost:
            return False,None
        if verification: self.verification_distances+=1
        else: self.enumeration_distances+=1
        delta=self._points[t]-self._points[self.source]
        distance=float(np.einsum("i,i->",delta,delta))
        tentative=max(self.source_cost,distance)
        return tentative<float(self._costs[t]),tentative

    def is_marked(self,t):
        return self._evaluate(t)[0]

    def verify_and_cost(self,t):
        marked,value=self._evaluate(t,verification=True)
        if not marked:
            raise ValueError(f"Enumerator returned an unmarked node: {t}")
        return value


def shuffled_classical_scan(seed: int) -> Callable[[ImprovementOracle],Iterable[int]]:
    """Classically find every mark, then randomize discovery order for testing."""
    rng=np.random.default_rng(seed)
    def enumerate_indices(oracle):
        found=[t for t in range(oracle.n) if oracle.is_marked(t)]
        rng.shuffle(found)
        return found
    return enumerate_indices


def reversed_classical_scan(oracle):
    """Deterministic negative-control discovery order, using a classical scan."""
    return [t for t in range(oracle.n-1,-1,-1) if oracle.is_marked(t)]


@dataclass
class OrderedRun:
    costs: np.ndarray
    predecessors: np.ndarray
    labels: np.ndarray
    update_counts: np.ndarray
    steps: list[dict]

    @property
    def summary(self):
        return dict(
            sources_processed=len(self.steps),
            total_improvements=int(self.update_counts.sum()),
            enumeration_queries=sum(s["enumeration_queries"] for s in self.steps),
            verification_queries=sum(s["verification_queries"] for s in self.steps),
            enumeration_distances=sum(s["enumeration_distances"] for s in self.steps),
            verification_distances=sum(s["verification_distances"] for s in self.steps),
            sort_items=sum(s["sort_items"] for s in self.steps),
            sort_seconds=sum(s["sort_seconds"] for s in self.steps),
            query_proxy=sum(s["query_proxy"] for s in self.steps),
        )


def run_ordered_conquest(points,true_labels,prototypes,enumerate_indices,*,canonical_order=True):
    """Enumerate a full batch, canonicalize, validate, then update C/P/L/Q.

    With an exhaustive enumerator and canonical_order=True, the insertion order
    matches the scalar classical algorithm. False is only for negative controls.
    This function does not implement a coherent oracle or quantum enumeration.
    """
    points=np.asarray(points,dtype=float)
    truth=np.asarray(true_labels,dtype=int)
    roots=np.asarray(prototypes,dtype=int)
    if points.ndim!=2 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Provide a nonempty finite point matrix")
    n=len(points)
    if truth.shape!=(n,) or roots.ndim!=1 or not len(roots):
        raise ValueError("Provide one label per point and at least one prototype")
    if len(set(roots))!=len(roots) or np.any(roots<0) or np.any(roots>=n):
        raise ValueError("Prototype indices must be unique and in range")
    costs=np.full(n,np.inf)
    pred=np.full(n,-1,dtype=int)
    labels=np.full(n,-1,dtype=int)
    counts=np.zeros(n,dtype=int)
    versions=np.zeros(n,dtype=int)
    settled=np.zeros(n,dtype=bool)
    queue=[]
    ticket=0
    for p in roots:
        costs[p]=0.
        labels[p]=truth[p]
        heapq.heappush(queue,(0.,ticket,int(p),0))
        ticket+=1
    steps=[]
    while queue:
        cs,_,s,version=heapq.heappop(queue)
        if settled[s] or versions[s]!=version:
            continue
        settled[s]=True
        oracle=ImprovementOracle(points,costs,s)
        # The entire iterator is consumed before any OPF structure is changed.
        discovered=list(enumerate_indices(oracle))
        sort_started=time.perf_counter()
        ordered=canonical_indices(discovered,n)
        sort_seconds=time.perf_counter()-sort_started
        targets=ordered if canonical_order else [operator.index(t) for t in discovered]
        # Verify all proposed updates against the same current-cost map.
        new_costs=[oracle.verify_and_cost(t) for t in targets]
        finite=sum(np.isfinite(costs[t]) for t in targets)
        for t,value in zip(targets,new_costs):
            costs[t]=value
            pred[t]=s
            labels[t]=labels[s]
            counts[t]+=1
            versions[t]+=1
            heapq.heappush(queue,(value,ticket,t,int(versions[t])))
            ticket+=1
        k=len(targets)
        steps.append(dict(
            step=len(steps),source=s,source_cost_squared=cs,improvements=k,
            first_discoveries=k-int(finite),decrease_keys=int(finite),
            update_order=tuple(targets),sort_items=k,sort_seconds=sort_seconds,
            enumeration_queries=oracle.enumeration_queries,
            verification_queries=oracle.verification_queries,
            enumeration_distances=oracle.enumeration_distances,
            verification_distances=oracle.verification_distances,
            query_proxy=math.sqrt(n*(k+1)),
        ))
    return OrderedRun(costs,pred,labels,counts,steps)
