"""Data access and honest accounting for an ideal-oracle classical simulator."""
import numpy as np


class ConquestOracle:
    def __init__(self,points,costs,source):
        self.points=points
        self.costs=costs
        self.source=int(source)
        self.n=len(costs)
        self.source_cost=float(costs[source])
        self.host_table_positions=0
        self.host_table_distances=0
        self.output_cost_evaluations=0
        self._table=None

    def simulator_table(self):
        """Classical setup, charged separately; not available to BBHT decisions."""
        if self._table is None:
            eligible=np.flatnonzero(self.costs>self.source_cost)
            delta=self.points[eligible]-self.points[self.source]
            distances=np.einsum("ij,ij->i",delta,delta)
            tentative=np.maximum(self.source_cost,distances)
            self._table=np.zeros(self.n,dtype=bool)
            self._table[eligible]=tentative<self.costs[eligible]
            self.host_table_positions+=self.n
            self.host_table_distances+=len(eligible)
        return self._table

    def verified_cost(self,t):
        self.output_cost_evaluations+=1
        if not 0<=t<self.n or t==self.source or self.costs[t]<=self.source_cost:
            raise ValueError("An unmarked index was returned by the enumerator")
        delta=(self.points[t]-self.points[self.source])[None,:]
        distance=float(np.einsum("ij,ij->i",delta,delta)[0])
        value=max(self.source_cost,distance)
        if not value<float(self.costs[t]):
            raise ValueError("An unmarked index was returned by the enumerator")
        return value
