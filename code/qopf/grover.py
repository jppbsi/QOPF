"""Grover statevector simulation and bounded-error enumeration with unknown k.

GroverEnumerator uses a measure/verify/exclude kernel interface and never
receives the number of marked addresses. The legacy StatevectorOracle uses
a classical truth table; its construction is not a quantum query or hardware
QRAM. The newer SparseQRAMKernel supplies explicit memory and arithmetic
operations instead, without constructing that truth table.
"""
from dataclasses import asdict, dataclass
import math
import operator

import numpy as np


@dataclass(frozen=True)
class SearchConfig:
    """Search randomness, global error target and simulator size guard.

    failure_probability budgets premature enumeration termination over at
    most n*(n+1) search episodes, not hardware noise or discretization error.
    growth controls BBHT-style random windows; max_index_qubits bounds the
    address register only, not total workspace qubits.
    """
    seed: int = 0
    failure_probability: float = 1e-3
    growth: float = 8/7
    max_index_qubits: int = 12

    def __post_init__(self):
        if isinstance(self.seed,bool) or operator.index(self.seed)<0:
            raise ValueError("seed must be a nonnegative integer")
        if not math.isfinite(self.failure_probability) or not 0<self.failure_probability<1:
            raise ValueError("failure_probability must be strictly between 0 and 1")
        if not math.isfinite(self.growth) or not 1<self.growth<4/3:
            raise ValueError("growth must be strictly between 1 and 4/3")
        if isinstance(self.max_index_qubits,bool) or not 0<=operator.index(self.max_index_qubits)<=24:
            raise ValueError("max_index_qubits must be an integer between 0 and 24")


@dataclass
class SearchCounters:
    phase_oracle_calls: int = 0
    candidate_predicate_checks: int = 0
    state_preparations: int = 0
    measurements: int = 0
    diffusion_steps: int = 0
    found_flag_writes: int = 0
    searches: int = 0
    termination_returns: int = 0
    capped_window_failures: int = 0

    def as_dict(self):
        return asdict(self)


class StatevectorOracle:
    """Ideal phase oracle on a padded index register with mutable found flags.

    Real amplitudes are sufficient for this Grover circuit. Values of C and X
    and reversible arithmetic ancillas are abstracted into the phase oracle.
    Only the simulator kernel can inspect the truth table.
    """
    def __init__(self,marked,*,max_index_qubits=12):
        marked=np.asarray(marked,dtype=bool)
        if marked.ndim!=1 or not len(marked):
            raise ValueError("Provide a nonempty one-dimensional oracle table")
        self.n=len(marked)
        self.index_qubits=(self.n-1).bit_length()
        if self.index_qubits>max_index_qubits:
            raise ValueError(f"Index register needs {self.index_qubits} qubits; simulator limit is "
                             f"{max_index_qubits}. Increase max_index_qubits explicitly for a larger simulation.")
        self.space=1<<self.index_qubits
        self._active=np.zeros(self.space,dtype=bool)
        self._active[:self.n]=marked
        self.counters=SearchCounters()

    def state_after(self,iterations):
        iterations=operator.index(iterations)
        if iterations<0:
            raise ValueError("iterations must be nonnegative")
        state=np.full(self.space,1/math.sqrt(self.space))
        self.counters.state_preparations+=1
        for _ in range(iterations):
            state[self._active]*=-1
            self.counters.phase_oracle_calls+=1
            state=2*state.mean()-state
            self.counters.diffusion_steps+=1
        return state

    def measure(self,iterations,rng):
        state=self.state_after(iterations)
        probabilities=state*state
        probabilities/=probabilities.sum()
        self.counters.measurements+=1
        return int(rng.choice(self.space,p=probabilities))

    def verify(self,index):
        self.counters.candidate_predicate_checks+=1
        return 0<=index<self.n and bool(self._active[index])

    def exclude(self,index):
        if not 0<=index<self.n or not self._active[index]:
            raise ValueError("Only a newly verified marked address can be excluded")
        self._active[index]=False
        self.counters.found_flag_writes+=1


class GroverEnumerator:
    """BBHT-style random windows, then a conservative capped stopping rule.

    For M=ceil(sqrt(L)), a random j in [0,M) has success probability at least
    1/4 whenever any valid mark remains (BBHT averaging lemma). R failed trials
    at that window have false-termination probability at most (3/4)^R.
    N sources with at most N+1 search episodes each give a union-bound budget
    N*(N+1). No oracle-table cardinality or completeness scan drives stopping.
    """
    def __init__(self,n,config=None):
        self.n=operator.index(n)
        if self.n<1:
            raise ValueError("n must be positive")
        self.config=config or SearchConfig()
        self.rng=np.random.default_rng(self.config.seed)
        self.search_budget=self.n*(self.n+1)
        log_inverse_epsilon=math.log(self.search_budget)-math.log(self.config.failure_probability)
        self.repetitions=math.ceil(log_inverse_epsilon/math.log(4/3))
        self.log_per_search_failure_budget=-log_inverse_epsilon
        self.counters=SearchCounters()
        self.batches=[]

    def _search(self,kernel):
        if self.counters.searches>=self.search_budget:
            raise RuntimeError("Search episode budget exhausted")
        self.counters.searches+=1
        kernel.counters.searches+=1
        window=1
        maximum=math.ceil(math.sqrt(kernel.space))
        failed_at_cap=0
        while True:
            iterations=int(self.rng.integers(window))
            candidate=kernel.measure(iterations,self.rng)
            if kernel.verify(candidate):
                return candidate
            if window==maximum:
                failed_at_cap+=1
                kernel.counters.capped_window_failures+=1
                if failed_at_cap>=self.repetitions:
                    kernel.counters.termination_returns+=1
                    return None
            window=min(maximum,max(window+1,math.ceil(self.config.growth*window)))

    def enumerate_kernel(self,kernel,*,source=None):
        """Public for search tests; only measure/verify/exclude expose results."""
        if kernel.n!=self.n:
            raise ValueError("Oracle size differs from the configured search universe")
        found=[]
        while True:
            candidate=self._search(kernel)
            if candidate is None:
                break
            kernel.exclude(candidate)
            found.append(candidate)
        record=dict(source=source,search_space_size=kernel.space,index_qubits=kernel.index_qubits,
                    returned_items=len(found),capped_window_repetitions=self.repetitions,
                    log_per_search_failure_budget=self.log_per_search_failure_budget,
                    **kernel.counters.as_dict())
        # searches was already charged globally to enforce the budget.
        for key,value in kernel.counters.as_dict().items():
            if key!="searches": setattr(self.counters,key,getattr(self.counters,key)+value)
        self.batches.append(record)
        return found

    def __call__(self,oracle):
        kernel=StatevectorOracle(oracle.simulator_table(),
                                 max_index_qubits=self.config.max_index_qubits)
        return self.enumerate_kernel(kernel,source=oracle.source)
