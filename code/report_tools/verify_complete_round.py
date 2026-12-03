"""Reproduce the complete source-3 round using the real unknown-count controller."""
import json
import numpy as np
from qopf.sparse_qram import SparseLayout, IdealMemory, SparseQRAMKernel, SparseQRAMQOPF
from qopf.grover import GroverEnumerator,SearchConfig

class TracedKernel(SparseQRAMKernel):
    def __init__(self,*args):
        super().__init__(*args);self.attempts=[]
    def measure(self,iterations,rng):
        candidate=super().measure(iterations,rng)
        self.attempts.append({'iterations':iterations,'candidate':candidate})
        return candidate

def verify():
    x=np.arange(4,dtype=np.int64).reshape(-1,1)
    costs=np.array([0,15,15,0]);memory=IdealMemory(SparseLayout.make(4,4,dimension=1,coordinate_bits=2),costs,points=x)
    enum=GroverEnumerator(4,SearchConfig(seed=0,failure_probability=1e-3))
    k0=TracedKernel(memory,0);first=sorted(enum.enumerate_kernel(k0,source=0));assert first==[1,2]
    for t in first:costs[t]=(t-0)**2
    memory.finish_round(first)
    assert costs.tolist()==[0,1,4,0]
    kernel=TracedKernel(memory,3)
    found=sorted(enum.enumerate_kernel(kernel,source=3));assert found==[2]
    assert costs.tolist()==[0,1,4,0] # frozen throughout enumeration
    reads_before_update=memory.read_calls
    for t in found:costs[t]=max(0,(t-3)**2)
    memory.finish_round(found)
    assert costs.tolist()==[0,1,1,0] and not memory.seen.any()
    # Exact amplitude sequence for the logical diffusion construction.
    h=np.array([[1,1],[1,-1]])/np.sqrt(2);hh=np.kron(h,h)
    xx=np.fliplr(np.eye(4));cz=np.diag([1,1,1,-1])
    state=np.array([.5,.5,-.5,.5]);states={'after_oracle':state.tolist()}
    for name,op in [('H_both',hh),('X_both',xx),('CZ',cz),('X_both_again',xx),('H_both_again',hh),('global_minus',-np.eye(4))]:
        state=op@state;states[name]=np.round(state,12).tolist()
    np.testing.assert_allclose(state,[0,0,1,0],atol=1e-14)
    model=SparseQRAMQOPF().fit(x,np.array(['A','A','B','B']),prototypes=[0,3])
    assert model.costs_.tolist()==[0,1,1,0]
    assert model.predecessors_.tolist()==[-1,0,3,-1]
    assert model.labels_.tolist()==['A','A','B','B']
    return {'source':3,'seed':0,'predecessor_round_found':first,'found':found,'attempts':kernel.attempts,
            'source_3_counters':enum.batches[-1],'new_costs':costs.tolist(),
            'seen_flags_reset':True,'costs_frozen_until_enumeration_complete':True,'diffusion_states':states}
if __name__=='__main__':print(json.dumps(verify(),indent=2))
