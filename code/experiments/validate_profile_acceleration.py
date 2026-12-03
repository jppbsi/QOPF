"""Check exact optimized-profile parity on ties, zero edges and irregular sizes."""
import argparse,json
from pathlib import Path
import numpy as np
from .native_profile import profile_native
from .gpu_profile_feasibility import cpu_run,gpu_run,match

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--gpu',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rng=np.random.default_rng(92)
 cases=[np.zeros((4,2)),np.array([[0,0],[0,0],[1,0],[1,0],[2,0],[2,0]]),rng.integers(0,5,(17,2)).astype(float)]
 checks=[]
 for i,x in enumerate(cases):
  y=np.arange(len(x))%2;roots=np.array([0,1]);ref=profile_native(x,y,roots);cpu=cpu_run(x,y,roots)
  for field in ['costs','predecessors','labels','update_counts']:np.testing.assert_array_equal(getattr(ref,field),getattr(cpu,field))
  assert [(r['source'],r['improvements']) for r in ref.steps]==[(r['source'],r['improvements']) for r in cpu.steps]
  assert all(r['heap_size_after_step']<=len(x) for r in cpu.steps)
  if a.gpu:
   arr,tr,stats=gpu_run(x,y,roots);match(ref,arr,tr)
  checks.append(dict(case=i,n=len(x),indexed_equal=True,gpu_equal=a.gpu))
 a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps({'checks':checks,'all_equal':True},indent=2));print(a.output)
if __name__=='__main__':main()
