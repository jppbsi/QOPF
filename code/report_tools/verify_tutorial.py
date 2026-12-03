"""Check the tutorial's gate sequences against the implemented arithmetic."""
from qopf.reversible import ReversibleCircuit,register_less_register,constant_less_register
from qopf.feature_arithmetic import add_constant,squared_distance

def apply(c,b):
 return next(iter(c.apply({b:1})))

def verify():
 # The exact four-gate increment and carry order printed in the report.
 c=ReversibleCircuit(4);add_constant(c,range(4),1)
 assert [(g.target,g.controls) for g in c.gates]==[(3,(0,1,2)),(2,(0,1)),(1,(0,)),(0,())]
 for v in range(16):assert apply(c,v)==(v+1)%16
 # Controlled increment preserves its control, including on superpositions.
 c=ReversibleCircuit(5);add_constant(c,range(4),1,[4])
 for x in range(2):
  for r in range(16):assert apply(c,r+(x<<4))==((r+x)%16)+(x<<4)
 import math
 a=1/math.sqrt(2);assert c.apply({7:a,23:a})=={7:a,24:a}
 # Four blocks of the source-coordinate-3 distance example.
 c=ReversibleCircuit(6);blocks=[]
 for value,controls in [(9,()),(11,(4,)),(4,(4,5)),(8,(5,))]:
  b=ReversibleCircuit(6);add_constant(b,range(4),value,controls);blocks.append(b);c.extend(b)
 actual=squared_distance(6,[(4,5)],range(4),[3]);assert c.gates==actual.gates
 seq=[32]
 for b in blocks:seq.append(apply(b,seq[-1]))
 assert [v&15 for v in seq]==[0,9,9,9,1]
 for x in range(4):
  for r in range(16):
   b=r+(x<<4);v=apply(c,b);assert v==((r+(x-3)**2)%16)+(x<<4);assert apply(c.inverse(),v)==b
 # All pairs verify the first-differing-bit comparator and clean E.
 cmp=ReversibleCircuit(13);register_less_register(cmp,range(4),range(4,8),12,range(8,12))
 for r in range(16):
  for cost in range(16):
   for flag in range(2):
    b=r+(cost<<4)+(flag<<12);assert apply(cmp,b)==r+(cost<<4)+((flag^(r<cost))<<12)
 c=ReversibleCircuit(5);constant_less_register(c,3,range(4),4)
 for cost in range(16):assert apply(c,cost)==cost+((3<cost)<<4)
 # H-MCX-H equals a controlled Z; verify its action for all flag words.
 import numpy as np
 H=np.array([[1,1],[1,-1]])/math.sqrt(2);X=np.array([[0,1],[1,0]])
 for v in range(2):
  for f in range(2):
   for aa in range(2):
    op=H@(X if v*(1-f)*aa else np.eye(2))@H
    for b in range(2):
     state=np.eye(2)[:,b];np.testing.assert_allclose(op@state,(-1)**(v*(1-f)*aa*b)*state,atol=1e-15)
 return {'increment_inputs':16,'controlled_increment_inputs':32,'controlled_superposition':True,'distance_inputs_and_inverse':64,'distance_block_gate_lists_match_implementation':True,'distance_gate_count':len(actual.gates),'distance_accumulator_trace':[v&15 for v in seq],'comparator_inputs_including_flag':512,'constant_3_comparisons':16,'phase_flag_words':16}
if __name__=='__main__':
 import json
 print(json.dumps(verify(),indent=2))
