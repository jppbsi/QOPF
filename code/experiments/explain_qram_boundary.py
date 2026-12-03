"""Show executable ideal-memory semantics versus an opaque Qiskit instruction.

Run from the repository root:
python -m experiments.explain_qram_boundary --qiskit
Without --qiskit the example needs NumPy only. No QPU or IBM account is used.
"""
import argparse
import numpy as np
from qopf.sparse_qram import SparseLayout,IdealMemory,SparseQRAMKernel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qiskit',action='store_true',help='Also inspect the exported memory instruction')
    args=parser.parse_args()
    layout=SparseLayout.make(4,4,dimension=1,coordinate_bits=2)
    points=np.array([[0],[1],[2],[3]],dtype=np.int64)
    # Current costs at a frozen source-3 round, not a precomputed list of improvements.
    costs=np.array([0,1,4,0],dtype=np.int64)
    memory=IdealMemory(layout,costs,points=points)
    original=np.arange(4,dtype=layout.dtype)
    basis=original.copy()
    memory.read(basis,source=3)
    print('After the simulated read: target, feature, current cost, distance register')
    for t in range(4):
        row=basis[t:t+1]
        print(t,int(layout.word(row,layout.feature_offsets[0],2)[0]),
              int(layout.word(row,layout.cost)[0]),int(layout.word(row,layout.distance)[0]))
    memory.read(basis,source=3)
    np.testing.assert_array_equal(basis,original)
    print('Inverse read clears payload:',np.array_equal(basis,original))
    print('Ideal read count:',memory.read_calls,'classical branch visits:',memory.branch_reads)
    if args.qiskit:
        circuit=SparseQRAMKernel(memory,source=3).to_qiskit(iterations=1,measure=True)
        reads=[item.operation for item in circuit.data if item.operation.name=='IDEAL_QRAM_XOR_READ']
        assert len(reads)==2 and all(op.definition is None for op in reads)
        print('QuantumCircuit exported; memory instruction:',reads[0].name)
        print('Memory gate decomposition:',reads[0].definition)
        print('This backend provides no hardware target implementation of that instruction.')
        print('The actual distance, comparison and diffusion gates are present in the export.')

if __name__=='__main__':main()
