"""Check each report snapshot using the actual oracle kernel and gate program.

Run: python -m docs.qopf_report_v6.verify_walkthrough
Expected values below are assertions, never inputs to an oracle truth table.
"""
import json
import numpy as np
from qopf.sparse_qram import IdealMemory, SparseLayout, SparseQRAMKernel, SparseQRAMQOPF


def verify():
    layout = SparseLayout.make(4, 4, dimension=1, coordinate_bits=2)
    points = np.arange(4, dtype=np.int64).reshape(-1, 1)
    memory = IdealMemory(layout, np.array([0, 1, 4, 0]), points=points)
    kernel = SparseQRAMKernel(memory, 3)
    basis = np.array([2], dtype=layout.dtype)
    amplitude = np.array([1 + 0j])
    snapshots = []

    def snapshot(name):
        word = lambda offset, width: format(int(layout.word(basis, offset, width)[0]), f'0{width}b')
        snapshots.append(dict(stage=name, T=word(0, 2), X=word(layout.feature_offsets[0], 2),
                              C=word(layout.cost, 4), R=word(layout.distance, 4), E=word(layout.work, 4),
                              VFAB=''.join(word(offset, 1) for offset in [layout.valid, layout.seen, layout.source_less, layout.distance_less]),
                              amplitude_real=float(amplitude[0].real)))
    snapshot('initial')
    memory.read(basis, 3); snapshot('read')
    kernel.distance(basis); snapshot('distance')
    assert int(layout.word(basis, layout.distance)[0]) == 1
    kernel.compare(basis); snapshot('compare')
    assert snapshots[-1]['VFAB'] == '1011'
    assert snapshots[-1]['E'] == '0000'
    kernel.phase(basis, amplitude); snapshot('phase')
    kernel.compare(basis); kernel.distance(basis, inverse=True); memory.read(basis, 3)
    snapshot('clean')
    assert int(basis[0]) == 2 and amplitude[0] == -1
    _, state = kernel.state_after(1)
    np.testing.assert_allclose(state, [0, 0, 1, 0])
    # Check the full distance gate sequence on every coordinate and its inverse.
    for x in range(4):
        b = np.array([x << layout.feature_offsets[0]], dtype=layout.dtype)
        kernel.distance(b)
        assert int(layout.word(b, layout.distance)[0]) == (x-3)**2
        kernel.distance(b, inverse=True)
        assert int(b[0]) == x << layout.feature_offsets[0]
    eight = np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]])
    model = SparseQRAMQOPF().fit(eight, np.array(['A']*4+['B']*4), prototypes=[0,7])
    assert model.layout_.num_qubits == 26
    assert model.statistics_['total_improvements'] == 11
    return {'four_sample_register_snapshots': snapshots, 'all_four_distances_and_inverses_checked': True,
            'grover_one_step_correct': True, 'eight_sample_full_conquest': {'processing_qubits': 26,
            'improvements': 11, 'costs': model.costs_.tolist(), 'predictions_on_training': model.labels_.tolist()}}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
