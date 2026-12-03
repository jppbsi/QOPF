"""Reproduce the report's clean phase oracle and Grover example with gate-computed distances.

Run from the repository root with:
    .venv/bin/python -m docs.qopf_delivery_v12.verify_oracles

Only the existing memory/kernel operations produce the phase. The expected
vector below is an independent assertion, not an input to oracle construction.
"""
import json
import numpy as np
from qopf.sparse_qram import IdealMemory, SparseLayout, SparseQRAMKernel


def verify():
    points = np.arange(4, dtype=np.int64).reshape(-1, 1)
    costs = np.array([0, 1, 4, 0], dtype=np.int64)
    records = []
    for mode in ('circuit',):
        layout = SparseLayout.make(4, 4, dimension=1, coordinate_bits=2)
        memory = IdealMemory(layout, costs.copy(),
                             points=points)
        kernel = SparseQRAMKernel(memory, source=3)
        basis = kernel.indices.copy()
        amplitudes = np.full(4, .5, dtype=np.complex128)
        kernel.apply_oracle(basis, amplitudes)
        np.testing.assert_array_equal(basis, kernel.indices)
        np.testing.assert_allclose(amplitudes, [.5, .5, -.5, .5])
        assert memory.read_calls == 2
        _, grover = kernel.state_after(1)
        np.testing.assert_allclose(grover, [0, 0, 1, 0], atol=1e-14)
        # Found flags are read dynamically; excluding the target removes its phase.
        kernel.exclude(2)
        basis = kernel.indices.copy()
        amplitudes = np.full(4, .5, dtype=np.complex128)
        kernel.apply_oracle(basis, amplitudes)
        np.testing.assert_array_equal(basis, kernel.indices)
        np.testing.assert_allclose(amplitudes, [.5] * 4)
        records.append({'mode': mode, 'source': 3, 'processing_qubits': layout.num_qubits,
                        'forward_distance_gates': len(kernel.distance_ops),
                        'clean_phase_correct': True, 'one_grover_step_correct': True,
                        'seen_exclusion_correct': True})
    return records


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
