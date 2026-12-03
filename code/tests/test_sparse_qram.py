"""Unitary memory semantics, gate equivalence, and full hybrid conquest."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from qopf.grover import SearchConfig
from qopf.reversible import ReversibleCircuit, constant_less_register, register_less_register, load_words
from qopf.sparse_qram import SparseLayout, IdealMemory, SparseQRAMKernel, SparseQRAMQOPF


class SparseQRAMTests(unittest.TestCase):
    def test_xor_read_is_reversible_with_padding_and_dirty_data(self):
        r=SparseLayout.make(3,3,dimension=1,coordinate_bits=2)
        memory=IdealMemory(r,np.array([0,7,5]),points=np.array([[0],[1],[2]]))
        memory.mark_seen(1)
        original=np.arange(1 << r.num_qubits,dtype=np.uint64)[::127]
        basis=original.copy()
        memory.read(basis,0)
        self.assertTrue(np.array_equal(basis & 3,original & 3))
        memory.read(basis,0)
        np.testing.assert_array_equal(basis,original)
        clean=np.arange(4,dtype=np.uint64)
        memory.read(clean,0)
        np.testing.assert_array_equal(r.word(clean,r.cost),[0,7,5,0])
        np.testing.assert_array_equal(r.word(clean,r.feature_offsets[0],2),[0,1,2,0])

    def test_comparison_matches_gate_circuit_on_dirty_registers(self):
        r=SparseLayout.make(3,3,dimension=1,coordinate_bits=2)
        memory=IdealMemory(r,np.array([1,7,5]),points=np.array([[0],[1],[2]]))
        kernel=SparseQRAMKernel(memory,0)
        rng=np.random.default_rng(5)
        original=rng.integers(0,1 << r.num_qubits,size=50,dtype=np.uint64)
        compare=ReversibleCircuit(r.num_qubits)
        constant_less_register(compare,1,tuple(range(r.cost,r.cost+3)),r.source_less)
        register_less_register(compare,tuple(range(r.distance,r.distance+3)),tuple(range(r.cost,r.cost+3)),r.distance_less,tuple(range(r.work,r.work+3)))
        basis=original.copy();kernel.compare(basis)
        expected=[next(iter(compare.apply({int(v):1}))) for v in original]
        np.testing.assert_array_equal(basis,expected)
        kernel.compare(basis)
        np.testing.assert_array_equal(basis,original)

    def test_coordinate_phase_and_diffusion_with_excluded_target(self):
        points=np.arange(4)[:,None]
        costs=np.array([0,1,4,0])
        memory=IdealMemory(SparseLayout.make(4,4,dimension=1,coordinate_bits=2),costs,points=points)
        kernel=SparseQRAMKernel(memory,3)
        for excluded in (False,True):
            if excluded:memory.mark_seen(2)
            expected=np.full(4,.5)
            for j in range(3):
                basis,amplitude=kernel.state_after(j)
                np.testing.assert_array_equal(basis,np.arange(4))
                np.testing.assert_allclose(amplitude,expected,atol=1e-12)
                if not excluded:expected[2]*=-1
                expected=2*expected.mean()-expected

    def test_arbitrary_precision_basis_labels(self):
        points=np.array([[51,35,14,2],[49,30,14,2],[47,32,13,2]])
        r=SparseLayout.make(3,13,dimension=4,coordinate_bits=7)
        self.assertGreater(r.num_qubits,64)
        memory=IdealMemory(r,np.array([0,8191,8191]),points=points)
        original=np.array([0,1,2,3],dtype=object)|(1 << (r.num_qubits-1))
        basis=original.copy();memory.read(basis,0);memory.read(basis,0)
        np.testing.assert_array_equal(basis,original)
        kernel=SparseQRAMKernel(memory,0)
        basis,amplitudes=kernel.state_after(1)
        np.testing.assert_array_equal(basis,np.arange(4))
        self.assertAlmostEqual(float(np.sum(abs(amplitudes)**2)),1)

    def test_coordinate_distance_without_answer_table(self):
        from experiments.opf_profile import profile_opf
        rng=np.random.default_rng(11)
        for n in (4,7):
            x=rng.integers(0,4,size=(n,2));y=np.arange(n)%2;roots=[0,1]
            reference=profile_opf(x,y,roots)
            with (
                patch('qopf.oracle.ConquestOracle.simulator_table',side_effect=AssertionError('No marked table')),
                patch('qopf.grover.StatevectorOracle.__init__',side_effect=AssertionError('No old phase oracle')),
            ):
                model=SparseQRAMQOPF(search=SearchConfig(seed=n)).fit(x,y,prototypes=roots)
            np.testing.assert_array_equal(model.costs_,reference.costs)
            np.testing.assert_array_equal(model.predecessors_,reference.predecessors)
            np.testing.assert_array_equal(model.labels_,reference.labels)
            np.testing.assert_array_equal(model.update_counts_,reference.update_counts)
            self.assertEqual(model.statistics_['qram_read_calls'],2*model.statistics_['phase_oracle_calls'])
            self.assertEqual(model.statistics_['oracle_cleanup_checks'],model.statistics_['phase_oracle_calls'])
            self.assertEqual(model.statistics_['weight_matrix_entries'],0)
            with tempfile.TemporaryDirectory() as d:
                path=model.save(Path(d)/'model.npz')
                loaded=SparseQRAMQOPF.load(path)
                np.testing.assert_array_equal(loaded.predict(x),model.predict(x))

    def test_input_precision_and_prototypes(self):
        x=np.array([[0],[1],[2]])
        for bad in (np.array([[.5],[1]]),np.array([[-1],[2]])):
            with self.assertRaises(ValueError):SparseQRAMQOPF().fit(bad,[0,1],prototypes=[0,1])
        with self.assertRaises(ValueError):SparseQRAMQOPF(value_bits=2).fit(x,[0,1,1],prototypes=[0,1])
        with self.assertRaises(ValueError):SparseQRAMQOPF().fit(x,[0,1,1],prototypes=[0])
        self.assertFalse(hasattr(SparseQRAMQOPF(),'fit_weights'))

    @unittest.skipUnless(importlib.util.find_spec('qiskit'),'optional Qiskit dependency')
    def test_feature_mode_qiskit_with_concrete_read_replacement(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
        x=np.array([[0],[1],[1],[0]])
        r=SparseLayout.make(4,2,dimension=1,coordinate_bits=1)
        memory=IdealMemory(r,np.array([0,2,1,0]),points=x)
        kernel=SparseQRAMKernel(memory,0)
        spec=kernel.to_qiskit(1,measure=False)
        # Replace only the ideal read with a QROM of raw data, for small QA.
        basis=np.arange(4,dtype=np.uint64);memory.read(basis,0)
        words=[int((b^np.uint64(t)) >> r.index_bits) for t,b in enumerate(basis)]
        read=ReversibleCircuit(r.num_qubits)
        load_words(read,tuple(range(r.index_bits)),words,tuple(range(r.index_bits,r.num_qubits)))
        concrete=QuantumCircuit(r.num_qubits);concrete.global_phase=spec.global_phase
        for entry in spec.data:
            if entry.operation.name=='IDEAL_QRAM_XOR_READ':concrete.compose(read.to_qiskit(),inplace=True)
            else:concrete.append(entry.operation,[spec.find_bit(q).index for q in entry.qubits])
        state=Statevector.from_instruction(concrete).data
        basis,amp=kernel.state_after(1)
        expected=np.zeros(1 << r.num_qubits,dtype=complex)
        expected[np.asarray(basis,dtype=int)]=amp
        np.testing.assert_allclose(state,expected,atol=1e-10)


if __name__=='__main__':unittest.main()
