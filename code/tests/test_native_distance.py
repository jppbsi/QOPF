"""The optional native CPU executor must preserve the reversible gate semantics."""
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from qopf.native_distance import compile_library,NativeDistanceProgram,native_distance_backend
from qopf.reversible import ReversibleCircuit
from qopf import OPFClassifier,SearchConfig
from experiments.evaluate_classifier import assert_same_conquest


@unittest.skipUnless(shutil.which('g++'),'g++ is required for the optional backend')
class NativeDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.lib=compile_library(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_gates_inverse_and_wide_registers(self):
        rng=np.random.default_rng(41)
        for width in [4,55,78,147,160,215]:
            circuit=ReversibleCircuit(width)
            for _ in range(60):
                target=int(rng.integers(width))
                options=[q for q in range(width) if q!=target]
                controls=rng.choice(options,size=min(len(options),int(rng.integers(6))),replace=False).tolist()
                circuit.x(target,controls)
            for rows in [1,17,64,128]:
                with self.subTest(width=width,rows=rows):
                    raw=[int.from_bytes(rng.bytes((width+7)//8),'little')&((1<<width)-1) for _ in range(rows)]
                    dtype=np.uint64 if width<=63 else object
                    original=np.asarray(raw,dtype=dtype);state=original.copy()
                    program=NativeDistanceProgram(self.lib,circuit);program.apply(state)
                    expected=np.array([next(iter(circuit.apply({int(v):1}))) for v in raw],dtype=dtype)
                    np.testing.assert_array_equal(state,expected)
                    program.apply(state,inverse=True);np.testing.assert_array_equal(state,original)

    def test_source_keyed_library_is_reused(self):
        with patch('qopf.native_distance.subprocess.run') as compiler:
            library=compile_library(self.tmp.name)
        compiler.assert_not_called()
        self.assertEqual(library._name,self.lib._name)

    def test_complete_classifier_matches_default_and_restores_backend(self):
        from qopf.sparse_qram import SparseQRAMKernel
        x=np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]],float)
        y=np.array([0]*4+[1]*4)
        original=SparseQRAMKernel.distance
        standard=OPFClassifier(decimals=0,search=SearchConfig(seed=0)).fit(x,y)
        with native_distance_backend(self.tmp.name):
            native=OPFClassifier(decimals=0,search=SearchConfig(seed=0)).fit(x,y)
        self.assertIs(SparseQRAMKernel.distance,original)
        assert_same_conquest(native,standard,x)
        for counter in ['phase_oracle_calls','distance_gate_applications','qram_read_calls']:
            self.assertEqual(native.model_.statistics_[counter],standard.model_.statistics_[counter])
        self.assertEqual(native.model_.statistics_['weight_matrix_entries'],0)

if __name__=='__main__':unittest.main()
