"""A demo deve calcular a distância por portas, sem a antiga tabela de respostas."""
import argparse
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

HAS_QISKIT=importlib.util.find_spec('qiskit') is not None
if HAS_QISKIT:
    from experiments.run_feature_demo import dataset, make_layout, build_feature_oracle, train


@unittest.skipUnless(HAS_QISKIT,'optional Qiskit dependency')
class FeatureDemoTests(unittest.TestCase):
    def test_feature_oracle_marks_improvement_and_cleans_registers(self):
        x,_,_=dataset('four')
        layout=make_layout(x)
        state={i:.5 for i in range(4)}
        for seen,marked in [(set(),{2}),({2},set())]:
            circuit,_=build_feature_oracle(x,np.array([0,1,4,0.]),3,seen,layout)
            result=circuit.apply(state)
            self.assertEqual(result,{i:(-.5 if i in marked else .5) for i in range(4)})
            self.assertEqual(circuit.inverse().apply(result),state)

    def test_full_competition_without_old_answer_table(self):
        x,y,roots=dataset('four')
        args=argparse.Namespace(backend='sparse',device='CPU',threads=1,seed=0,failure_probability=1e-3,case='four')
        with (
            patch('qopf.oracle.ConquestOracle.simulator_table',side_effect=AssertionError('No answer table')),
            patch('qopf.grover.StatevectorOracle.__init__',side_effect=AssertionError('No index-only answer oracle')),
        ):
            stats,trace=train(x,y,roots,args)
        self.assertEqual(stats['costs'],[0.,1.,1.,0.])
        self.assertEqual(stats['predecessors'],[-1,0,3,-1])
        self.assertEqual(stats['labels'],[0,0,1,1])
        self.assertEqual([r['updated'] for r in trace],[[1,2],[2],[],[]])
        self.assertEqual(stats['updates'],3)

    def test_resource_widths_and_infinity_sentinel(self):
        for name,qubits in [('four',20),('eight',26),('grid16',27)]:
            x,_,_=dataset(name);r=make_layout(x)
            self.assertEqual(r.num_qubits,qubits)
            self.assertLess(int(np.sum((x.max(0)-x.min(0))**2)),(1 << r.value_bits)-1)


if __name__=='__main__':unittest.main()
