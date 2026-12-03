import unittest
from qopf.reversible import ReversibleCircuit,constant_less_register,register_less_register

class GateTests(unittest.TestCase):
    def test_quantum_comparators_exhaustively(self):
        for bits in (1,2,3,4):
            left=tuple(range(bits))
            right=tuple(range(bits,2*bits))
            scratch=tuple(range(2*bits,3*bits))
            flag=3*bits
            comparator=ReversibleCircuit(flag+1)
            register_less_register(comparator,left,right,flag,scratch)
            for a in range(1<<bits):
                constant=ReversibleCircuit(bits+1)
                constant_less_register(constant,a,tuple(range(bits)),bits)
                for b in range(1<<bits):
                    initial=a|(b<<bits)
                    final=comparator.apply({initial:1.})
                    self.assertEqual(final,{initial|((int(a<b))<<flag):1.})
                    self.assertEqual(constant.apply({b:1.}),{b|(int(a<b)<<bits):1.})

