"""Check that arbitrary discovery orders reproduce the complete FIFO trajectory."""
import unittest

import numpy as np

from experiments.opf_profile import make_dataset,profile_opf
from experiments.ordered_conquest import (canonical_indices,reversed_classical_scan,
                                          run_ordered_conquest,shuffled_classical_scan)


class OrderedTests(unittest.TestCase):
    def assert_matches(self,reference,actual):
        for field in ("costs","predecessors","labels","update_counts"):
            np.testing.assert_array_equal(getattr(reference,field),getattr(actual,field))
        self.assertEqual([s["source"] for s in reference.steps],[s["source"] for s in actual.steps])
        self.assertEqual([s["improvements"] for s in reference.steps],[s["improvements"] for s in actual.steps])
        self.assertEqual(reference.summary["query_proxy"],actual.summary["query_proxy"])
        for s in actual.steps:
            self.assertEqual(s["update_order"],tuple(sorted(s["update_order"])))
            self.assertEqual(s["verification_queries"],s["improvements"])

    def test_random_discovery_orders(self):
        for family in ("separated","overlapping","elongated"):
            for seed in range(3):
                data=make_dataset(64,family,seed)
                reference=profile_opf(*data)
                for discovery_seed in range(3):
                    actual=run_ordered_conquest(*data,shuffled_classical_scan(discovery_seed))
                    self.assert_matches(reference,actual)

    def test_ties_change_counts_without_canonical_order(self):
        # Root -> s has bottleneck 5; a and b both reach cost 5 through s.
        # a offers x cost 17; b offers x cost 9. Their order changes U.
        points=np.array([[-np.sqrt(5.),0.],[0.,0.],[1.,1.],[2.,0.],[5.,0.]])
        data=(points,np.zeros(5,dtype=int),[0])
        reference=profile_opf(*data)
        ordered=run_ordered_conquest(*data,reversed_classical_scan)
        uncanonical=run_ordered_conquest(*data,reversed_classical_scan,canonical_order=False)
        self.assert_matches(reference,ordered)
        np.testing.assert_array_equal(reference.costs,uncanonical.costs)
        self.assertNotEqual(reference.summary["total_improvements"],uncanonical.summary["total_improvements"])
        self.assertNotEqual([s["source"] for s in reference.steps],[s["source"] for s in uncanonical.steps])

    def test_invalid_enumerator_outputs(self):
        for values in ([1,1],[3],[-1],[1.5],[True]):
            with self.assertRaises(ValueError): canonical_indices(values,3)
        data=(np.array([[0.,0.],[1.,0.]]),[0,0],[0])
        with self.assertRaises(ValueError):
            run_ordered_conquest(*data,lambda oracle:[oracle.source])

    def test_empty_batches(self):
        data=(np.array([[0.,0.],[1.,0.],[2.,0.]]),[0,1,2],[0,1,2])
        reference=profile_opf(*data)
        actual=run_ordered_conquest(*data,shuffled_classical_scan(0))
        self.assert_matches(reference,actual)
        self.assertEqual(actual.summary["total_improvements"],0)


if __name__=="__main__": unittest.main()
