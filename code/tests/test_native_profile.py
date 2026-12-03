"""Check full trajectory equivalence before using the compiled backend at scale."""
import unittest

import numpy as np

from experiments.native_profile import build_native, profile_native
from experiments.opf_profile import make_dataset, profile_opf


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary=build_native()

    def compare(self, points, labels, prototypes):
        reference=profile_opf(points,labels,prototypes)
        native=profile_native(points,labels,prototypes,self.binary)
        for field in ("costs","predecessors","labels","update_counts"):
            np.testing.assert_array_equal(getattr(reference,field),getattr(native,field))
        for expected,actual in zip(reference.steps,native.steps):
            self.assertEqual({k:v for k,v in expected.items() if k!="distance_seconds"},
                             {k:v for k,v in actual.items() if k!="distance_seconds"})
        for field,value in reference.summary.items():
            if "seconds" not in field:
                self.assertEqual(value,native.summary[field],field)

    def test_synthetic_trajectories(self):
        for family in ("separated","overlapping","elongated"):
            for seed in range(3):
                for n in (32,128,512):
                    self.compare(*make_dataset(n,family,seed))

    def test_ties_and_repeated_updates(self):
        self.compare(np.array([[0,0],[10,0],[6,0],[3,0]]),[0]*4,[0])
        self.compare(np.array([[0,0],[0,0],[1,0],[-1,0],[0,1],[0,-1]]),[0,1,0,1,0,1],[0,1])
        self.compare(np.array([[0,0],[1,0],[2,0]]),[0,1,2],[0,1,2])


if __name__=="__main__":
    unittest.main()
