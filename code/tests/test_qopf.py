"""Quantum evolution, unknown-k termination, full OPF trajectory and persistence."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.opf_profile import make_dataset,profile_opf
from qopf import GroverEnumerator,QOPFClassifier,SearchConfig,StatevectorOracle


class GroverTests(unittest.TestCase):
    def test_statevector_matches_grover_probability(self):
        for count in (0,1,2,4,7,8):
            mask=np.arange(8)<count
            kernel=StatevectorOracle(mask)
            theta=math.asin(math.sqrt(count/8))
            for iterations in range(8):
                state=kernel.state_after(iterations)
                self.assertAlmostEqual(float(np.dot(state,state)),1.,places=12)
                self.assertAlmostEqual(float(np.sum(state[:count]**2)),
                                       math.sin((2*iterations+1)*theta)**2,places=12)
            self.assertEqual(kernel.counters.phase_oracle_calls,28)
            self.assertEqual(kernel.counters.diffusion_steps,28)

    def test_unknown_number_of_marks_and_padding(self):
        for n in (1,3,7,8,17):
            for indices in ([],[0],list(range(n)),list(range(0,n,3))):
                mask=np.zeros(n,dtype=bool)
                mask[indices]=True
                for seed in (0,1):
                    search=GroverEnumerator(n,SearchConfig(seed=seed,failure_probability=1e-8))
                    found=search.enumerate_kernel(StatevectorOracle(mask))
                    self.assertEqual(sorted(found),sorted(set(indices)))
                    self.assertEqual(search.counters.found_flag_writes,len(found))
                    self.assertEqual(search.counters.termination_returns,1)
                    self.assertEqual(search.counters.searches,len(found)+1)
                    self.assertLessEqual(search.search_budget*(.75**search.repetitions),1e-8)

    def test_capped_window_success_bound(self):
        for size in (2,4,8,16,32):
            window=math.ceil(math.sqrt(size))
            for count in range(1,size):
                theta=math.asin(math.sqrt(count/size))
                probability=sum(math.sin((2*j+1)*theta)**2 for j in range(window))/window
                self.assertGreaterEqual(probability,.25-1e-12)

    def test_empty_oracle_terminates_without_a_completeness_scan(self):
        search=GroverEnumerator(8,SearchConfig(seed=2,failure_probability=1e-6))
        result=search.enumerate_kernel(StatevectorOracle(np.zeros(8,dtype=bool)))
        self.assertEqual(result,[])
        self.assertEqual(search.counters.capped_window_failures,search.repetitions)
        self.assertGreater(search.counters.measurements,0)


class QOPFTests(unittest.TestCase):
    def compare_reference(self,data,seed=0):
        X,y,roots=data
        model=QOPFClassifier(search=SearchConfig(seed=seed,failure_probability=1e-8)).fit(X,y,prototypes=roots)
        reference=profile_opf(X,y,roots)
        for field,other in (("costs_","costs"),("predecessors_","predecessors"),
                            ("labels_","labels"),("update_counts_","update_counts")):
            np.testing.assert_array_equal(getattr(model,field),getattr(reference,other))
        self.assertEqual([r["source"] for r in model.trace_],[r["source"] for r in reference.steps])
        self.assertEqual([r["improvements"] for r in model.trace_],[r["improvements"] for r in reference.steps])
        self.assertEqual(model.statistics_["query_proxy"],reference.summary["query_proxy"])
        self.assertEqual(model.statistics_["host_table_positions"],len(X)**2)
        self.assertEqual(model.statistics_["found_flag_writes"],reference.summary["total_improvements"])
        self.assertEqual(model.statistics_["output_cost_evaluations"],reference.summary["total_improvements"])
        self.assertEqual(model.statistics_["phase_oracle_calls"],model.statistics_["diffusion_steps"])
        return model

    def test_full_conquest_for_families(self):
        for family in ("separated","overlapping","elongated"):
            for seed in range(3):
                self.compare_reference(make_dataset(24,family,seed),seed)

    def test_ties_repeated_updates_and_four_dimensions(self):
        self.compare_reference((np.array([[0,0],[10,0],[6,0],[3,0]]),np.zeros(4,dtype=int),[0]))
        self.compare_reference((np.array([[-np.sqrt(5.),0.],[0.,0.],[1.,1.],[2.,0.],[5.,0.]]),
                                np.zeros(5,dtype=int),[0]))
        rng=np.random.default_rng(0)
        self.compare_reference((rng.integers(-5,6,size=(15,4)),np.arange(15)%3,[0,1,2]))

    def test_prediction_and_save_load(self):
        X=np.array([[0.,0.],[1.,0.],[9.,0.],[10.,0.]])
        y=np.array(["left","left","right","right"])
        model=QOPFClassifier(search=SearchConfig(failure_probability=1e-8)).fit(X,y,prototypes=[0,3])
        query=np.array([[.2,0.],[9.8,0.]])
        np.testing.assert_array_equal(model.predict(query),["left","right"])
        self.assertEqual(model.score(query,["left","right"]),1.)
        with tempfile.TemporaryDirectory() as directory:
            filename=model.save(Path(directory)/"model.npz")
            restored=QOPFClassifier.load(filename)
            np.testing.assert_array_equal(restored.predict(query),model.predict(query))
            np.testing.assert_array_equal(restored.costs_,model.costs_)
            self.assertEqual(restored.statistics_,model.statistics_)
            with self.assertRaises(FileExistsError): model.save(filename)

    def test_classical_mode_and_input_validation(self):
        data=make_dataset(16,"overlapping",3)
        classical=QOPFClassifier(mode="classical").fit(data[0],data[1],prototypes=data[2])
        reference=profile_opf(*data)
        np.testing.assert_array_equal(classical.costs_,reference.costs)
        self.assertEqual(classical.statistics_["classical_predicate_positions"],256)
        self.assertEqual(classical.statistics_["phase_oracle_calls"],0)
        with self.assertRaises(RuntimeError): QOPFClassifier().predict([[0,0]])
        for X,y,roots in (([[np.nan,0]],[0],[0]),([[0,0],[1,0]],[0,1],[0]),
                          ([[0,0]],[0],[.5]),([[0,0]],[0],[1])):
            with self.assertRaises(ValueError): QOPFClassifier().fit(X,y,prototypes=roots)
        with self.assertRaises(ValueError):
            QOPFClassifier(search=SearchConfig(max_index_qubits=1)).fit(data[0],data[1],prototypes=data[2])
        with self.assertRaises(ValueError): SearchConfig(failure_probability=0)


if __name__=="__main__": unittest.main()
