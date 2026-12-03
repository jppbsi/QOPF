"""MST selection, supervised pipeline, leakage boundaries and metrics."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from qopf.classification import OPFClassifier, classification_metrics, stratified_holdout
from qopf.prototypes import select_mst_prototypes
from qopf.sparse_qram import SparseQRAMQOPF


class PrototypeTests(unittest.TestCase):
    def test_boundary_endpoints_and_zero_weight_edges(self):
        x=np.arange(4)[:,None]
        roots,meta=select_mst_prototypes(x,[0,0,1,1])
        np.testing.assert_array_equal(roots,[1,2])
        self.assertEqual(meta['mst_total_weight'],3)
        self.assertEqual(meta['boundary_edges'],[[1,2,1.]])
        roots,meta=select_mst_prototypes(np.array([[0],[0],[2]]),[0,1,1])
        self.assertIn([0,1,0.],meta['boundary_edges'])
        self.assertIn(0,roots);self.assertIn(1,roots)

    def test_prim_weight_against_exhaustive_spanning_trees(self):
        x=np.array([[0,0],[1,0],[0,2],[3,3]])
        w=np.sum((x[:,None]-x[None,:])**2,axis=2)
        edges=list(itertools.combinations(range(4),2));best=float('inf')
        for selected in itertools.combinations(edges,3):
            components=[{i} for i in range(4)]
            for a,b in selected:
                first=next(c for c in components if a in c)
                second=next(c for c in components if b in c)
                if first is not second:
                    components.remove(first);components.remove(second);components.append(first|second)
            if len(components)==1:best=min(best,sum(w[a,b] for a,b in selected))
        a,features=select_mst_prototypes(x,[0,0,1,1])
        self.assertEqual(features['mst_total_weight'],best)
        self.assertEqual(features['distance_evaluations'],6)

    def test_single_class_and_direct_sparse_auto_selection(self):
        roots,meta=select_mst_prototypes(np.array([[0],[1]]),['a','a'])
        np.testing.assert_array_equal(roots,[0]);self.assertTrue(meta['single_class_fallback'])
        x=np.arange(4)[:,None];w=(x-x.T)**2
        model=SparseQRAMQOPF().fit(x,[0,0,1,1])
        np.testing.assert_array_equal(model.prototypes_,[1,2])
        self.assertEqual(model.prototype_selection_['method'],'mst_boundary')


class PipelineTests(unittest.TestCase):
    def test_complete_classifiers_and_persistence(self):
        x=np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]])
        y=np.array(['a']*4+['b']*4)
        quantum=OPFClassifier(decimals=0).fit(x,y)
        classical=OPFClassifier(conquest='classical',decimals=0).fit(x,y)
        for field in ('costs_','predecessors_','labels_','prototypes_','update_counts_','processing_order_'):
            np.testing.assert_array_equal(getattr(quantum.model_,field),getattr(classical.model_,field))
        np.testing.assert_array_equal(quantum.predict(x),classical.predict(x))
        self.assertEqual(quantum.score(x,y),1)
        for model in (quantum,classical):
            with tempfile.TemporaryDirectory() as d:
                file=model.save(Path(d)/'model.npz')
                restored=OPFClassifier.load(file)
                np.testing.assert_array_equal(restored.predict(x),model.predict(x))
                np.testing.assert_array_equal(restored.prototypes_,model.prototypes_)

    def test_train_only_encoding_and_no_test_clipping(self):
        x=np.array([[-2.],[-1.],[1.],[2.]])
        model=OPFClassifier(conquest='classical',decimals=0).fit(x,['a','a','b','b'])
        before=json.dumps(model.prototype_selection_,sort_keys=True)
        prediction=model.predict([[-5.]])
        order=model.model_.processing_order_
        distances=np.array([9.,16.,36.,49.])
        best=order[np.argmin(np.maximum(distances[order],model.model_.costs_[order]))]
        np.testing.assert_array_equal(prediction,[model.model_.labels_[best]])
        np.testing.assert_array_equal(model.offset_,[2])
        self.assertEqual(before,json.dumps(model.prototype_selection_,sort_keys=True))
        with self.assertRaises(ValueError):OPFClassifier().fit([[np.nan],[1]],['a','b'])

    def test_stratification_is_disjoint_reproducible_and_complete(self):
        labels=np.repeat(['a','b','c'],50)
        train,test=stratified_holdout(labels,seed=4)
        self.assertEqual(len(train),105);self.assertEqual(len(test),45)
        self.assertFalse(set(train)&set(test));self.assertEqual(set(train)|set(test),set(range(150)))
        for c in np.unique(labels):self.assertEqual(np.sum(labels[test]==c),15)
        np.testing.assert_array_equal(train,stratified_holdout(labels,seed=4)[0])
        with self.assertRaises(ValueError):stratified_holdout(['a','b'])

    def test_metrics_known_confusion_and_opf_formula(self):
        result=classification_metrics([0,0,1,1,2,2],[0,1,1,1,2,2])
        self.assertEqual(result['confusion_matrix'],[[1,1,0],[0,2,0],[0,0,2]])
        self.assertAlmostEqual(result['accuracy'],5/6)
        self.assertAlmostEqual(result['balanced_accuracy'],5/6)
        self.assertAlmostEqual(result['f1_macro'],(2/3+.8+1)/3)
        self.assertAlmostEqual(result['opf_accuracy'],.875)
        with self.assertRaises(ValueError):classification_metrics([0],[3],labels=[0,1])

    def test_generic_csv_cli(self):
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'data.csv'
            file.write_text('a,b,label\n-3,-3,A\n-3,-2,A\n-2,-3,A\n-2,-2,A\n2,2,B\n2,3,B\n3,2,B\n3,3,B\n')
            out=Path(d)/'evaluation'
            result=subprocess.run([sys.executable,'-m','experiments.evaluate_classifier','--dataset','csv','--csv',str(file),'--skip-header','1','--decimals','0','--seeds','0','--test-size','.25','--output',str(out)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            meta=json.loads((out/'metadata.json').read_text())
            metrics=json.loads((out/'split0/metrics.json').read_text())
            self.assertTrue(meta['reference_predictions_identical'])
            self.assertEqual(metrics['train_size'],6);self.assertEqual(metrics['test_size'],2)
            ids=json.loads((out/'split0/split_indices.json').read_text())
            self.assertFalse(set(ids['train'])&set(ids['test']))


if __name__=='__main__':unittest.main()
