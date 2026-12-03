"""Evaluate real datasets with gate-computed distances and ideal QRAM.

Examples:
python -m experiments.evaluate_real_coordinate --dataset iris --native-distance --seeds 0 --output results/iris_coordinate_v1
python -m experiments.evaluate_real_coordinate --dataset wine --native-distance --seeds 0 --output results/wine_coordinate_v1

The optional native backend accelerates only classical execution of the same
X/MCX gate list. It does not replace distance arithmetic by a formula/table.
"""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from qopf import OPFClassifier,SearchConfig,stratified_holdout,classification_metrics
from qopf.grover import GroverEnumerator
from qopf.native_distance import native_distance_backend
from experiments.evaluate_classifier import assert_same_conquest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['iris','wine'],required=True)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0])
    parser.add_argument('--native-distance',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('Seeds must be unique')
    if args.output.exists():parser.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    if args.dataset=='iris':
        datafile=ROOT/'results/iris_qram_resources_v1/bezdekIris.data'
        rows=[r for r in csv.reader(datafile.open()) if r]
        X=np.array([r[:4] for r in rows],float);y=np.array([r[4] for r in rows])
    else:
        datafile=ROOT/'data/wine/wine.data';raw=np.loadtxt(datafile,delimiter=',')
        X=raw[:,1:];y=raw[:,0].astype(int)
    source_files=['qopf/classification.py','qopf/sparse_qram.py','qopf/feature_arithmetic.py',
                  'qopf/reversible.py','qopf/grover.py','qopf/native_distance.py','qopf/native_distance.cpp',
                  'experiments/evaluate_real_coordinate.py']
    metadata={'dataset':args.dataset,'seeds':args.seeds,'search_seed':0,'test_size':.3,'decimals':1,
              'failure_probability':1e-3,
              'preprocessing':'training-only mean/population-std standardization' if args.dataset=='wine' else 'none',
              'distance_simulation_backend':'native bit-sliced X/MCX interpreter' if args.native_distance else 'Python X/MCX interpreter',
              'native_backend_replaces_distance_formula':False,'hardware_qram':False,'gpu_used':False,
              'python':platform.python_version(),'numpy':np.__version__,
              'input_sha256':hashlib.sha256(datafile.read_bytes()).hexdigest(),
              'source_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in source_files}}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    runs=[]
    context=native_distance_backend(args.output/'native_build') if args.native_distance else nullcontext()
    with context:
        for seed in args.seeds:
            out=args.output/f'split{seed}';out.mkdir()
            tr,te=stratified_holdout(y,test_size=.3,seed=seed)
            mean=X[tr].mean(0) if args.dataset=='wine' else np.zeros(X.shape[1])
            scale=X[tr].std(0) if args.dataset=='wine' else np.ones(X.shape[1])
            scale=np.where(scale==0,1.,scale)
            xtr=(X[tr]-mean)/scale;xte=(X[te]-mean)/scale
            classical=OPFClassifier(conquest='classical',decimals=1).fit(xtr,y[tr])
            original=GroverEnumerator.enumerate_kernel
            completed=[0];started=time.perf_counter()
            def progress(enumerator,kernel,*,source):
                result=original(enumerator,kernel,source=source)
                completed[0]+=1
                row={'split_seed':seed,'sources_completed':completed[0],'sources_total':len(tr),
                     'elapsed_seconds':time.perf_counter()-started,'source':int(source),
                     'phase_oracle_calls_so_far':enumerator.counters.phase_oracle_calls}
                with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                if completed[0]==1 or completed[0]%10==0 or completed[0]==len(tr):print(json.dumps(row),flush=True)
                return result
            GroverEnumerator.enumerate_kernel=progress
            try:
                model=OPFClassifier(conquest='sparse_qram',decimals=1,
                                    search=SearchConfig(seed=0,failure_probability=1e-3)).fit(xtr,y[tr])
            finally:GroverEnumerator.enumerate_kernel=original
            assert model.model_.statistics_['weight_matrix_entries']==0
            assert_same_conquest(model,classical,xte)
            pred=model.predict(xte);metrics=classification_metrics(y[te],pred,labels=model.classes_)
            model.save(out/'model.npz')
            np.testing.assert_array_equal(OPFClassifier.load(out/'model.npz').predict(xte),pred)
            np.savez(out/'preprocessing.npz',mean=mean,scale=scale,train_indices=tr,test_indices=te)
            (out/'statistics.json').write_text(json.dumps(model.statistics_,indent=2))
            (out/'trace.json').write_text(json.dumps(model.model_.trace_,indent=2))
            with (out/'predictions.csv').open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['dataset_index','true_label','coordinate_label','classical_label'])
                w.writerows(zip(te,y[te],pred,classical.predict(xte)))
            stat=model.model_.statistics_;r=model.model_.layout_
            row={'split_seed':seed,'train_size':len(tr),'test_size':len(te),'test':metrics,
                 'classical_reference_equal':True,
                 'prototype_count':len(model.prototypes_),'logical_qubits':r.num_qubits,
                 'q':r.index_bits,'d':len(r.feature_offsets),'b':r.coordinate_bits,'p':r.value_bits,
                 'basis_storage':stat['basis_storage'],'stored_basis_slots':stat['stored_basis_slots'],
                 'phase_oracle_calls':stat['phase_oracle_calls'],'distance_gate_applications':stat['distance_gate_applications'],
                 'weight_matrix_bytes':stat['weight_matrix_bytes'],
                 'fit_total_seconds':model.statistics_['fit_total_seconds'],
                 'classical_fit_seconds':classical.statistics_['fit_total_seconds']}
            (out/'metrics.json').write_text(json.dumps(row,indent=2));runs.append(row)
            (args.output/'runs.json').write_text(json.dumps(runs,indent=2))
            aggregate={name:{'mean':float(np.mean([r['test'][name] for r in runs])),
                             'std':float(np.std([r['test'][name] for r in runs],ddof=1)) if len(runs)>1 else None}
                       for name in ['accuracy','balanced_accuracy','precision_macro','recall_macro','f1_macro','f1_weighted']}
            (args.output/'aggregate.json').write_text(json.dumps(aggregate,indent=2))
            print(json.dumps({'completed_split':seed,'dataset':args.dataset,'logical_qubits':r.num_qubits,
                              'fit_seconds':row['fit_total_seconds'],'accuracy':metrics['accuracy'],
                              'classical_equal':True}),flush=True)

if __name__=='__main__':main()
