"""Complete supervised OPF/QOPF evaluation with training-only MST prototypes.

Run: python -m experiments.evaluate_classifier --dataset iris --output results/iris_classification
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

from qopf.classification import OPFClassifier, classification_metrics, stratified_holdout
from qopf.grover import SearchConfig
from qopf.native_distance import native_distance_backend

ROOT=Path(__file__).resolve().parents[1]


def load_dataset(args):
    if args.dataset=='iris':
        path=args.iris_path
        rows=[r for r in csv.reader(path.open()) if r]
        return np.array([r[:4] for r in rows],float),np.array([r[4] for r in rows]),{'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':'https://archive.ics.uci.edu/dataset/53/iris'}
    if args.dataset=='csv':
        if args.csv is None:raise ValueError('Use --csv for a CSV dataset')
        with args.csv.open(newline='',encoding='utf-8-sig') as stream:rows=list(csv.reader(stream,delimiter=args.delimiter))[args.skip_header:]
        rows=[r for r in rows if r]
        if not rows or len(rows[0])<2 or any(len(r)!=len(rows[0]) for r in rows):raise ValueError('CSV rows need equal widths, numeric features, and one label')
        if not -len(rows[0])<=args.label_column<len(rows[0]):raise ValueError('Invalid label column')
        label=args.label_column%len(rows[0])
        if any(not r[label].strip() for r in rows):raise ValueError('Empty label in CSV')
        return np.array([[v for j,v in enumerate(r) if j!=label] for r in rows],float),np.array([r[label].strip() for r in rows]),{'file':str(args.csv),'sha256':hashlib.sha256(args.csv.read_bytes()).hexdigest()}
    if args.dataset=='toy':
        return np.array([[0,0],[0,1],[1,0],[1,1],[2,2],[2,3],[3,2],[3,3]],float),np.array([0]*4+[1]*4),{'description':'two synthetic 2D classes'}
    if args.samples<6 or args.dimensions<1:raise ValueError('Synthetic data need >=6 samples and >=1 dimension')
    rng=np.random.default_rng(args.data_seed);y=np.arange(args.samples)%3
    centers=np.zeros((3,args.dimensions));centers[:,0]=[-4,0,4]
    if args.dimensions>1:centers[:,1]=[-2,4,-2]
    return centers[y]+.7*rng.normal(size=(args.samples,args.dimensions)),y,{'data_seed':args.data_seed,'description':'three Gaussian classes'}


def assert_same_conquest(quantum,classical,X_test):
    a,b=quantum.model_,classical.model_
    for field in ('prototypes_','costs_','predecessors_','labels_','update_counts_','processing_order_'):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field),err_msg=field)
    assert [(r['source'],r['updated']) for r in a.trace_]==[(r['source'],r['updated']) for r in b.trace_]
    np.testing.assert_array_equal(quantum.predict(X_test),classical.predict(X_test))


def write_csv(path,header,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['iris','csv','toy','blobs'],default='iris')
    parser.add_argument('--iris-path',type=Path,default=ROOT/'results/iris_qram_resources_v1/bezdekIris.data')
    parser.add_argument('--csv',type=Path)
    parser.add_argument('--label-column',type=int,default=-1)
    parser.add_argument('--skip-header',type=int,default=0)
    parser.add_argument('--delimiter',default=',')
    parser.add_argument('--decimals',type=int,default=1)
    parser.add_argument('--test-size',type=float,default=.3)
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(10)))
    parser.add_argument('--search-seed',type=int,default=0)
    parser.add_argument('--failure-probability',type=float,default=1e-3)
    parser.add_argument('--conquest',choices=['sparse_qram','classical'],default='sparse_qram')
    parser.add_argument('--native-distance',action='store_true',help='Compile the same X/MCX distance gates for faster CPU simulation (g++ required)')
    parser.add_argument('--samples',type=int,default=60)
    parser.add_argument('--dimensions',type=int,default=2)
    parser.add_argument('--data-seed',type=int,default=0)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):parser.error('Split seeds must be unique')
    if args.output.exists() and any(args.output.iterdir()):parser.error('Choose a new, empty output directory')
    X,y,source=load_dataset(args)
    if not np.isfinite(X).all():parser.error('Features must be finite; missing values are not imputed')
    args.output.mkdir(parents=True,exist_ok=True)
    runs=[]
    config=SearchConfig(seed=args.search_seed,failure_probability=args.failure_probability)
    for seed in args.seeds:
        train,test=stratified_holdout(y,test_size=args.test_size,seed=seed)
        out=args.output/f'split{seed}';out.mkdir()
        with native_distance_backend(args.output/'native_build') if args.native_distance else nullcontext():
            model=OPFClassifier(conquest=args.conquest,decimals=args.decimals,search=config).fit(X[train],y[train])
        started=time.perf_counter();prediction=model.predict(X[test]);predict_seconds=time.perf_counter()-started
        reference=OPFClassifier(conquest='classical',decimals=args.decimals).fit(X[train],y[train])
        assert_same_conquest(model,reference,X[test])
        truth=y[test]
        metrics=classification_metrics(truth,prediction,labels=model.classes_)
        train_metrics=classification_metrics(y[train],model.predict(X[train]),labels=model.classes_)
        reference_metrics=classification_metrics(truth,reference.predict(X[test]),labels=model.classes_)
        assert metrics==reference_metrics
        model.save(out/'model.npz')
        restored=OPFClassifier.load(out/'model.npz')
        np.testing.assert_array_equal(restored.predict(X[test]),prediction)
        engine=model.model_
        run={'split_seed':seed,'search_seed':args.search_seed,'train_size':len(train),'test_size':len(test),
             'prototype_count':len(model.prototypes_),'test':metrics,'train':train_metrics,
             'classical_test':reference_metrics,'classical_reference_equal':True,
             'fit_total_seconds':model.statistics_['fit_total_seconds'],'predict_seconds':predict_seconds,
             'classical_fit_seconds':reference.statistics_['fit_total_seconds'],
             'logical_qubits':engine.statistics_.get('logical_qubits',0),
             'phase_oracle_calls':engine.statistics_.get('phase_oracle_calls',0),
             'qram_read_calls':engine.statistics_.get('qram_read_calls',0),
             'mst_seconds':model.prototype_selection_['seconds'],
             'conquest_seconds':engine.statistics_.get('training_simulation_seconds',engine.statistics_.get('training_seconds'))}
        (out/'metrics.json').write_text(json.dumps(run,indent=2)+'\n')
        (out/'statistics.json').write_text(json.dumps(model.statistics_,indent=2)+'\n')
        (out/'split_indices.json').write_text(json.dumps({'train':train.tolist(),'test':test.tolist()},indent=2)+'\n')
        (out/'trace.json').write_text(json.dumps(engine.trace_,indent=2)+'\n')
        write_csv(out/'predictions.csv',['dataset_index','true_label','predicted_label','classical_label'],zip(test,truth,prediction,reference.predict(X[test])))
        write_csv(out/'confusion_matrix.csv',['true/predicted',*metrics['labels']],[[label,*row] for label,row in zip(metrics['labels'],metrics['confusion_matrix'])])
        write_csv(out/'prototypes.csv',['training_index','dataset_index','label'],[(int(i),int(train[i]),y[train[i]]) for i in model.prototypes_])
        write_csv(out/'mst.csv',['source_train','target_train','source_dataset','target_dataset','weight_squared','different_labels'],
                  [(s,t,int(train[s]),int(train[t]),weight,bool(y[train[s]]!=y[train[t]])) for s,t,weight in model.prototype_selection_['mst_edges']])
        write_csv(out/'training.csv',['training_index','dataset_index','true_label','assigned_label','cost_squared','predecessor','updates','prototype'],
                  [(i,int(train[i]),y[train[i]],engine.labels_[i],engine.costs_[i],engine.predecessors_[i],engine.update_counts_[i],i in set(model.prototypes_)) for i in range(len(train))])
        runs.append(run)
        print(json.dumps({'split_seed':seed,'train':len(train),'test':len(test),'prototypes':len(model.prototypes_),
                          'accuracy':metrics['accuracy'],'balanced_accuracy':metrics['balanced_accuracy'],
                          'f1_macro':metrics['f1_macro'],'logical_qubits':run['logical_qubits'],
                          'fit_seconds':run['fit_total_seconds'],'classical_equal':True}),flush=True)
    aggregate={}
    for metric in ['accuracy','balanced_accuracy','f1_macro','f1_weighted','precision_macro','recall_macro','opf_accuracy']:
        values=[r['test'][metric] for r in runs]
        aggregate[metric]={'mean':float(np.mean(values)),'std':float(np.std(values,ddof=1)) if len(values)>1 else 0.}
    aggregate['prototype_count']={'mean':float(np.mean([r['prototype_count'] for r in runs]))}
    (args.output/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    (args.output/'runs.json').write_text(json.dumps(runs,indent=2)+'\n')
    sources=['qopf/prototypes.py','qopf/classification.py','qopf/sparse_qram.py','qopf/grover.py','experiments/evaluate_classifier.py']
    metadata={'dataset':args.dataset,'input':source,'conquest':args.conquest,
              'split_seeds':args.seeds,'search_seed':args.search_seed,'test_size':args.test_size,'decimals':args.decimals,
              'split':'stratified holdout, rounded per class; both partitions shuffled',
              'prototype_selection':'only training data and training labels; endpoints of cross-label MST edges',
              'encoding':'fixed decimal rounding; translation learned only from training; no clipping at prediction',
              'python':platform.python_version(),'numpy':np.__version__,'reference_predictions_identical':True,
              'hardware_qram':False,'gpu_used':False,'native_distance':args.native_distance,
              'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}}
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    fields=['split_seed','train_size','test_size','prototype_count','accuracy','balanced_accuracy','f1_macro','opf_accuracy','fit_total_seconds','classical_fit_seconds','logical_qubits','phase_oracle_calls']
    write_csv(args.output/'runs.csv',fields,[[r['test'][f] if f in r['test'] else r[f] for f in fields] for r in runs])
    report=['# Classificação OPF/QOPF completa','',f'Dataset: {args.dataset}; conquista: {args.conquest}.','',
            'Cada repetição separa treino e teste de forma estratificada. A MST, os protótipos e a translação das características '
            'usam somente o treino. A resolução decimal é fixada pelo parâmetro decimals. O teste não participa da seleção nem do ajuste.','',
            '| Split | Treino | Teste | Protótipos | Acurácia | Balanced accuracy | F1 macro | Treino |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:report.append(f"| {r['split_seed']} | {r['train_size']} | {r['test_size']} | {r['prototype_count']} | {r['test']['accuracy']:.4f} | {r['test']['balanced_accuracy']:.4f} | {r['test']['f1_macro']:.4f} | {r['fit_total_seconds']:.3f} s |")
    report+=['','## Agregação','']
    for metric,value in aggregate.items():
        if 'std' in value:report.append(f"- {metric}: {value['mean']:.4f} ± {value['std']:.4f} (média e desvio-padrão amostral entre splits).")
    report+=['','As previsões, protótipos, custos, predecessores, rótulos e a trajetória de conquista coincidiram com a referência clássica '
             'em todas as repetições. Os splits se sobrepõem: os desvios não são intervalos de confiança. Não houve seleção do melhor split.','',
             'Acurácia é a fração de acertos; balanced accuracy é a média dos recalls por classe; F1 macro é a média dos F1 por classe. '
             'A métrica opf_accuracy segue a Eq. 6 de Papa et al. (2009): 1 - média(FPR + FNR)/2; ela não é a balanced accuracy convencional. '
             'Os arquivos metrics.json incluem resultados por classe, matriz de confusão e kappa. Divisões sem suporte usam zero.','',
             'Cada pasta split contém modelo salvo, predições de teste, índices da separação, MST, protótipos, floresta de treino e métricas. '
             'A predição é clássica minimax; a seleção por MST é clássica; somente a conquista usa a busca simulada quando conquest=sparse_qram. '
             'Tempos são da implementação clássica de referência e da simulação em CPU, não evidência de aceleração quântica.','',
             'Referência: [Papa, Falcão e Suzuki, 2009](https://doi.org/10.1002/ima.20188).']
    (args.output/'report.md').write_text('\n'.join(report)+'\n')


if __name__=='__main__':main()
