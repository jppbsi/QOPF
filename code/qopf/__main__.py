"""Run: python -m qopf demo, fit or predict."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import QOPFClassifier,SearchConfig


def bundle(model,truth,directory,extra=None):
    directory=Path(directory)
    if directory.exists() and any(directory.iterdir()): raise FileExistsError(directory)
    directory.mkdir(parents=True,exist_ok=True)
    model.save(directory/"model.npz")
    statistics={**model.statistics_,**(extra or {})}
    (directory/"statistics.json").write_text(json.dumps(statistics,indent=2),encoding="utf-8")
    (directory/"trace.json").write_text(json.dumps(model.trace_,indent=2),encoding="utf-8")
    roots=set(model.prototypes_)
    with (directory/"training.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.writer(handle)
        writer.writerow(["node","true_label","assigned_label","cost_squared","predecessor","updates","prototype",
                         *[f"x{j}" for j in range(model.X_.shape[1])]])
        for i in range(len(model.X_)):
            writer.writerow([i,truth[i],model.labels_[i],model.costs_[i],model.predecessors_[i],
                             model.update_counts_[i],i in roots,*model.X_[i]])
    return directory.resolve()


def configuration(args):
    return SearchConfig(seed=args.seed,failure_probability=args.failure_probability,
                        max_index_qubits=args.max_index_qubits)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    demo=commands.add_parser("demo",help="Train, compare against classical conquest, and predict synthetic test points")
    demo.add_argument("--n",type=int,default=32)
    demo.add_argument("--output",type=Path,default=Path("results/qopf_demo"))
    train=commands.add_parser("fit",help="Train on numeric CSV; supplied prototype indices are zero-based")
    train.add_argument("--csv",type=Path,required=True)
    train.add_argument("--prototypes",type=int,nargs="+",required=True)
    train.add_argument("--label-column",type=int,default=-1)
    train.add_argument("--skip-header",type=int,default=0)
    train.add_argument("--mode",choices=("quantum","classical"),default="quantum")
    train.add_argument("--output",type=Path,required=True)
    for command in (demo,train):
        command.add_argument("--seed",type=int,default=0)
        command.add_argument("--failure-probability",type=float,default=1e-3)
        command.add_argument("--max-index-qubits",type=int,default=12)
    predict=commands.add_parser("predict",help="Classical minimax prediction from a saved model")
    predict.add_argument("--model",type=Path,required=True)
    predict.add_argument("--csv",type=Path,required=True,help="Numeric feature columns, without a label column")
    predict.add_argument("--skip-header",type=int,default=0)
    predict.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.command=="demo":
            if args.n<3: raise ValueError("The three-class demo needs at least 3 training nodes")
            if args.output.exists() and any(args.output.iterdir()): raise FileExistsError(args.output)
            rng=np.random.default_rng(args.seed)
            centers=np.array([[-4.,0.],[4.,0.],[0.,6.]])
            y=np.arange(args.n)%3
            X=centers[y]+.6*rng.normal(size=(args.n,2))
            roots=[int(rng.choice(np.flatnonzero(y==c))) for c in range(3)]
            test_y=np.arange(max(12,args.n//2))%3
            test_X=centers[test_y]+.6*rng.normal(size=(len(test_y),2))
            model=QOPFClassifier(search=configuration(args)).fit(X,y,prototypes=roots)
            classical=QOPFClassifier(mode="classical").fit(X,y,prototypes=roots)
            equal=all(np.array_equal(getattr(model,field),getattr(classical,field))
                      for field in ("costs_","predecessors_","labels_","update_counts_","processing_order_"))
            equal=equal and [r["improvements"] for r in model.trace_]==[r["improvements"] for r in classical.trace_]
            equal=equal and np.array_equal(model.predict(test_X),classical.predict(test_X))
            destination=bundle(model,y,args.output,dict(classical_trajectory_equal=equal,
                                                       test_accuracy=model.score(test_X,test_y)))
            print(f"Saved QOPF to {destination}")
            print(f"Classical trajectory and predictions equal: {equal}")
            print(f"Phase-oracle calls: {model.statistics_['phase_oracle_calls']}; "
                  f"candidate checks: {model.statistics_['candidate_predicate_checks']}")
            if not equal: raise RuntimeError("This probabilistic run differs from the classical reference; inspect its artifacts")
        elif args.command=="fit":
            if args.output.exists() and any(args.output.iterdir()): raise FileExistsError(args.output)
            data=np.loadtxt(args.csv,delimiter=",",skiprows=args.skip_header,ndmin=2)
            column=args.label_column%data.shape[1]
            if not -data.shape[1]<=args.label_column<data.shape[1]: raise ValueError("Invalid label column")
            X=np.delete(data,column,axis=1)
            y=data[:,column]
            model=QOPFClassifier(mode=args.mode,search=configuration(args)).fit(X,y,prototypes=args.prototypes)
            print(f"Saved QOPF to {bundle(model,y,args.output)}")
        else:
            if args.output.exists(): raise FileExistsError(args.output)
            X=np.loadtxt(args.csv,delimiter=",",skiprows=args.skip_header,ndmin=2)
            labels=QOPFClassifier.load(args.model).predict(X)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            np.savetxt(args.output,labels,fmt="%s",delimiter=",")
            print(f"Saved {len(labels)} predictions to {args.output.resolve()}")
    except (ValueError,FileExistsError,RuntimeError) as exc:
        parser.exit(2,f"qopf: {exc}\n")


if __name__=="__main__": main()
