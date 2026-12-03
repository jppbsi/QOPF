"""Verify saved large-grid CSVs, counts, provenance and final-forest invariants."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from opf_profile import make_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    root=args.directory
    metadata=json.loads((root/"metadata.json").read_text())
    assert metadata["complete"],"Grid is still incomplete"
    for name,digest in metadata["source_sha256"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest,name
    runs=list(csv.DictReader((root/"runs.csv").open()))
    expected={(family,n,seed) for family in metadata["families"]
              for n in metadata["sizes"] for seed in metadata["seeds"]}
    assert len(runs)==len(expected)
    checked=[]
    for summary in runs:
        n,seed=int(summary["n"]),int(summary["seed"])
        family=summary["family"]
        key=(family,n,seed)
        assert key in expected
        expected.remove(key)
        directory=root/"runs"/f"{family}_n{n}_seed{seed}"
        checkpoint=json.loads((directory/"complete.json").read_text())
        for name,digest in checkpoint["csv_sha256"].items():
            assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==digest
        points,truth,prototypes=make_dataset(n,family,seed,metadata["prototypes_per_class"])
        assert hashlib.sha256(points.tobytes()+truth.tobytes()+prototypes.tobytes()).hexdigest()==checkpoint["dataset_sha256"]
        costs=np.empty(n)
        pred=np.empty(n,dtype=np.int64)
        labels=np.empty(n,dtype=np.int64)
        updates=np.empty(n,dtype=np.int64)
        node_count=0
        for i,row in enumerate(csv.DictReader((directory/"nodes.csv").open())):
            assert i==int(row["node"]) and row["family"]==family and int(row["seed"])==seed
            assert float(row["x"])==points[i,0] and float(row["y"])==points[i,1]
            assert int(row["true_label"])==truth[i]
            costs[i]=float(row["final_cost_squared"])
            pred[i]=int(row["predecessor"])
            labels[i]=int(row["assigned_label"])
            updates[i]=int(row["updates"])
            node_count+=1
        assert node_count==n and np.isfinite(costs).all()
        assert np.all(updates>=0) and np.all((pred>=-1)&(pred<n))
        np.testing.assert_array_equal(np.flatnonzero(pred==-1),np.sort(prototypes))
        np.testing.assert_array_equal(costs[prototypes],0.)
        np.testing.assert_array_equal(labels[prototypes],truth[prototypes])
        rank=np.full(n,-1,dtype=np.int64)
        total_updates=0
        distances=0
        proxy_terms=[]
        previous=-math.inf
        step_count=0
        for i,row in enumerate(csv.DictReader((directory/"steps.csv").open())):
            assert i==int(row["step"]) and int(row["positions_examined"])==n
            source=int(row["source"])
            assert rank[source]==-1
            rank[source]=i
            current=float(row["source_cost_squared"])
            assert current==costs[source] and current>=previous
            previous=current
            k=int(row["improvements"])
            eligible=int(row["eligible_candidates"])
            assert 0<=k<=eligible<=n-i-1
            assert int(row["distance_evaluations"])==eligible
            assert int(row["queue_pushes"])==k
            assert k==int(row["first_discoveries"])+int(row["decrease_keys"])
            value=math.sqrt(n*(k+1))
            assert float(row["query_proxy"])==value
            proxy_terms.append(value)
            distances+=eligible
            total_updates+=k
            step_count+=1
        # Avoid accumulated rounding error from 100000 sequential additions.
        # Python 3.12's sum in the profiler also uses improved float summation.
        proxy=math.fsum(proxy_terms)
        assert step_count==n and np.all(rank>=0)
        assert total_updates==int(updates.sum())==int(summary["total_improvements"])
        assert distances==int(summary["distance_evaluations"])
        assert int(summary["positions_examined"])==n*n
        assert math.isclose(proxy,float(summary["query_proxy"]),rel_tol=1e-14)
        assert math.isclose(n*n/proxy,float(summary["scan_to_query_proxy_ratio"]),rel_tol=1e-14)
        children=np.flatnonzero(pred>=0)
        parents=pred[children]
        assert np.all(rank[parents]<rank[children]),"Final forest contains a cycle/order violation"
        np.testing.assert_array_equal(labels[children],labels[parents])
        delta=points[children]-points[parents]
        edge_cost=np.einsum("ij,ij->i",delta,delta)
        np.testing.assert_array_equal(costs[children],np.maximum(costs[parents],edge_cost))
        checked.append(dict(family=family,n=n,seed=seed,rows_checked=2*n,passed=True))
        print(f"Validated CSVs, counters and forest: {family}, seed={seed}",flush=True)
    assert not expected
    report=dict(passed=True,checked=checked,runs=len(checked),
                rows_checked=sum(r["rows_checked"] for r in checked),
                checks="source and CSV hashes; dataset regeneration; per-source counts and proxy; "
                       "source ordering; root costs, labels, parent ordering and minimax edge consistency")
    (root/"validation_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"PASS: {len(checked)} runs, {report['rows_checked']} detailed rows")


if __name__=="__main__": main()
