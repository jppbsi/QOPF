"""Reproduce FIFO trajectories under deliberately shuffled classical enumeration."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from opf_profile import FAMILIES,make_dataset,profile_opf
from ordered_conquest import run_ordered_conquest,shuffled_classical_scan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n",type=int,default=128)
    parser.add_argument("--output",type=Path,default=Path("results/ordered_protocol"))
    args=parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()): parser.error("Use a new output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for family in FAMILIES:
        for seed in range(10):
            data=make_dataset(args.n,family,seed)
            reference=profile_opf(*data)
            for discovery_seed in range(3):
                actual=run_ordered_conquest(*data,shuffled_classical_scan(discovery_seed))
                for field in ("costs","predecessors","labels","update_counts"):
                    np.testing.assert_array_equal(getattr(reference,field),getattr(actual,field))
                for field in ("source","improvements","query_proxy"):
                    assert [s[field] for s in reference.steps]==[s[field] for s in actual.steps]
                rows.append(dict(family=family,n=args.n,dataset_seed=seed,
                                 discovery_seed=discovery_seed,trajectory_equal=True,
                                 **actual.summary))
    with (args.output/"checks.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    evidence=dict(passed=True,runs=len(rows),n=args.n,dataset_seeds=list(range(10)),
                  discovery_seeds=list(range(3)),families=list(FAMILIES),
                  enumerator="classical full scan with randomized discovery order; not Grover",
                  source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("opf_profile.py","ordered_conquest.py","check_ordered_conquest.py")},
                  fields_checked=["costs","predecessors","labels","update_counts","source order","k_s","query_proxy"])
    (args.output/"validation.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(f"PASS: {len(rows)} shuffled-discovery runs match reference trajectories exactly.")


if __name__=="__main__": main()
