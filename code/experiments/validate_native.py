"""Compare native trajectories with saved Python runs at N=10000, seed 0."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from native_profile import build_native, profile_native
from opf_profile import FAMILIES, make_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=Path("results/scale_10000"))
    parser.add_argument("--output",type=Path,default=Path("results/validation_native.json"))
    args=parser.parse_args()
    binary=build_native()
    checks=[]
    for family in FAMILIES:
        native=profile_native(*make_dataset(10000,family,0),binary=binary)
        expected_nodes=[row for row in csv.DictReader((args.reference/"nodes.csv").open())
                        if row["family"]==family and int(row["seed"])==0]
        assert len(expected_nodes)==10000
        for field,column,dtype in (("costs","final_cost_squared",float),
                                   ("predecessors","predecessor",int),
                                   ("labels","assigned_label",int),
                                   ("update_counts","updates",int)):
            np.testing.assert_array_equal(getattr(native,field),[dtype(r[column]) for r in expected_nodes])
        expected_steps=[row for row in csv.DictReader((args.reference/"steps.csv").open())
                        if row["family"]==family and int(row["seed"])==0]
        assert len(expected_steps)==len(native.steps)==10000
        for expected,actual in zip(expected_steps,native.steps):
            for field,value in actual.items():
                if field!="distance_seconds":
                    assert float(expected[field])==value,(family,field,expected[field],value)
        reference=next(r for r in csv.DictReader((args.reference/"runs.csv").open())
                       if r["family"]==family and int(r["seed"])==0)
        for field,value in native.summary.items():
            if "seconds" not in field:
                assert float(reference[field])==value,(family,field,reference[field],value)
        checks.append(dict(family=family,n=10000,seed=0,steps_compared=10000,passed=True))
        print(f"Exact trajectory and counters match: {family}, N=10000, seed=0",flush=True)
    output=dict(passed=True,checks=checks,reference=str(args.reference.resolve()),
                source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                               for name in ("opf_profile.py","opf_native.cpp","native_profile.py")},
                excluded_fields="timings only")
    args.output.write_text(json.dumps(output,indent=2),encoding="utf-8")


if __name__=="__main__": main()
