"""Compiled OPF adapter; the reference Python source is kept unchanged."""
from pathlib import Path
import subprocess
import tempfile

import numpy as np

try:
    from .opf_profile import Profile
except ImportError:
    from opf_profile import Profile


STEP_FIELDS = ("step", "source", "source_cost_squared", "positions_examined",
               "eligible_candidates", "distance_evaluations", "improvements",
               "first_discoveries", "decrease_keys", "queue_pushes",
               "stale_pops_before_step", "heap_size_after_step", "distance_seconds", "query_proxy")


def build_native():
    source = Path(__file__).with_name("opf_native.cpp")
    binary = source.parent.parent / "build" / "opf_native"
    binary.parent.mkdir(exist_ok=True)
    if not binary.exists() or source.stat().st_mtime > binary.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-ffp-contract=off", str(source), "-o", str(binary)], check=True)
    return binary


def profile_native(points, true_labels, prototypes, binary=None):
    points = np.asarray(points, dtype="<f8", order="C")
    labels = np.asarray(true_labels, dtype="<i8")
    prototypes = np.asarray(prototypes, dtype="<i8")
    if points.ndim!=2 or len(points)==0 or points.shape[1]!=2 or not np.isfinite(points).all():
        raise ValueError("Native backend is validated for nonempty finite 2D datasets")
    n, dim = points.shape
    if labels.shape!=(n,) or prototypes.ndim!=1 or not len(prototypes):
        raise ValueError("Invalid labels or prototypes")
    if len(set(prototypes))!=len(prototypes) or np.any(prototypes<0) or np.any(prototypes>=n):
        raise ValueError("Invalid prototype indices")
    payload = (np.array([n,dim,len(prototypes)], dtype="<u8").tobytes()
               +points.tobytes()+labels.tobytes()+prototypes.tobytes())
    with tempfile.TemporaryFile() as output:
        subprocess.run([str(binary or build_native())], input=payload, stdout=output, check=True)
        output.seek(0)
        sources, stale, pushes = np.fromfile(output, dtype="<u8", count=3).astype(int)
        seconds = float(np.fromfile(output, dtype="<f8", count=1)[0])
        costs = np.fromfile(output,dtype="<f8",count=n)
        pred = np.fromfile(output,dtype="<i8",count=n)
        assigned = np.fromfile(output,dtype="<i8",count=n)
        counts = np.fromfile(output,dtype="<i8",count=n)
        records = np.fromfile(output,dtype="<f8").reshape(sources,len(STEP_FIELDS))
    steps=[]
    for values in records:
        steps.append({field: (float(value) if field in
                      ("source_cost_squared","distance_seconds","query_proxy") else int(value))
                      for field,value in zip(STEP_FIELDS,values)})
    u=int(counts.sum())
    proxy=sum(r["query_proxy"] for r in steps)
    evaluated=sum(r["distance_evaluations"] for r in steps)
    summary=dict(
        n=n, dimension=dim, prototype_count=len(prototypes), sources_processed=int(sources),
        positions_examined=n*int(sources), distance_evaluations=evaluated,
        total_improvements=u, improvements_per_node=u/n,
        max_updates_per_node=int(counts.max()), nodes_updated_more_than_once=int((counts>1).sum()),
        zero_improvement_steps=sum(r["improvements"]==0 for r in steps),
        mean_improvements_per_source=u/int(sources),
        median_improvements_per_source=float(np.median(records[:,6])),
        max_improvements_per_source=int(records[:,6].max()),
        decrease_keys=sum(r["decrease_keys"] for r in steps), queue_pushes=int(pushes),
        stale_heap_pops=int(stale), query_proxy=proxy,
        scan_to_query_proxy_ratio=n*int(sources)/proxy,
        distance_to_query_proxy_ratio=evaluated/proxy,
        distance_seconds=sum(r["distance_seconds"] for r in steps), total_profile_seconds=seconds,
    )
    return Profile(costs,pred,assigned,counts,steps,summary)
