"""Checkpointed, memory-bounded OPF profiling using the validated native backend."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np

from native_profile import build_native, profile_native
from opf_profile import FAMILIES, make_dataset
from run_profile import aggregate, write_rows


def atomic_json(path, value):
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2),encoding="utf-8")
    temporary.replace(path)


def execute_case(out,n,family,seed,prototype_count,binary):
    directory=out/"runs"/f"{family}_n{n}_seed{seed}"
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/"complete.json"
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        for name,expected in saved["csv_sha256"].items():
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Checkpoint CSV changed: {directory/name}")
        return saved
    print(f"START {family} N={n} seed={seed}",flush=True)
    started=time.perf_counter()
    points,truth,prototypes=make_dataset(n,family,seed,prototype_count)
    result=profile_native(points,truth,prototypes,binary)
    assert result.summary["sources_processed"]==n
    assert result.summary["positions_examined"]==n*n
    assert int(result.update_counts.sum())==sum(s["improvements"] for s in result.steps)
    assert np.isfinite(result.costs).all()
    assert result.summary["stale_heap_pops"]==result.summary["decrease_keys"]
    key=dict(family=family,n=n,seed=seed)
    summary={**key,**result.summary}
    write_rows(directory/"steps.csv",[{**key,**r} for r in result.steps])
    fields=[*key,"node","x","y","prototype","true_label","assigned_label",
            "predecessor","final_cost_squared","updates"]
    prototype_set=set(prototypes)
    with (directory/"nodes.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for t in range(n):
            writer.writerow(dict(**key,node=t,x=points[t,0],y=points[t,1],prototype=t in prototype_set,
                                 true_label=truth[t],assigned_label=result.labels[t],
                                 predecessor=result.predecessors[t],final_cost_squared=result.costs[t],
                                 updates=result.update_counts[t]))
    improvements=np.array([r["improvements"] for r in result.steps])
    data=dict(summary=summary,
              source_progress_means=[float(a.mean()) for a in np.array_split(improvements,min(n,64))],
              node_update_histogram=np.bincount(result.update_counts).tolist(),
              max_recorded_heap_size=max(r["heap_size_after_step"] for r in result.steps),
              dataset_sha256=hashlib.sha256(points.tobytes()+truth.tobytes()+prototypes.tobytes()).hexdigest(),
              csv_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                          for name in ("steps.csv","nodes.csv")},
              wall_seconds=time.perf_counter()-started)
    atomic_json(checkpoint,data)
    print(f"DONE {family} seed={seed}: mean k={summary['improvements_per_node']:.2f}, "
          f"R={summary['scan_to_query_proxy_ratio']:.2f}, wall={data['wall_seconds']:.1f}s",flush=True)
    return data


def compact_plots(out,completed):
    os.environ.setdefault("MPLCONFIGDIR",str(out.resolve()/".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    families=sorted({r["summary"]["family"] for r in completed})
    names={"separated":"Classes separadas","overlapping":"Classes sobrepostas","elongated":"Classes alongadas"}
    fig,axs=plt.subplots(2,len(families),figsize=(5*len(families),8),squeeze=False)
    for i,family in enumerate(families):
        values=[r for r in completed if r["summary"]["family"]==family]
        traces=np.array([r["source_progress_means"] for r in values])
        x=(np.arange(traces.shape[1])+.5)/traces.shape[1]
        ax=axs[0,i]
        ax.plot(x,traces.mean(axis=0)+1,color="#278554")
        ax.fill_between(x,np.percentile(traces,25,axis=0)+1,
                        np.percentile(traces,75,axis=0)+1,color="#278554",alpha=.15)
        ax.set_yscale("log")
        ax.set_xlabel("Fração dos conquistadores processados")
        ax.set_ylabel("Média de melhorias por conquistador + 1")
        ax.set_title(names[family])
        length=max(len(r["node_update_histogram"]) for r in values)
        counts=np.zeros(length,dtype=np.int64)
        for r in values:
            histogram=r["node_update_histogram"]
            counts[:len(histogram)]+=histogram
        ax=axs[1,i]
        ax.plot(np.arange(length),counts/counts.sum(),color="#854c9c")
        ax.set_xlabel("Número de melhorias recebidas por um nó")
        ax.set_ylabel("Fração dos nós; sementes agrupadas")
        ax.set_yscale("log")
        for ax in axs[:,i]: ax.grid(alpha=.2)
    n=completed[0]["summary"]["n"]
    fig.suptitle(f"N={n:,} — trajetória (média e IQR entre sementes) e distribuição de melhorias")
    fig.tight_layout()
    fig.savefig(out/"update_behavior.png",dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n",type=int,default=100000)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(10)))
    parser.add_argument("--families",nargs="+",choices=FAMILIES,default=list(FAMILIES))
    parser.add_argument("--prototypes-per-class",type=int,default=1)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--output",type=Path,default=Path("results/scale_100000"))
    args=parser.parse_args()
    if args.n<3*args.prototypes_per_class or args.prototypes_per_class<1 or min(args.seeds)<0 or args.workers<1:
        parser.error("Invalid grid")
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.families))!=len(args.families):
        parser.error("Repeated grid values")
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    binary=build_native()
    files=("opf_profile.py","run_profile.py","native_profile.py","opf_native.cpp","run_large_profile.py")
    signature=dict(sizes=[args.n],seeds=args.seeds,families=args.families,
                   prototypes_per_class=args.prototypes_per_class,
                   source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in files})
    metadata_path=out/"metadata.json"
    validation_path=Path("results/validation_native.json")
    validation=json.loads(validation_path.read_text())
    if not validation["passed"] or any(validation["source_sha256"][name]!=signature["source_sha256"][name]
                                       for name in validation["source_sha256"]):
        parser.error("Run validate_native.py for the current backend before large experiments")
    if metadata_path.exists():
        previous=json.loads(metadata_path.read_text())
        if any(previous.get(k)!=v for k,v in signature.items()):
            parser.error("Grid/source changed; use a new output directory")
        metadata=previous
    else:
        if any(out.iterdir()): parser.error("Existing output has no compatible metadata")
        metadata=dict(**signature,created_at=datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                      python=platform.python_version(),numpy=np.__version__,dimension=2,classes=3,
                      backend="native",compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                      compiler_flags="-O3 -std=c++17 -ffp-contract=off; no fast-math",
                      binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                      tie_policy="FIFO on queue insertion; ascending target indices within each source",
                      distance="squared Euclidean; evaluated on demand, eligible candidates only",
                      timing_note="Native timings include filter in distance_seconds and exclude Python CSV work. "
                                  "Workers may overlap; do not compare timings with NumPy runs.",
                      query_proxy="sum_s sqrt(N*(k_s+1)); constants and log factors omitted",
                      validation="Full-trajectory comparisons on 27 synthetic small instances plus 3 edge cases; "
                                 "additional comparisons against recorded N=10000 trajectories in validation_native.json",
                      validation_report=str(validation_path.resolve()),
                      validation_report_sha256=hashlib.sha256(validation_path.read_bytes()).hexdigest(),
                      complete=False)
    metadata["last_workers"]=args.workers
    atomic_json(metadata_path,metadata)
    started=time.perf_counter()
    cases=[(family,seed) for family in args.families for seed in args.seeds]
    completed=[]
    # Threads coordinate independent native subprocesses; never retain all raw traces.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute_case,out,args.n,family,seed,args.prototypes_per_class,binary)
                 for family,seed in cases]
        for future in as_completed(futures):
            completed.append(future.result())
            ordered=sorted(completed,key=lambda r:(r["summary"]["family"],r["summary"]["seed"]))
            write_rows(out/"runs.csv",[r["summary"] for r in ordered])
            write_rows(out/"aggregate.csv",aggregate([r["summary"] for r in ordered]))
            print(f"CHECKPOINT {len(completed)}/{len(cases)}",flush=True)
    compact_plots(out,completed)
    metadata.update(complete=True,completed_runs=len(completed),last_session_seconds=time.perf_counter()-started)
    atomic_json(metadata_path,metadata)
    groups=aggregate([r["summary"] for r in completed])
    lines=[f"# Conquista OPF em N={args.n}","",
           f"{len(completed)} execuções; sementes {args.seeds}; backend C++ validado contra Python.","",
           "| Família | Média de k_s | Média R=N²/B_Q | Média B_Q |",
           "|---|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['family']} | {g['improvements_per_node_mean']:.3f} | "
                     f"{g['scan_to_query_proxy_ratio_mean']:.3f} | {g['query_proxy_mean']:.1f} |")
    lines += ["","R compara contagens, não tempos; B_Q omite constantes e fatores logarítmicos.",
              "O universo quântico continua com N endereços e inclui a verificação do filtro.",
              "Os registros seguem a trajetória clássica FIFO; não há execução quântica.","",
              "`runs.csv` e `aggregate.csv` contêm resultados consolidados. Cada execução possui "
              "`runs/<família>_n<N>_seed<semente>/steps.csv`, `nodes.csv` e `complete.json`.",
              "Checkpoints concluídos são reutilizados ao repetir exatamente o comando. "
              "Uma execução interrompida antes do checkpoint é refeita.","",
              metadata["timing_note"],""]
    (out/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"ALL DONE: {out.resolve()}",flush=True)


if __name__=="__main__": main()
