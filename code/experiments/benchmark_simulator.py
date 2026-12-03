"""Compare CPU execution of the QOPF simulator and its classical Python mode.

This measures the same API on identical data. It does not compare with a
hardware quantum computer or an external optimized OPF library.
Run: python -m experiments.benchmark_simulator
"""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import numpy as np

from qopf import QOPFClassifier,SearchConfig
from .opf_profile import make_dataset


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",type=int,nargs="+",default=[32,64,128,256])
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--output",type=Path,default=Path("results/simulator_cpu_v1"))
    args=parser.parse_args()
    if min(args.sizes)<3 or min(args.seeds)<0: parser.error("Use N>=3 and nonnegative seeds")
    if args.output.exists() and any(args.output.iterdir()): parser.error("Use a new output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    records=[]
    config=SearchConfig(failure_probability=1e-3)
    # Warm imports, allocator and both paths on a separate tiny dataset.
    warm=make_dataset(8,"overlapping",987)
    for mode in ("classical","quantum"):
        QOPFClassifier(mode=mode,search=config).fit(warm[0],warm[1],prototypes=warm[2])
    for n in args.sizes:
        for seed in args.seeds:
            X,y,roots=make_dataset(n,"overlapping",seed)
            models={}
            durations={}
            # Alternate order to avoid consistently giving one mode first place.
            modes=("classical","quantum") if seed%2==0 else ("quantum","classical")
            for mode in modes:
                model=QOPFClassifier(mode=mode,search=SearchConfig(seed=seed,failure_probability=1e-3))
                started=time.perf_counter()
                model.fit(X,y,prototypes=roots)
                durations[mode]=time.perf_counter()-started
                models[mode]=model
            a,b=models["classical"],models["quantum"]
            same=all(np.array_equal(getattr(a,key),getattr(b,key)) for key in
                     ("costs_","labels_","predecessors_","update_counts_","processing_order_"))
            q=b.statistics_
            records.append(dict(n=n,seed=seed,outputs_equal=bool(same),
                                classical_fit_seconds=durations["classical"],
                                quantum_sim_fit_seconds=durations["quantum"],
                                simulated_to_classical_time_ratio=durations["quantum"]/durations["classical"],
                                classical_positions=a.statistics_["classical_predicate_positions"],
                                quantum_host_table_positions=q["host_table_positions"],
                                quantum_host_table_distances=q["host_table_distances"],
                                phase_oracle_calls=q["phase_oracle_calls"],
                                measurements=q["measurements"],query_proxy=q["query_proxy"]))
        print(f"Completed N={n}",flush=True)
    with (args.output/"runs.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    lines=["# Tempo CPU: simulador QOPF versus modo clássico Python","",
           "Mesmos dados, protótipos, API e máquina. Família sobreposta; três sementes por N.",
           "Comparação interna, sem extrapolação para uma QPU ou biblioteca OPF externa.","",
           "| N | Mediana clássico (ms) | Mediana simulador (ms) | Mediana simulador/clássico |",
           "|---|---:|---:|---:|"]
    for n in args.sizes:
        subset=[r for r in records if r["n"]==n]
        lines.append(f"| {n} | {1000*np.median([r['classical_fit_seconds'] for r in subset]):.2f} | "
                     f"{1000*np.median([r['quantum_sim_fit_seconds'] for r in subset]):.2f} | "
                     f"{np.median([r['simulated_to_classical_time_ratio'] for r in subset]):.1f} |")
    lines += ["",f"Saídas coincidiram em {sum(r['outputs_equal'] for r in records)}/{len(records)} execuções.","",
              "Antes de buscar com Grover, simulator_table calcula classicamente o conjunto de "
              "melhorias. Assim, já existem N² posições examinadas na preparação dos oracles.",
              "Cada iteração simulada atualiza um vetor de L amplitudes (N<=L<2N), com custo "
              "linear em L. Preparação, probabilidades e medição simulada também percorrem o vetor.",
              "O custo de CPU contém O(L*(chamadas_de_fase+medições)), além da preparação "
              "clássica, fila e atualizações. Uma consulta lógica não equivale a uma operação CPU.","",
              "Tempos são uma medição local pequena, com aquecimento e ordem alternada. Não "
              "constituem benchmark de um OPF de produção. Não houve ensaio de 100000 nós "
              "com este simulador de amplitudes.",""]
    (args.output/"report.md").write_text("\n".join(lines),encoding="utf-8")
    files=[Path(__file__),*Path("qopf").glob("*.py"),Path(__file__).with_name("opf_profile.py")]
    metadata=dict(created_at=datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                  python=platform.python_version(),numpy=np.__version__,sizes=args.sizes,seeds=args.seeds,
                  family="overlapping",failure_probability=1e-3,
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (args.output/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Saved {len(records)} comparisons to {args.output.resolve()}",flush=True)


if __name__=="__main__": main()
