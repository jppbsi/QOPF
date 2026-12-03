"""Run with: python -m experiments.run_quantum_small.

Full QOPF ideal-oracle statevector runs, compared with the immutable classical
reference. Actual simulated oracle calls are never replaced by sqrt(N*k).
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import numpy as np

from qopf import IncompleteConquestError,QOPFClassifier,SearchConfig
from .opf_profile import FAMILIES,make_dataset,profile_opf


def csv_rows(path,rows):
    with path.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_predict(points,reference,queries):
    order=[s["source"] for s in reference.steps]
    predictions=[]
    for query in queries:
        best_cost=float("inf")
        best_label=None
        for t in order:
            distance=sum((float(a)-float(b))**2 for a,b in zip(points[t],query))
            tentative=max(float(reference.costs[t]),distance)
            if tentative<best_cost:
                best_cost=tentative
                best_label=reference.labels[t]
        predictions.append(best_label)
    return np.array(predictions)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",type=int,nargs="+",default=[8,16,32,64])
    parser.add_argument("--dataset-seeds",type=int,nargs="+",default=list(range(10)))
    parser.add_argument("--quantum-seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--failure-probability",type=float,default=1e-3)
    parser.add_argument("--output",type=Path,default=Path("results/quantum_small_v1"))
    args=parser.parse_args()
    if min(args.sizes)<3 or min(args.dataset_seeds)<0 or min(args.quantum_seeds)<0:
        parser.error("Use sizes >=3 and nonnegative seeds")
    for values in (args.sizes,args.dataset_seeds,args.quantum_seeds):
        if len(values)!=len(set(values)): parser.error("Repeated grid values")
    config=SearchConfig(failure_probability=args.failure_probability)
    if max(args.sizes)>2**config.max_index_qubits: parser.error("Grid exceeds the simulator limit")
    out=args.output
    if out.exists() and any(out.iterdir()): parser.error("Use a new output directory")
    out.mkdir(parents=True,exist_ok=True)
    source_files=[*Path("qopf").glob("*.py"),Path(__file__),Path(__file__).with_name("opf_profile.py")]
    metadata=dict(created_at=datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
                  sizes=args.sizes,dataset_seeds=args.dataset_seeds,quantum_seeds=args.quantum_seeds,
                  families=list(FAMILIES),search_config=asdict(config),
                  python=platform.python_version(),numpy=np.__version__,
                  oracle_model="Ideal phase oracle; classical table setup separately counted",
                  algorithm="BBHT-style random windows; capped-window failure bound and sorted updates",
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                  complete=False)
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    started=time.perf_counter()
    runs=[]
    steps=[]
    total=len(FAMILIES)*len(args.sizes)*len(args.dataset_seeds)*len(args.quantum_seeds)
    for family in FAMILIES:
        for n in args.sizes:
            for dataset_seed in args.dataset_seeds:
                points,truth,roots=make_dataset(n,family,dataset_seed)
                reference=profile_opf(points,truth,roots)
                test_rng=np.random.default_rng([dataset_seed,n,FAMILIES.index(family),12345])
                queries=test_rng.normal(size=(12,points.shape[1]))
                expected_predictions=reference_predict(points,reference,queries)
                for quantum_seed in args.quantum_seeds:
                    model=QOPFClassifier(search=SearchConfig(seed=quantum_seed,
                                                           failure_probability=args.failure_probability))
                    key=dict(family=family,n=n,dataset_seed=dataset_seed,quantum_seed=quantum_seed)
                    failure=""
                    equal=False
                    predictions_equal=False
                    try:
                        model.fit(points,truth,prototypes=roots)
                        equal=all(np.array_equal(getattr(model,a),getattr(reference,b)) for a,b in
                                  (("costs_","costs"),("predecessors_","predecessors"),
                                   ("labels_","labels"),("update_counts_","update_counts")))
                        equal=equal and [s["source"] for s in model.trace_]==[s["source"] for s in reference.steps]
                        equal=equal and [s["improvements"] for s in model.trace_]==[s["improvements"] for s in reference.steps]
                        predictions_equal=np.array_equal(model.predict(queries),expected_predictions)
                    except IncompleteConquestError as exc:
                        failure=str(exc)
                    statistics=model.statistics_
                    runs.append(dict(**key,trajectory_equal=bool(equal),predictions_equal=bool(predictions_equal),
                                     error=failure,reference_positions=reference.summary["positions_examined"],
                                     reference_distances=reference.summary["distance_evaluations"],
                                     reference_query_proxy=reference.summary["query_proxy"],
                                     phase_oracle_calls=statistics["phase_oracle_calls"],
                                     candidate_predicate_checks=statistics["candidate_predicate_checks"],
                                     phase_and_predicate_calls=statistics["phase_oracle_calls"]+statistics["candidate_predicate_checks"],
                                     output_cost_evaluations=statistics["output_cost_evaluations"],
                                     host_table_positions=statistics["host_table_positions"],
                                     host_table_distances=statistics["host_table_distances"],
                                     total_improvements=statistics["total_improvements"],
                                     searches=statistics["searches"],measurements=statistics["measurements"],
                                     simulated_training_seconds=statistics["simulated_training_seconds"]))
                    for step in model.trace_:
                        steps.append(dict(**key,step=step["step"],source=step["source"],
                                          improvements=step["improvements"],update_order=json.dumps(step["update_order"]),
                                          phase_oracle_calls=step["search"]["phase_oracle_calls"],
                                          candidate_predicate_checks=step["search"]["candidate_predicate_checks"],
                                          searches=step["search"]["searches"],
                                          capped_window_repetitions=step["search"]["capped_window_repetitions"],
                                          search_space_size=step["search"]["search_space_size"],
                                          query_proxy=step["query_proxy"]))
            csv_rows(out/"runs.csv",runs)
            csv_rows(out/"steps.csv",steps)
            print(f"{len(runs)}/{total}: {family}, N={n}",flush=True)
    matched=sum(r["trajectory_equal"] and r["predictions_equal"] for r in runs)
    metadata.update(complete=True,runs=len(runs),reference_matches=matched,
                    elapsed_seconds=time.perf_counter()-started)
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    lines=["# QOPF executável — primeira rodada quântica simulada","",
           f"{matched}/{len(runs)} execuções reproduziram a trajetória e as previsões da referência.",
           f"Sementes dos dados: {args.dataset_seeds}; sementes quânticas: {args.quantum_seeds}.",
           f"Orçamento global de falha por treinamento: {args.failure_probability}.","",
           "| N | Execuções | Correspondências | Média de chamadas de fase | Média de verificações | Posições clássicas | Média B_Q |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for n in args.sizes:
        subset=[r for r in runs if r["n"]==n]
        lines.append(f"| {n} | {len(subset)} | {sum(r['trajectory_equal'] and r['predictions_equal'] for r in subset)} | "
                     f"{np.mean([r['phase_oracle_calls'] for r in subset]):.1f} | "
                     f"{np.mean([r['candidate_predicate_checks'] for r in subset]):.1f} | "
                     f"{n*n} | {np.mean([r['reference_query_proxy'] for r in subset]):.1f} |")
    lines += ["","As contagens agora vêm de execuções da rotina adaptativa, não de B_Q.",
              "A política de erro conservadora cobra repetições de término; constantes e fatores "
              "logarítmicos podem dominar nesses tamanhos pequenos. Esta rodada valida execução e "
              "correção observada, sem demonstrar redução de consultas ou tempo.","",
              "O simulador executa marcação de fase e difusão em um vetor de amplitudes do índice. "
              "A QRAM e a aritmética são abstraídas no oracle ideal. Preparar as tabelas no "
              "computador clássico varre os dados e está contado em host_table_positions e "
              "host_table_distances. Isso não é uma implementação física da QRAM.","",
              "Cada chamada de fase representa o predicado inteiro, incluindo os acessos e "
              "uncomputation abstratos. Não é uma contagem de portas ou de cada acesso básico "
              "a X e C. Verificações de candidatos e avaliações dos custos recuperados são "
              "relatadas separadamente.","",
              "Não houve verificação clássica de completude dentro da busca. A referência é "
              "calculada pelo experimento, fora das decisões do algoritmo.",""]
    (out/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"DONE: {matched}/{len(runs)} reference matches; {out.resolve()}",flush=True)


if __name__=="__main__": main()
