"""Reproducible OPF profiling grid and asymptotic quantum-query proxy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from opf_profile import FAMILIES, make_dataset, profile_opf


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    fields = ("positions_examined", "distance_evaluations", "total_improvements",
              "improvements_per_node", "query_proxy", "scan_to_query_proxy_ratio",
              "distance_to_query_proxy_ratio", "zero_improvement_steps",
              "total_profile_seconds", "distance_seconds")
    groups = []
    for family in sorted({r["family"] for r in rows}):
        for n in sorted({r["n"] for r in rows if r["family"] == family}):
            subset = [r for r in rows if r["family"] == family and r["n"] == n]
            group = dict(family=family, n=n, runs=len(subset))
            for field in fields:
                values = np.array([r[field] for r in subset])
                for stat, value in (("mean", np.mean(values)), ("median", np.median(values)),
                                    ("p25", np.percentile(values, 25)),
                                    ("p75", np.percentile(values, 75))):
                    group[f"{field}_{stat}"] = float(value)
            groups.append(group)
    return groups


def plots(out, groups, steps, nodes):
    os.environ.setdefault("MPLCONFIGDIR", str(out.resolve() / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = sorted({g["family"] for g in groups})
    names = {"separated": "Classes separadas", "overlapping": "Classes sobrepostas",
             "elongated": "Classes alongadas"}
    colors = ["#2364aa", "#d45d00", "#278554", "#854c9c"]

    def base(ylabel):
        fig, axs = plt.subplots(1, len(families), figsize=(5*len(families), 4.5), squeeze=False)
        axs = axs[0]
        for ax, family in zip(axs, families):
            ax.set_title(names[family])
            ax.set_xlabel("N (nós)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.2, which="both")
        return fig, axs

    def series(ax, subset, field, label, color):
        x = [g["n"] for g in subset]
        ax.plot(x, [g[f"{field}_mean"] for g in subset], "o-", label=label, color=color)
        ax.fill_between(x, [g[f"{field}_p25"] for g in subset],
                        [g[f"{field}_p75"] for g in subset], color=color, alpha=.12)

    fig, axs = base("Contagem / proxy (unidades distintas)")
    for ax, family in zip(axs, families):
        subset = [g for g in groups if g["family"] == family]
        for field, label, color in zip(
            ("positions_examined", "distance_evaluations", "query_proxy", "total_improvements"),
            ("Posições examinadas", "Distâncias calculadas", "Proxy de consultas B_Q", "Melhorias U"), colors
        ):
            series(ax, subset, field, label, color)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.suptitle("Trabalho clássico e proxy quântico — média e intervalo interquartil")
    fig.tight_layout()
    fig.savefig(out / "work_scaling.png", dpi=170)
    plt.close(fig)

    fig, axs = base("Razão de contagens (não é speedup de tempo)")
    for ax, family in zip(axs, families):
        subset = [g for g in groups if g["family"] == family]
        series(ax, subset, "scan_to_query_proxy_ratio", "Posições / B_Q", colors[0])
        series(ax, subset, "distance_to_query_proxy_ratio", "Distâncias / B_Q", colors[1])
        ax.set_xscale("log", base=2)
        ax.axhline(1, color="gray", linestyle=":")
        ax.legend(fontsize=8)
    fig.suptitle("Separação entre contagens — média e intervalo interquartil")
    fig.tight_layout()
    fig.savefig(out / "ratio_scaling.png", dpi=170)
    plt.close(fig)

    fig, axs = base("Melhorias por conquistador (+1, escala log)")
    for ax, family in zip(axs, families):
        largest = max(g["n"] for g in groups if g["family"] == family)
        selected = [r for r in steps if r["family"] == family and r["n"] == largest]
        # Equal-progress bins per run; first and last sources remain distinguishable
        # in steps.csv even when this visualization averages them into a bin.
        bins = min(32, largest)
        traces = []
        for seed in sorted({r["seed"] for r in selected}):
            values = np.array([r["improvements"] for r in selected if r["seed"] == seed])
            traces.append([np.mean(v) for v in np.array_split(values, bins)])
        traces = np.array(traces)
        x = (np.arange(bins)+.5)/bins
        ax.plot(x, traces.mean(axis=0)+1, color=colors[2])
        ax.fill_between(x, np.percentile(traces, 25, axis=0)+1,
                        np.percentile(traces, 75, axis=0)+1, color=colors[2], alpha=.15)
        ax.set_xlabel(f"Fração dos nós processados (N={largest})")
        ax.set_yscale("log")
    fig.suptitle("Trajetória de melhorias — médias por bloco e intervalo interquartil entre sementes")
    fig.tight_layout()
    fig.savefig(out / "update_profile.png", dpi=170)
    plt.close(fig)

    fig, axs = base("Fração dos nós (sementes agrupadas)")
    for ax, family in zip(axs, families):
        largest = max(g["n"] for g in groups if g["family"] == family)
        values = np.array([r["updates"] for r in nodes if r["family"] == family and r["n"] == largest])
        counts = np.bincount(values)
        ax.bar(np.arange(len(counts)), counts/len(values), color=colors[3])
        ax.set_xlabel(f"Número de melhorias por nó (N={largest})")
        ax.set_yscale("log")
    fig.suptitle("Atualizações repetidas antes da finalização; protótipos incluídos com zero")
    fig.tight_layout()
    fig.savefig(out / "update_count_distribution.png", dpi=170)
    plt.close(fig)


def report(out, groups, metadata):
    lines = ["# Diagnóstico inicial da conquista OPF", "",
             f"Execução: {metadata['created_at']}", "",
             f"Grade: N={metadata['sizes']}; sementes={metadata['seeds']}; "
             f"protótipos por classe={metadata['prototypes_per_class']}.", "",
             "## Resultados no maior N de cada família", "",
             "Médias entre sementes. Razões são entre contagens, não tempos ou speedups demonstrados.", "",
             "| Família | N | U/N | Etapas sem melhoria (%) | Posições / B_Q | Distâncias / B_Q |",
             "|---|---:|---:|---:|---:|---:|"]
    for family in sorted({g["family"] for g in groups}):
        group = max((g for g in groups if g["family"] == family), key=lambda g: g["n"])
        lines.append(f"| {family} | {group['n']} | {group['improvements_per_node_mean']:.3f} | "
                     f"{100*group['zero_improvement_steps_mean']/group['n']:.1f} | "
                     f"{group['scan_to_query_proxy_ratio_mean']:.3f} | "
                     f"{group['distance_to_query_proxy_ratio_mean']:.3f} |")
    lines += ["", "## Leitura e limites", "",
              "- B_Q = soma_s sqrt(N*(k_s+1)) é um proxy da complexidade de consultas, "
              "omitindo constantes e fatores logarítmicos. Não é uma contagem de circuito.",
              "- Todos os N endereços permanecem no universo da busca; não se assume "
              "compactação gratuita dos candidatos elegíveis.",
              "- O proxy é calculado sobre a trajetória clássica com desempates FIFO. "
              "Uma enumeração em outra ordem pode mudar desempates e a trajetória posterior.",
              "- Consultas ao oracle incluem acesso a custos, filtro, distância e comparação. "
              "Uma consulta não equivale automaticamente a uma distância clássica.",
              "- Tempos medidos incluem instrumentação e operações vetorizadas de NumPy; "
              "servem como diagnóstico desta implementação, sem comparação temporal quântica.",
              "- A fila usa heap com exclusão preguiçosa; alterações de prioridade geram "
              "novas entradas e posteriores descartes das antigas.",
              "- Protótipos aleatórios estratificados são fornecidos. Não há MST nem matriz "
              "de distâncias pré-computada. As distâncias são euclidianas ao quadrado.",
              "- Dados sintéticos e esta grade finita não demonstram complexidade assintótica "
              "nem garantem representatividade em dados reais.", "",
              "## Artefatos", "",
              "- `runs.csv`: métricas por execução.",
              "- `steps.csv`: métricas por conquistador.",
              "- `nodes.csv`: custo final, predecessor, rótulos e número de melhorias por nó.",
              "- `aggregate.csv`: média, mediana e quartis por família e N.",
              "- `metadata.json`: parâmetros, ambiente e hashes dos scripts.",
              "- Quatro PNGs: escala do trabalho, razões, trajetória e distribuição de melhorias.", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--prototypes-per-class", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results/baseline"))
    args = parser.parse_args()
    if min(args.sizes) < 3*args.prototypes_per_class or args.prototypes_per_class < 1 or min(args.seeds) < 0:
        parser.error("Use nonnegative seeds and enough samples for at least one prototype per class")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.sizes)) != len(args.sizes) or len(set(args.families)) != len(args.families):
        parser.error("Repeated grid values would duplicate runs")
    out = args.output
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output directory is not empty: {out}; choose a new --output")
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        created_at=datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
        sizes=args.sizes, seeds=args.seeds, families=args.families,
        prototypes_per_class=args.prototypes_per_class,
        dimension=2, classes=3, python=platform.python_version(), numpy=np.__version__,
        query_proxy="sum_s sqrt(N*(k_s+1)); asymptotic proxy, constants/log factors omitted",
        tie_policy="FIFO on queue insertion; ascending target indices within each source",
        distance="squared Euclidean, evaluated only for eligible candidates",
        source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ("opf_profile.py", "run_profile.py")},
    )
    started = time.perf_counter()
    runs, steps, nodes = [], [], []
    total = len(args.families)*len(args.sizes)*len(args.seeds)
    for family in args.families:
        for n in sorted(args.sizes):
            for seed in args.seeds:
                points, true_labels, prototypes = make_dataset(n, family, seed, args.prototypes_per_class)
                result = profile_opf(points, true_labels, prototypes)
                key = dict(family=family, n=n, seed=seed)
                runs.append({**key, **result.summary})
                steps.extend({**key, **row} for row in result.steps)
                prototype_set = set(prototypes)
                nodes.extend(dict(**key, node=t, x=points[t, 0], y=points[t, 1],
                                  prototype=t in prototype_set, true_label=true_labels[t],
                                  assigned_label=result.labels[t], predecessor=result.predecessors[t],
                                  final_cost_squared=result.costs[t], updates=result.update_counts[t])
                             for t in range(n))
            print(f"{len(runs)}/{total}: {family}, N={n}", flush=True)
    groups = aggregate(runs)
    for name, rows in (("runs", runs), ("steps", steps), ("nodes", nodes), ("aggregate", groups)):
        write_rows(out / f"{name}.csv", rows)
    plots(out, groups, steps, nodes)
    import matplotlib
    metadata["matplotlib"] = matplotlib.__version__
    metadata["elapsed_seconds"] = time.perf_counter()-started
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report(out, groups, metadata)
    print(f"Saved {total} runs to {out.resolve()} in {metadata['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
