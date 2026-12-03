"""Combine independent profiling grids without rerunning or copying raw traces."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from run_profile import aggregate, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-repeats-for-fit", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new, empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    seen = set()
    prototype_counts = set()
    for directory in args.inputs:
        for row in csv.DictReader((directory / "runs.csv").open()):
            key = (row["family"], int(row["n"]), int(row["seed"]))
            if key in seen:
                raise ValueError(f"Duplicated run: {key}")
            seen.add(key)
            converted = {k: (v if k == "family" else float(v)) for k, v in row.items()}
            for field in ("n", "seed", "dimension", "prototype_count"):
                converted[field] = int(converted[field])
            prototype_counts.add((converted["prototype_count"], converted["dimension"]))
            rows.append(converted)
    if len(prototype_counts) != 1:
        raise ValueError("Compare grids with the same prototype count and dimension")
    metadata = [json.loads((directory / "metadata.json").read_text()) for directory in args.inputs]
    if len({m["source_sha256"]["opf_profile.py"] for m in metadata}) != 1:
        raise ValueError("OPF source versions differ; analyze comparability before combining")
    groups = aggregate(rows)
    write_rows(args.output / "aggregate.csv", groups)
    families = sorted({r["family"] for r in groups})
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.resolve() / ".mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    fields = ("query_proxy", "improvements_per_node", "scan_to_query_proxy_ratio")
    titles = ("Indicador de consultas B_Q", "Média de melhorias\npor conquistador (U/N)", "Razão R = posições clássicas / B_Q")
    colors = ("#854c9c", "#d45d00", "#2364aa")
    names = {"separated": "Classes separadas", "overlapping": "Classes sobrepostas",
             "elongated": "Classes alongadas"}
    report = ["# Escala dos experimentos OPF", "",
              "B_Q estima a escala de consultas; constantes e fatores logarítmicos são omitidos.",
              "R=N²/B_Q compara contagens. R=11 não demonstra tempo 11 vezes menor nem "
              "mudança de classe de complexidade.", "",
              "| Família | N | Sementes | Média de k_s = U/N | Média B_Q | Média R |",
              "|---|---:|---:|---:|---:|---:|"]
    for family, color in zip(families, colors):
        subset = [g for g in groups if g["family"] == family]
        for g in subset:
            report.append(f"| {family} | {g['n']} | {g['runs']} | "
                          f"{g['improvements_per_node_mean']:.3f} | "
                          f"{g['query_proxy_mean']:.1f} | {g['scan_to_query_proxy_ratio_mean']:.3f} |")
        x = np.array([g["n"] for g in subset])
        for ax, field, title in zip(axs, fields, titles):
            ax.plot(x, [g[f"{field}_mean"] for g in subset], "o-", label=names[family], color=color)
            ax.fill_between(x, [g[f"{field}_p25"] for g in subset],
                            [g[f"{field}_p75"] for g in subset], color=color, alpha=.12)
            # A hollow marker identifies a pilot with fewer independent seeds.
            for g in subset:
                if g["runs"] < args.min_repeats_for_fit:
                    ax.plot(g["n"], g[f"{field}_mean"], "o", markersize=9,
                            markerfacecolor="white", markeredgecolor=color)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("N")
            ax.set_title(title)
            ax.grid(alpha=.2, which="both")
            ax.legend(fontsize=8)
    report += ["", "## Crescimento empírico na grade", "",
               f"Ajustes log–log descritivos usam apenas tamanhos com pelo menos "
               f"{args.min_repeats_for_fit} sementes. Não demonstram limites assintóticos.", "",
               "| Família | Intervalo N | Expoente ajustado de B_Q | Expoente ajustado de U |",
               "|---|---|---:|---:|"]
    for family in families:
        subset = [g for g in groups if g["family"] == family and g["runs"] >= args.min_repeats_for_fit]
        if len(subset) < 2:
            continue
        x = np.log([g["n"] for g in subset])
        beta = float(np.polyfit(x, np.log([g["query_proxy_mean"] for g in subset]), 1)[0])
        updates = [g["total_improvements_mean"] for g in subset]
        gamma = float(np.polyfit(x, np.log(updates), 1)[0]) if min(updates) > 0 else math.nan
        report.append(f"| {family} | {subset[0]['n']}–{subset[-1]['n']} | {beta:.3f} | {gamma:.3f} |")
    report += ["", "O crescimento clássico contado é N² nesta implementação. Um expoente "
               "empírico de B_Q abaixo de 2 é evidência descritiva de separação nesta grade, "
               "sob o modelo de acesso idealizado; não prova vantagem física.", "",
               "Um fator constante desconhecido multiplicando B_Q altera R. Custos de "
               "oracle, fila, escrita e preparação precisam de análise própria.", "",
               "Média R significa média das razões individuais, podendo diferir de "
               "N² dividido pela média de B_Q. Pilotos com poucas sementes são marcados "
               "com círculos vazados e excluídos dos ajustes quando abaixo do mínimo.", ""]
    fig.suptitle("Médias e intervalo interquartil entre sementes; R compara contagens, não tempos")
    fig.tight_layout()
    fig.savefig(args.output / "scaling.png", dpi=180)
    plt.close(fig)
    (args.output / "report.md").write_text("\n".join(report), encoding="utf-8")
    (args.output / "inputs.json").write_text(json.dumps({
        "inputs": [str(p.resolve()) for p in args.inputs],
        "min_repeats_for_fit": args.min_repeats_for_fit,
        "source_metadata": metadata,
    }, indent=2), encoding="utf-8")
    print(f"Combined {len(rows)} runs in {args.output.resolve()}")


if __name__ == "__main__":
    main()
