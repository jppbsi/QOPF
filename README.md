# Quantum-assisted Optimum-Path Forest (QOPF)

**Grover-based search for graph-based pattern classification**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![NumPy](https://img.shields.io/badge/NumPy-2.x-blue) ![Status](https://img.shields.io/badge/Status-research-orange)

QOPF is a research implementation of the Optimum-Path Forest (OPF) classifier that integrates Grover-based search into the training conquest stage. It uses ideal quantum random-access memory (QRAM) and reversible arithmetic to identify improving targets, while prototype selection, updates and prediction remain classical.

## Highlights

- Reversible X/MCX gate-based squared-distance computation, without a training distance matrix.
- Sparse classical simulation of quantum search, with an optional compiled CPU gate interpreter.
- Classical-reference validation on Iris and Wine, plus synthetic benchmarks.
- Expected phase-oracle query analysis using classical profiles up to one million nodes.

## Results

| Dataset | Splits | Accuracy (mean ± SD) | Agreement with classical OPF |
|---|---:|---:|---|
| Iris | 10 | 94.89 ± 3.15% | Complete |
| Wine | 10 | 94.34 ± 3.08% | Complete |

![Expected phase-oracle calls and classical scan positions](reports/english/figures/scaling.png)

The technical report documents empirical expected phase-oracle call exponents near 1.63. These are finite-grid query estimates under ideal QRAM assumptions, **not demonstrated quantum hardware speedups or universal complexity bounds**. No physical QRAM or QPU was used for the reported classifier experiments.

## Getting started

Requires Python 3.10 or later. From the extracted repository root:

```bash
cd code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m experiments.evaluate_real_coordinate --dataset iris --seeds 0 --output results/my_iris
```

On Windows, activate with `.venv\Scripts\activate` instead. For faster gate interpretation on Linux/WSL with g++, add `--native-distance` to the experiment command.

```bash
python -m unittest discover -s tests -v
```

## Documentation and reproducibility

| Resource | Description |
|---|---|
| [Technical report (PDF)](reports/english/report.pdf) | Mathematical foundations, implementation and validation |
| [LaTeX source](reports/english/main.tex) | English report source |
| [Code documentation](code/README.md) | API, experiments, custom CSV and setup |
| [Executed notebook](code/notebooks/qopf_coordinate.ipynb) | Reproducible classification examples |
| [Experimental results](code/results/) | Numerical evidence and resource estimates |
| [Validation records](validation/) | Regression and reconciliation records |

## Acknowledgments

This project is partially funded by the Office of Naval Research (ONR) and the Air Force Office of Scientific Research (AFOSR) under grant **N62909-24-1-2012**.
