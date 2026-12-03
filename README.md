# QOPF project delivery

- `code/`: Python classifier, optional compiled CPU gate interpreter, experiments, tests, executed notebook, datasets and numerical evidence.
- `reports/portugues/` and `reports/english/`: independent LaTeX projects (`main.tex`, `report.pdf`, `figures/`).
- `validation/`: regression and reconciliation records.

## Run

Enter `code/` and follow its README. Quantum conquest always computes squared distances with reversible gates after ideal QRAM feature/cost reads. Classical MST, updates and prediction use ordinary on-demand arithmetic.

```sh
python -m experiments.evaluate_real_coordinate --dataset iris --native-distance --seeds 0 --output results/my_iris
```

`--native-distance` selects a faster CPU interpreter of the same gates, not a different quantum algorithm. No physical QRAM or QPU is used.

## Reports and Overleaf

Upload one report folder's main.tex and figures/, or use its supplied Overleaf ZIP. Set main.tex as main document. Bibliography is embedded. The Overleaf ZIP omits code and compiled PDFs.

Optional report builders are under code/report_tools/. build_reports.py regenerates bodies from sections.json and can overwrite direct main.tex edits; reconcile edits before using it.

The scaling figure compares classical scan positions with full expected controller phase calls Q_phi, including failed attempts and stopping. Detailed numerical evidence is in code/results/scaling_to_1000000/. Original million-node raw arrays are retained in the development workspace. The empirical fits are not physical speedups or universal complexity bounds.
