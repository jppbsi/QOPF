# Quantum-assisted Optimum-Path Forest (QOPF)


The current classifier computes squared distances through reversible X/MCX gates. Ideal QRAM reads features and current costs; no training distance matrix is built or accepted. MST prototype selection, updates and prediction remain classical.

## Run real datasets

From the repository root, using the project Python environment:

```sh
.venv/bin/python -m experiments.evaluate_real_coordinate --dataset iris --native-distance --seeds 0 --output results/my_iris_coordinate
.venv/bin/python -m experiments.evaluate_real_coordinate --dataset wine --native-distance --seeds 0 --output results/my_wine_coordinate
```

`--native-distance` requires g++ on Linux/WSL and executes the SAME gate list in compiled CPU code. Omit it for the original, slower Python gate interpreter. Ten splits use `--seeds 0 1 2 3 4 5 6 7 8 9`. Choose a new output directory.

Iris is read from the bundled input `results/iris_qram_resources_v1/bezdekIris.data`; it is not downloaded at runtime. Wine is included in `data/wine/`, with provenance and license. Iris uses original feature scales; the specialized Wine runner standardizes using training-only means/std. Both use one decimal place.

## Custom CSV

```sh
.venv/bin/python -m experiments.evaluate_classifier --dataset csv --csv data/my_dataset.csv --skip-header 1 --native-distance --seeds 0 --output results/my_dataset
```

`--dataset csv` selects the reader; `--csv` supplies its path. The last column is the label by default (`--label-column 0` selects the first). Features must be finite numeric values. The generic CSV runner does not automatically standardize features. Fit any preprocessing on training data only.

## Executed notebook

[notebooks/qopf_coordinate.ipynb](notebooks/qopf_coordinate.ipynb) shows explicit `X_train`, `y_train`, `X_test`, and `y_test`, new Iris/Wine fits, classical-reference checks, persistence and a five-class synthetic benchmark with up to 60 samples and six attributes. All notebook explanations and outputs are in English.

```sh
.venv/bin/python -m pip install -e '.[notebooks]'
.venv/bin/python -m experiments.execute_notebook --results results/my_coordinate_notebook
```

Open it in Jupyter/VS Code using the project Python kernel. A Linux virtual environment cannot be selected as a Windows executable; use VS Code in WSL or create a separate Windows environment. The supplied native backend is Linux/WSL; Python execution is portable.

## API

```python
from qopf import OPFClassifier, SearchConfig
from qopf.native_distance import native_distance_backend

with native_distance_backend("results/my_build"):
    model = OPFClassifier(decimals=1,
                          search=SearchConfig(seed=0)).fit(X_train, y_train)
predictions = model.predict(X_test)
model.save("results/my_model.npz")
```

The native context is optional and must not overlap across threads in one process. Prediction uses ordinary distances on demand, one query at a time. Save external standardization separately. Saved coordinate models remain loadable. Training always uses coordinates.

## Evidence and interpretation

- `results/real_coordinate_native_v1/`: ten splits of Iris and Wine with full classical-reference agreement, saved models and source hashes.
- `results/coordinate_only_notebook_v1/`: current notebook execution and synthetic benchmark.
- `results/circuit_scaling_estimate_v1/`: measured large kernels and explicitly identified resource projections, not full large training runs.
- `results/scaling_to_1000000/`: updated figure and controller expectations incorporating 30 complete million-node classical GPU profiles.
- `results/bbht_window_comparison_v1/`: integer/real BBHT window comparison and complete expected-call analysis on the original 210 profiles through 100,000 nodes.
- `../reports/`: technical reports and LaTeX sources.
- [Compiled gate backend](docs/native_distance_backend.md).

Sparse simulation stores one amplitude and joint basis label per padded address, not a dense `2**total_qubits` statevector. It still processes those branches classically. QRAM is an abstract coherent XOR interface, not physical hardware. Neither CPU timing nor efficient representation proves a QPU speedup. The empirical near-N^1.7 query indicator is conditional. A separate analysis of full expected controller calls, including stopping, gives finite-grid exponents near 1.63 through one million nodes; these remain query counts, not runtime speedups.

## Verify

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Earlier reports/results are historical records. Previous source is preserved as a ZIP under `archive/`, outside the active package and APIs.
