# Coordinate-only QOPF notebook

Open [qopf_coordinate.ipynb](qopf_coordinate.ipynb), choose the project Python kernel and run cells in order. It trains new Iris and Wine examples with gate-computed distances, checks classical OPF, saves/reloads models, reads clearly identified ten-split historical coordinate evidence, and runs a five-class synthetic benchmark.

Distances are computed by reversible gates during quantum conquest. The original filename was retired with its earlier source preserved in `archive/`.

The default uses the native X/MCX interpreter, requiring g++ and Linux/WSL. Set `USE_NATIVE=False` for the same gate program in Python; real-data fits can take much longer. `REAL_SPLIT_SEEDS=[0]` keeps a default execution short; use `list(range(10))` for ten NEW fits per dataset. The recorded summary cell reads prior evidence and explicitly does not rerun it.

Wine standardization is learned from each training split, then applied to test. Save those parameters separately. Synthetic points are rounded/clipped integers, with no additional standardization. No physical QRAM or QPU is used.

From the repository root:

```sh
.venv/bin/python -m pip install -e '.[notebooks]'
.venv/bin/python -m experiments.execute_notebook --results results/my_coordinate_notebook
```

Pick a new output directory. Results are stored per dataset/split with models, transformations, statistics, traces and metrics. See the repository README for CSV inputs and CLI evaluation.
