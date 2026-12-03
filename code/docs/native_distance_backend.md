# Compiled distance-gate simulation for real datasets

The optional `qopf.native_distance` backend accelerates **classical simulation** of the reversible distance program. It does not evaluate the distance formula directly, prepare a marked-item table, change Grover iteration counts, or supply hardware QRAM.

For every source, the existing `squared_distance` compiler still emits the complete X/MCX gate sequence. The native executor applies each gate in that sequence, or the reversed sequence for uncomputation. It groups the same bit position across up to 64 stored basis labels into a machine word. An MCX intersects its control bit planes and XORs the result into the target plane. This applies the same gate to many simulated branches at once. Conversion to/from the sparse basis-label representation occurs at block boundaries.

QRAM XOR reads, reversible comparisons, phase marking, diffusion, measurement, candidate verification, updates, MST selection, and prediction retain their existing implementations. Amplitudes are unchanged by the distance permutation. Default classifier behavior is unchanged; the native interpreter is selected explicitly in the experiment runner.

## Requirements and use

The supplied compilation command uses `g++`, C++17, and a Linux shared library. Run in Linux/WSL with the project Python environment; this helper is not currently a native Windows build script. No extra Python packages are required beyond NumPy. A build directory stores the generated shared library.

```sh
.venv/bin/python -m experiments.evaluate_real_coordinate \
  --dataset iris --native-distance --seeds 0 \
  --output results/my_iris_coordinate

.venv/bin/python -m experiments.evaluate_real_coordinate \
  --dataset wine --native-distance --seeds 0 \
  --output results/my_wine_coordinate
```

For ten splits, pass `--seeds 0 1 2 3 4 5 6 7 8 9`. Select a new output directory. Omitting `--native-distance` uses the original Python gate interpreter, which can be much slower on these widths.

Iris uses the bundled corrected UCI data with original feature scales and one decimal place. Wine uses training-only standardization and one decimal place in standardized coordinates, matching the recorded coordinate-mode protocol. Each coordinate forest is compared with an independently trained classical OPF. Saved models are reloaded and predictions checked.

In Python:

```python
from qopf import OPFClassifier
from qopf.native_distance import native_distance_backend

with native_distance_backend("results/my_native_build"):
    model = OPFClassifier(distance_mode="circuit", decimals=1).fit(X_train, y_train)

predictions = model.predict(X_test)
```

The context temporarily patches the distance method process-wide and restores it on exit. It must not overlap with another such context in the same process or be used concurrently by multiple threads. Prediction and loading a saved prediction-ready model do not require this backend.

## Validation and interpretation

`tests/test_native_distance.py` compares arbitrary X/MCX programs with the existing Python interpreter over widths 4, 55, 78, 147, 160, and 215, including partial batches and inverses. It also checks complete classifier trajectories, predictions, query counts and restoration of the default backend. Real-data runs additionally compare complete coordinate/classical forests and predictions.

Logical processing qubits exclude physical QRAM storage/routing and error correction. Widths over 63 use Python integers for sparse basis labels; the native block temporarily packs them into machine-word limbs and bit planes. Memory remains proportional to the stored addresses and register width, rather than to `2**logical_qubits`.

Host times measure this particular classical simulator implementation. A faster CPU gate interpreter is not a quantum speedup, and its timings should not be treated as directly comparable to earlier timings obtained with the pure-Python distance interpreter. Phase-query and distance-gate counts retain their previous meaning.
