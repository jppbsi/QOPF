# Iris and Wine with circuit-computed distances

Both datasets completed ten stratified 70/30 splits (seeds 0–9), search seed zero and ideal global error target 0.001. Iris keeps its original feature scales. Wine uses training-only column standardization. Both use one decimal place.

| Dataset | Train/test | Processing qubits | Accuracy (%) | Macro F1 (%) | Mean fit (s) |
|---|---:|---:|---:|---:|---:|
| Iris | 105/45 | 78–78 | 94.89 ± 3.15 | 94.89 ± 3.15 | 26.16 |
| Wine | 125/53 | 134–150 | 94.34 ± 3.08 | 94.62 ± 2.93 | 51.45 |

Every coordinate-mode forest, full update trajectory and test prediction matched the independently trained classical OPF and the recorded matrix-mode forest for the same split. All saved coordinate models were reloaded and predictions/metrics recomputed. No coordinate-mode training distance matrix was stored.

The compiled CPU backend executes every X/MCX in the existing distance gate list, using bit planes to apply a gate across simulated branches. It does not replace distance calculation by a direct formula or a precomputed improvement table. QRAM reads, comparisons, Grover iterations, measurements and classical updates are unchanged. Default classifier behavior remains the Python gate interpreter.

Processing widths exclude physical QRAM, routing and error correction. Sparse state structure permits many logical qubits without allocating a dense statevector. MST and prediction still compute classical distances. These are functional circuit simulations under ideal coherent memory, not hardware execution or evidence of quantum runtime advantage.

Fit times are wall-clock measurements of this optional compiled CPU interpreter; two dataset processes ran concurrently. Do not directly compare them with earlier pure-Python distance-interpreter times as an algorithmic speedup. Standard deviations describe overlapping splits and are not confidence intervals.

See `docs/native_distance_backend.md` for implementation and reproducibility commands. Each dataset directory includes models, traces, split preprocessing, predictions, counts and aggregates. `source_snapshot/` preserves the exact hashed experiment source.
