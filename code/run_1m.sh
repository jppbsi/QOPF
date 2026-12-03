#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-$PWD/build/cupy_cache}"
mkdir -p "$CUPY_CACHE_DIR"
exec .venv/bin/python -m experiments.run_million_profile "$@"
