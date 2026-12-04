#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4
PYTHON=${PYTHON:-python}
MAIN=experiments/general_to_embodied
for stage in smoke base domain sft acceptance; do
  "$PYTHON" "$MAIN/train_chain.py" "$stage"
done
