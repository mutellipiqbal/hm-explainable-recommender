#!/usr/bin/env bash
# Runs all three notebooks end to end on a small synthetic dataset with the H&M schema.
# Checks that the code works; the synthetic numbers say nothing about real performance.
# Usage: bash tools/smoke_test.sh            (about 10-15 minutes on a laptop)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${SMOKE_DIR:-$ROOT/.smoke}"
mkdir -p "$WORK"
python "$ROOT/tools/make_synthetic_hm.py" "$WORK/data"
export HM_DATA_DIR="$WORK/data" HM_TRIALS=3
for nb in 01_week3_baselines 02_week4_model_optimization 03_week6_testing_debugging; do
  echo "== $nb"
  export HM_OUT_DIR="$WORK/results/$nb"
  jupyter nbconvert --to notebook --execute "$ROOT/notebooks/$nb.ipynb" \
    --output-dir "$WORK/executed" --ExecutePreprocessor.timeout=3600
done
echo "Smoke test passed. Executed notebooks: $WORK/executed"
