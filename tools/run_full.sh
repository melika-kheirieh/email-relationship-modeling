#!/bin/sh
set -eu

if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi

echo "==> Python runtime"
"$PYTHON" --version

echo "==> Validating inputs"
"$PYTHON" tools/validate_inputs.py data/input

echo "==> Validating synthetic dataset"
"$PYTHON" tools/validate_synthetic.py data/input

echo "==> Checking committed semantic outputs"
"$PYTHON" tools/check_committed_outputs.py

echo "==> Running full test suite"
"$PYTHON" -m pytest -q

echo "==> Clearing previous outputs"
mkdir -p submission/output
find submission/output -mindepth 1 -maxdepth 1 -exec rm -rf {} +

echo "==> Running submission pipeline + diagnostics"
"$PYTHON" tools/run_submission.py \
  --input-dir data/input \
  --output-dir submission/output

echo "==> Validating submission"
"$PYTHON" tools/validate_submission.py \
  data/input \
  submission/output

echo "==> Full run completed successfully"
