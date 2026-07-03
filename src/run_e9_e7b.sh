#!/bin/bash
# run_e9_e7b.sh - run the E9 (shift analysis) and E7b (alternative reference) experiments.
# Usage: from the src/ directory, run: bash run_e9_e7b.sh

set -e

echo "========================================"
echo "Starting E9 + E7b Experiments"
echo "========================================"
echo "Start time: $(date)"
echo ""

# Activate virtual environment if present
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
fi

# E9: Shift Analysis
echo ""
echo "========================================"
echo "[1/2] Running E9: Shift Analysis"
echo "========================================"
python run_e9_analysis.py 2>&1 | tee ../outputs_e9/e9_log.txt

echo ""
echo "E9 completed at: $(date)"

# E7b: Alternative Reference Standard
echo ""
echo "========================================"
echo "[2/2] Running E7b: Alternative Reference Standard"
echo "========================================"
python run_e7b_alternative_reference.py 2>&1 | tee ../outputs_e7b/e7b_log.txt

echo ""
echo "========================================"
echo "All experiments completed!"
echo "========================================"
echo "End time: $(date)"
echo ""
echo "Results locations:"
echo "  E9: outputs_e9/"
echo "  E7b: outputs_e7b/"
