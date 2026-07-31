#!/usr/bin/env bash
# run_all.sh
#
# Runs the full SemaDet reproduction pipeline end-to-end, stages 1-7,
# using the synthetic CFG dataset (see README.md / src/semadet/config.py
# for why synthetic data is used instead of real malware binaries).
#
# Usage:
#   ./scripts/run_all.sh
#
# Expects to be run from the `semadet/` project root, or will `cd` there
# automatically based on this script's own location.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python3}"

echo "############################################################"
echo "# SemaDet reproduction pipeline"
echo "# Project root: $PROJECT_ROOT"
echo "############################################################"

echo
echo ">>> Stage 1/7: Generate synthetic dataset + lineage-aware splits"
"$PYTHON" scripts/01_generate_dataset.py

echo
echo ">>> Stage 2/7: Build semantic features (opcode n-gram + API embedding)"
"$PYTHON" scripts/02_build_features.py

echo
echo ">>> Stage 3/7: Train SemaDet GIN classifier"
"$PYTHON" scripts/03_train_gnn.py

echo
echo ">>> Stage 4/7: Evaluate SemaDet on held-out test set + variant attribution"
"$PYTHON" scripts/04_evaluate_semadet.py

echo
echo ">>> Stage 5/7: Train + evaluate baselines (YARA, Opcode+SVM, API+LSTM, Raw CFG+GCN)"
"$PYTHON" scripts/05_run_baselines.py

echo
echo ">>> Stage 6/7: Ablation study"
"$PYTHON" scripts/06_ablation_study.py

echo
echo ">>> Stage 7/7: Generate final report (tables, figures, summary)"
"$PYTHON" scripts/07_generate_report.py

echo
echo "############################################################"
echo "# Pipeline complete. See results/summary_report.md"
echo "############################################################"
