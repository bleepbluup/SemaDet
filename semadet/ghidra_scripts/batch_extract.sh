#!/usr/bin/env bash
# batch_extract.sh
#
# Thin driver that invokes Ghidra's analyzeHeadless once per PE sample in
# a directory, calling extract_cfg_ghidra.py as a post-script for each.
#
# This is a *documentation/convenience* script for when a real Ghidra
# install + real (authorized/licensed) binary corpus is available; it is
# not exercised by the synthetic demo pipeline (see
# semadet/config.py docstring and README.md for why).
#
# Usage:
#   ./batch_extract.sh <ghidra_install_dir> <samples_dir> <manifest.csv> <output_dir>
#
# manifest.csv format (no header), one row per sample:
#   filename,label,family_or_NONE,base_id,generation_index
#
# Example manifest row:
#   simile_g03.exe,W32_Simile,W32_Simile,W32_Simile__base01,3
#
set -euo pipefail

GHIDRA_INSTALL_DIR="${1:?Usage: batch_extract.sh <ghidra_install_dir> <samples_dir> <manifest.csv> <output_dir>}"
SAMPLES_DIR="${2:?missing samples_dir}"
MANIFEST="${3:?missing manifest.csv}"
OUTPUT_DIR="${4:?missing output_dir}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(mktemp -d)"
PROJECT_NAME="semadet_batch"

mkdir -p "$OUTPUT_DIR"

while IFS=, read -r filename label family base_id gen_idx; do
  [ -z "$filename" ] && continue
  echo "== Extracting CFG: $filename (label=$label, base_id=$base_id, gen=$gen_idx) =="
  "$GHIDRA_INSTALL_DIR/support/analyzeHeadless" \
    "$PROJECT_DIR" "$PROJECT_NAME" \
    -import "$SAMPLES_DIR/$filename" \
    -scriptPath "$SCRIPT_DIR" \
    -postScript extract_cfg_ghidra.py "$OUTPUT_DIR" "$label" "$family" "$base_id" "$gen_idx" \
    -deleteProject
done < "$MANIFEST"

echo "Done. CFG JSON files written to: $OUTPUT_DIR"
