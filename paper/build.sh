#!/usr/bin/env bash
# Reproduce the paper end-to-end from the real pipeline outputs.
# Requires the carbon_tool environment (see ../environment.yml).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-python}"

echo "[1/4] Batch-process all matched patches (real CHMv2 + carbon)"
$PY analysis/batch_process.py

echo "[2/4] Derive paper numbers -> paper/values.tex + values.json"
$PY analysis/gen_values.py

echo "[3/4] Render figures -> paper/figures/*.png"
$PY analysis/make_figures.py

echo "[4/4] Build Word document -> paper/Carbon_Accounting_InGARSS2026.docx"
$PY analysis/make_docx.py

echo
echo "LaTeX: compile on Overleaf or locally with a TeX install:"
echo "  cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main"
echo "Done."
