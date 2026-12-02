#!/usr/bin/env bash
# Rebuild every number, table and figure in the report from the per-trace outputs in results/ (CPU only, ~2 min),
# then check the recomputed numbers against the values printed in the report.
set -euo pipefail
export SOURCE_DATE_EPOCH=0   # byte-identical figure PDFs
cd "$(dirname "$0")/.."
RUNS=$(ls -d results/qwen3-0.6b results/qwen3-1.7b results/qwen3-4b results/r1-distill-1.5b 2>/dev/null)
python -m src.analysis $RUNS --out results/summary
python -m src.extra    results/qwen3-0.6b results/qwen3-1.7b results/qwen3-4b --out results/summary   # transfer, probe interval, detector
python -m src.tables  results/summary/summary.json --out report/tables
python -m src.figures results/summary/summary.json --out report/figures
python -m src.verify  results/summary/summary.json
